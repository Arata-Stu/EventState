"""Compare native and local-activity-gated T32 inference on the saved M3ED scenes."""
from __future__ import annotations

import argparse
import csv
import fcntl
from itertools import islice
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.activity_quantiles import ActivityIndex
from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_timing import validate_scene
from event_state.evaluation.sequence_activity_gate import (
    CONDITION, CONDITION_LABEL, DEFAULT_HALF_OCCUPANCY, DEFAULT_RADIUS, POLICIES,
    SequenceActivityGateBackend, validate_gate,
)
from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.render_sequence_retention_episode import InputProgress, checked_mask, read, save, source_assets
from tools.render_sequence_retention_review import STUDY as SOURCE_STUDY, validate_sources
from tools.run_memory_ablation import _run
from tools.run_temporal_downstream import idle_gpus


STUDY = "sequence_activity_gate"
UCITY = "car_urban_day_ucity_small_loop"
UCITY_ROI = (330, 245, 390, 305)


def source_plan(path):
    plan = read(path)
    scenes = plan.get("scenes", [])
    if (plan.get("study") != SOURCE_STUDY or plan.get("version") != 1
            or CONDITION not in plan.get("models", {})
            or len(scenes) != 2 or {scene["sequence"] for scene in scenes}
            != {UCITY, "car_urban_day_rittenhouse"}
            or len({scene["id"] for scene in scenes}) != 2):
        raise ValueError("Expected the saved T16/T32 M3ED review plan for UCity and Rittenhouse")
    for scene in scenes:
        if Path(scene["id"]).name != scene["id"] or scene["id"] in ("", ".", ".."):
            raise ValueError("Invalid scene ID in source plan")
        validate_scene(scene)
    return plan


def evaluate(scene, backend, activity, progress, table):
    from event_state.activity_reporting import validate_activity_source
    from event_state.dense.source import prepared_frames
    from event_state.evaluation.semantic_joint_evaluation import SEMANTIC_FIELDS, confusion, semantic_metrics

    sequence = scene["sequence"]
    validate_activity_source(activity, sequence, read(backend.prepared_root / sequence / "metadata.json"))
    roi = UCITY_ROI if sequence == UCITY else None
    scopes = {"image": None}
    if roi is not None:
        scopes["fixed_car_roi"] = roi
    accumulators = {name: EpisodeMetrics(POLICIES, scene) for name in scopes}
    table.writerow(["source_timestamp_us", "window_start_us", "elapsed_since_onset_s", "phase",
                    "event_count", "mean_retention", "inactive_patch_fraction", "gt_available",
                    *(f"{scope}_{policy}_{metric}" for scope in scopes for policy in POLICIES
                      for metric in SEMANTIC_FIELDS)])

    stamps = scene["timestamps_us"]
    warmup = scene["warmup_frames_before_start"]
    stream = prepared_frames(backend.prepared_root, sequence, backend.cfg, "m3ed")
    for index, frame in enumerate(progress.inputs(islice(stream, progress.total)), start=1):
        stamp, start = frame["timestamp"], frame["previous_timestamp"]
        row = activity.lookup(sequence, stamp)
        if any(row[key] != frame[key] for key in ("previous_timestamp", "event_count")):
            raise ValueError(f"Prepared input differs from the activity manifest at {sequence}/{stamp}")
        display = index > warmup
        if display and stamp != stamps[index - warmup - 1]:
            raise ValueError(f"Native display clock changed at {sequence}/{stamp}")
        step = backend.step(frame, predict=display)
        if not display:
            continue

        target = backend.ground_truth(sequence, stamp)
        if target is not None:
            target = checked_mask(target, backend.frame_size, target=True)
        values = []
        for scope, bounds in scopes.items():
            matrices = {}
            if target is not None:
                matrices = {key: confusion(step["predictions"][key], target, bounds) for key in POLICIES}
            valid = sum(map(sum, matrices[POLICIES[0]])) if matrices else 0
            record = accumulators[scope].update(stamp, start, confusions=matrices,
                disagreements={}, valid_pixels=valid, gt_available=target is not None)
            for key in POLICIES:
                computed = semantic_metrics(record["metrics"][key]["confusion"])
                values.extend(computed[metric] for metric in SEMANTIC_FIELDS)
        table.writerow([stamp, start, (stamp-scene["q1_start_us"])/1e6, record["phase"],
                        row["event_count"], step["mean_retention"], step["inactive_patch_fraction"],
                        target is not None, *values])
    if progress.completed != progress.total:
        raise ValueError("Prepared stream ended before the full warmup and episode were consumed")

    reports = {name: accumulator.summary() for name, accumulator in accumulators.items()}
    for report in reports.values():
        for group in (*report["groups"].values(), *report["elapsed_bins"]):
            group["metrics"] = {key: semantic_metrics(group["metrics"][key]["confusion"]) for key in POLICIES}
    return reports


def run_worker(args):
    digest = sha256_file(args.source_plan)
    if digest != args.source_plan_sha256:
        raise ValueError("Source plan changed before worker launch")
    plan = source_plan(args.source_plan)
    scene = next(scene for scene in plan["scenes"] if scene["id"] == args.worker)
    activity = ActivityIndex.load(plan["activity_manifest"])
    if activity.identity["manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("Source activity manifest changed")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name("." + output.name + ".partial-" + uuid4().hex)
    staging.mkdir()
    progress = InputProgress(scene, args.worker_status, episode_phase="evaluating native episode")
    progress.report("loading T32 checkpoint and frozen Semantic head", force=True)
    backend = SequenceActivityGateBackend(plan["models"][CONDITION], plan["project_root"],
        data_root=plan["data_root"], device="cuda", half_occupancy=args.half_occupancy, radius=args.radius)
    try:
        with (staging / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
            scopes = evaluate(scene, backend, activity, progress, csv.writer(stream))
        progress.report("saving metrics", force=True)
        save(staging / "metrics.json", dict(study=STUDY, source_plan_sha256=digest,
            scene=scene, models=backend.identity, scopes=scopes,
            fixed_car_roi=list(UCITY_ROI) if scene["sequence"] == UCITY else None))
    finally:
        backend.close()
    if sha256_file(args.source_plan) != digest or output.exists():
        raise ValueError("Source plan or output changed during inference")
    files = {name: sha256_file(staging / name) for name in ("frames.csv", "metrics.json")}
    (staging / "_SUCCESS").write_text("Matched native inputs and both state policies evaluated.\n")
    staging.rename(output)
    save(args.worker_result, dict(scene=scene["id"], files=files))
    progress.report("completed", force=True)


def execute(args):
    digest = sha256_file(args.source_plan)
    plan = source_plan(args.source_plan)
    validate_sources(plan)
    assets = source_assets(plan, (CONDITION,))
    for source in (args.source_plan.parent, Path(plan["source_summary"]).resolve().parent,
                   Path(plan["data_root"]).resolve()):
        if args.output == source or args.output.is_relative_to(source) or source.is_relative_to(args.output):
            raise ValueError("Use a separate output directory from the review, Semantic study and data")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.name != ".lock" for path in args.output.iterdir()):
            raise FileExistsError("Existing results or partial attempts are preserved; choose a new --output")
        identity = dict(study=STUDY, source_plan=str(args.source_plan), source_plan_sha256=digest,
            half_occupancy=args.half_occupancy, radius_patches=args.radius, condition=CONDITION,
            policies=list(POLICIES))
        save(args.output / "plan.json", dict(identity, source_assets=assets, scenes=plan["scenes"]))
        jobs = [dict(name=scene["id"], label=f'{scene["sequence"]} | {CONDITION} {CONDITION_LABEL}',
                     kind=STUDY, remaining_cache_bytes=0) for scene in plan["scenes"]]
        completed = {}

        def command(job, status, result):
            return [sys.executable, "-u", str(Path(__file__).resolve()),
                "--worker", job["name"], "--source-plan", str(args.source_plan), "--source-plan-sha256", digest,
                "--output", str(args.output / job["name"]), "--half-occupancy", str(args.half_occupancy),
                "--radius", str(args.radius), "--worker-status", str(status), "--worker-result", str(result)]

        def accept(name, result):
            output = args.output / name
            if (result["scene"] != name or not (output / "_SUCCESS").is_file()
                    or result["files"] != {key: sha256_file(output / key) for key in ("frames.csv", "metrics.json")}):
                raise ValueError(f"Incomplete or inconsistent GPU result: {name}")
            report = read(output / "metrics.json")
            expected = next(scene for scene in plan["scenes"] if scene["id"] == name)
            gate = report["models"]["gate"]
            if (report["source_plan_sha256"] != digest or report["scene"] != expected
                    or gate["half_occupancy"] != args.half_occupancy or gate["radius_patches"] != args.radius):
                raise ValueError(f"Result uses a different plan or scene: {name}")
            completed[name] = dict(files=result["files"], scopes={scope: section["groups"]
                for scope, section in report["scopes"].items()})

        for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[env] = "1"
        print(f"{CONDITION} {CONDITION_LABEL} | 通常更新 / 局所活動ゲート | 最大{min(len(jobs), len(args.gpus))} GPU並列", flush=True)
        run_parallel(jobs, args.gpus, scratch=args.output, state_dir=args.output / "logs",
            lock_fd=lock.fileno(), worker_command=command, on_complete=accept, idle_devices=idle_placement_gpus)
        validate_sources(plan)
        if (set(completed) != {job["name"] for job in jobs} or sha256_file(args.source_plan) != digest
                or source_assets(plan, (CONDITION,)) != assets):
            raise ValueError("Missing comparison results or changed source assets")
        save(args.output / "summary.json", dict(identity, episodes=completed))
        (args.output / "_SUCCESS").write_text("Both matched activity-gate episodes verified.\n")
        print(f"Completed: {args.output / 'summary.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Show defaults without opening data or checkpoints")
    modes.add_argument("--follow", action="store_true", help="Save and follow the evaluation log")
    modes.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--source-plan", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209/plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/sequence_activity_gate_20261211")
    parser.add_argument("--half-occupancy", type=float, default=DEFAULT_HALF_OCCUPANCY)
    parser.add_argument("--radius", type=int, default=DEFAULT_RADIUS)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    parser.add_argument("--source-plan-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    validate_gate(args.half_occupancy, args.radius)
    args.source_plan, args.output = args.source_plan.expanduser().resolve(), args.output.expanduser().resolve()
    if args.plan:
        print(f"{CONDITION} {CONDITION_LABEL} | UCity／Rittenhouse | 通常更新 / 局所活動ゲート")
        print(f"更新候補の重みが50%になる発火画素率 {args.half_occupancy:.2%}、近傍半径 {args.radius} パッチ")
        print(f"Source plan: {args.source_plan}\nOutput: {args.output}")
    elif args.follow:
        command = [sys.executable, "-u", "-m", "tools.eval_sequence_activity_gate",
            "--source-plan", str(args.source_plan), "--output", str(args.output),
            "--half-occupancy", str(args.half_occupancy), "--radius", str(args.radius),
            "--gpus", ",".join(args.gpus)]
        return launch_and_follow(command,
                                 args.output.with_name(args.output.name + ".log"))
    elif args.worker:
        run_worker(args)
    else:
        _run([sys.executable, "-m", "pytest", "-q", "tests/test_sequence_activity_gate_server.py"],
             env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
