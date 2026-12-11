"""Compare z, fixed z masks, and event-flow z masks on the native UCity clip."""
from __future__ import annotations

import argparse
import csv
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.activity_quantiles import ActivityIndex
from event_state.dense.protocol import sha256_file
from event_state.evaluation.sequence_mask_flow import FLOW_PARAMETERS
from event_state.evaluation.sequence_mask_tracking import MASK_POLICIES, TRACKING_PARAMETERS
from event_state.evaluation.sequence_retention_backend import SequenceRetentionBackend
from event_state.evaluation.sequence_retention_metrics import CAR_CLASS, IGNORE_INDEX, EpisodeMetrics
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.eval_sequence_activity_gate import CONDITION, CONDITION_LABEL, UCITY, UCITY_ROI, source_plan
from tools.placement_gpu import idle_placement_gpus
from tools.render_sequence_retention_episode import InputProgress, checked_mask, read, save, source_assets
from tools.render_sequence_retention_review import validate_sources
from tools.run_memory_ablation import _run
from tools.run_temporal_downstream import idle_gpus


STUDY = "ucity_mask_tracking"
POLICIES = MASK_POLICIES
INTERVALS = ((5, 10), (10, 20), (5, 20), (40, None))
METRICS = ("car_IoU", "car_recall", "car_to_road_fraction", "car_false_positive_rate",
           "car_gt_pixels", "noncar_gt_pixels", "car_false_positive_pixels")
FILES = ("frames.csv", "metrics.json")
LABEL = f"{CONDITION} {CONDITION_LABEL} | z / z＋固定マスク / z＋Flow追跡"


class EncoderOnlyBackend(SequenceRetentionBackend):
    """Read the saved z head once per display input and expose the same GEP crop."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.identity.pop("h_execution")
        self.identity.update(evaluated_head="z", state_policy="encoder only; mask tracker starts at clip start")

    def step(self, frame):
        value, position = self._frame_input(frame)
        patch_size = int(self.model.event_encoder.patch_size)
        grid = tuple(size // patch_size for size in self.frame_size)
        with self._torch.inference_mode():
            z = self.model.encode_event(value)
            prediction = self._prediction(z[0], "z", grid)
        self._sequence, self._timestamp, self._frame_index = position
        signal = 1 - frame["events"][1, 4:356]
        event_image = self._torch.maximum((signal * 255).round(), signal > 0).to(self._torch.uint8).numpy()
        return prediction, event_image


def ucity_scene(plan):
    scene = next(s for s in plan["scenes"] if s["sequence"] == UCITY)
    if scene["q1_start_us"] not in scene["timestamps_us"] or not scene["q1_end_us"] < scene["timestamps_us"][-1]:
        raise ValueError("Expected the archived UCity onset and recovery on the native clock")
    return scene


def add_frame(accumulator, stamp, start, predictions, target, selection=None):
    from event_state.evaluation.semantic_joint_evaluation import confusion, semantic_metrics

    matrices = {}
    if target is not None:
        if isinstance(selection, tuple):
            matrices = {key: confusion(value, target, selection) for key, value in predictions.items()}
        elif selection is None:
            matrices = {key: confusion(value, target) for key, value in predictions.items()}
        else:
            matrices = {key: confusion(value[selection], target[selection]) for key, value in predictions.items()}
    valid = sum(map(sum, matrices["z"])) if matrices else 0
    row = accumulator.update(stamp, start, confusions=matrices, disagreements={}, valid_pixels=valid,
                             gt_available=target is not None)
    return {key: semantic_metrics(row["metrics"][key]["confusion"]) for key in POLICIES}


def select_metrics(metrics):
    return {key: metrics[key] for key in METRICS}


def mask_support(mask, target):
    """Report seed/footprint support for auditing the tracked object after inference."""
    x0, y0, x1, y1 = UCITY_ROI
    ys, xs = mask.nonzero()
    gt = target[mask] if target is not None else None
    return dict(pixels=int(xs.size), bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                pixels_in_fixed_car_roi=int(mask[y0:y1, x0:x1].sum()),
                reference_valid_pixels=int((gt != IGNORE_INDEX).sum()) if gt is not None else None,
                reference_car_pixels=int((gt == CAR_CLASS).sum()) if gt is not None else None)


def scope_report(accumulator):
    """Use pooled integer confusion in each interval, including late low activity."""
    from event_state.evaluation.semantic_joint_evaluation import semantic_metrics

    report = accumulator.summary()
    bins = report["elapsed_bins"]
    focus = {}
    for start, end in INTERVALS:
        selected = [b for b in bins if start <= b["bin"] and (end is None or b["bin"] < end)]
        label = f"{start}-{end}" if end is not None else f"{start}-end_of_low_activity"
        pooled = {}
        for policy in POLICIES:
            matrices = [b["metrics"][policy]["confusion"] for b in selected]
            pooled[policy] = select_metrics(semantic_metrics([
                [sum(matrix[i][j] for matrix in matrices) for j in range(11)] for i in range(11)]))
        focus[label] = dict(frames=sum(b["frames"] for b in selected), metrics=pooled)
    for group in (*report["groups"].values(), *bins):
        group["metrics"] = {key: semantic_metrics(group["metrics"][key]["confusion"]) for key in POLICIES}
    report["focus_intervals"] = focus
    return report


def evaluate(scene, frames, activity, backend, tracker, table, progress):
    from collections import Counter

    onset = scene["q1_start_us"]
    skipped = scene["warmup_frames_before_start"]
    backend._frame_index = skipped
    scopes = {name: EpisodeMetrics(POLICIES, scene) for name in ("image", "fixed_car_roi")}
    footprint = None
    seed = None
    footprint_support = None
    actions = {"fixed_action": Counter(), "flow_action": Counter()}
    table.writerow(["timestamp_us", "window_start_us", "elapsed_since_onset_s", "event_count", "gt_available",
                    "tracking", *(f"{scope}_{policy}_{metric}" for scope in
                    ("image", "fixed_car_roi", "pre_onset_saved_mask") for policy in POLICIES for metric in METRICS)])
    for index, frame in enumerate(progress.inputs(islice(frames, progress.total)), start=1):
        stamp, start = frame["timestamp"], frame["previous_timestamp"]
        row = activity.lookup(UCITY, stamp)
        if frame["sequence_name"] != UCITY or any(row[k] != frame[k] for k in ("previous_timestamp", "event_count")):
            raise ValueError(f"Input differs from the archived UCity clock/activity at {stamp}")
        if index <= skipped:
            continue
        if stamp != scene["timestamps_us"][index - skipped - 1]:
            raise ValueError(f"Missing or reordered UCity display frame at {stamp}")
        z, event_image = backend.step(frame)
        step = tracker.step(z, event_image)
        predictions, diagnostics = step["predictions"], step["diagnostics"]
        if set(predictions) != set(POLICIES):
            raise ValueError("A matched mask-tracking policy has no prediction")
        for name in actions:
            actions[name][diagnostics[name]] += 1
        if stamp == onset:
            saved = tracker.mask_for("z_fixed_mask")
            if saved is not None and saved.any():
                footprint = saved.copy()
                scopes["pre_onset_saved_mask"] = EpisodeMetrics(POLICIES, dict(scene,
                    timestamps_us=[clock for clock in scene["timestamps_us"] if clock > onset]))

        # The model and tracker have already advanced. Target pixels are used only here.
        target = backend.ground_truth(UCITY, stamp)
        if target is not None:
            target = checked_mask(target, backend.frame_size, target=True)
        if seed is None and tracker.initial_mask is not None:
            seed = dict(timestamp_us=stamp, **mask_support(tracker.initial_mask, target))
        if stamp == onset and footprint is not None:
            footprint_support = dict(timestamp_us=stamp, **mask_support(footprint, target))
        results = [add_frame(scopes["image"], stamp, start, predictions, target),
                   add_frame(scopes["fixed_car_roi"], stamp, start, predictions, target, UCITY_ROI)]
        if footprint is not None and stamp > onset:
            results.append(add_frame(scopes["pre_onset_saved_mask"], stamp, start, predictions, target, footprint))
        metrics = [result[k][metric] for result in results for k in POLICIES for metric in METRICS]
        if len(results) == 2:
            metrics.extend([None] * (len(POLICIES) * len(METRICS)))
        table.writerow([stamp, start, (stamp - onset) / 1e6, row["event_count"], target is not None,
                        json.dumps(diagnostics, separators=(",", ":"), allow_nan=False), *metrics])
    if progress.completed != progress.total:
        raise ValueError("UCity stream ended before the last archived frame")
    return dict(scopes={name: scope_report(value) for name, value in scopes.items()},
                first_seed=seed, tracking_actions={key: dict(value) for key, value in actions.items()},
                fixed_car_roi=list(UCITY_ROI), pre_onset_saved_mask=footprint_support)


def worker(args):
    import cv2
    from event_state.activity_reporting import validate_activity_source
    from event_state.dense.source import prepared_frames
    from event_state.evaluation.sequence_mask_tracking import SequenceMaskTracker

    cv2.setNumThreads(1)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    if sha256_file(args.source_plan) != args.source_sha:
        raise ValueError("Source plan changed before UCity replay")
    plan = source_plan(args.source_plan)
    scene = ucity_scene(plan)
    activity = ActivityIndex.load(plan["activity_manifest"])
    if activity.identity["manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("Archived activity manifest changed")
    progress = InputProgress(scene, args.worker_status, warmup_phase="checking earlier input clock",
                             episode_phase="comparing UCity masks")
    progress.report("loading T32 encoder and z head", force=True)
    backend = EncoderOnlyBackend(plan["models"][CONDITION], plan["project_root"], data_root=plan["data_root"])
    try:
        validate_activity_source(activity, UCITY, read(backend.prepared_root / UCITY / "metadata.json"))
        frames = prepared_frames(backend.prepared_root, UCITY, backend.cfg, "m3ed")
        with (args.output / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
            report = evaluate(scene, frames, activity, backend, SequenceMaskTracker(), csv.writer(stream), progress)
        progress.report("saving mask-tracking metrics", force=True)
        save(args.output / "metrics.json", dict(report, study=STUDY, scene=scene, model=backend.identity,
            source_plan_sha256=args.source_sha, tracking_parameters=TRACKING_PARAMETERS, flow_parameters=FLOW_PARAMETERS))
    finally:
        backend.close()
    save(args.worker_result, dict(files={name: sha256_file(args.output / name) for name in FILES}))
    progress.report("completed", force=True)


def execute(args):
    digest = sha256_file(args.source_plan)
    plan = source_plan(args.source_plan)
    scene = ucity_scene(plan)
    validate_sources(plan)
    assets = source_assets(plan, (CONDITION,))
    for source in (args.source_plan.parent, Path(plan["source_summary"]).resolve().parent, Path(plan["data_root"]).resolve()):
        if args.output.is_relative_to(source) or source.is_relative_to(args.output):
            raise ValueError("Use a separate output directory from the source review, Semantic study and data")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.name != ".lock" for path in args.output.iterdir()):
            raise FileExistsError("Existing results are preserved; choose a new --output")
        identity = dict(study=STUDY, condition=CONDITION, policies=list(POLICIES), scene=scene,
                        source_plan_sha256=digest, tracking_parameters=TRACKING_PARAMETERS, flow_parameters=FLOW_PARAMETERS)
        save(args.output / "plan.json", dict(identity, source_plan=str(args.source_plan), source_assets=assets))
        staging = args.output / (".partial-" + uuid4().hex)
        staging.mkdir()
        job = dict(name="ucity", kind=STUDY, label=LABEL, remaining_cache_bytes=0)

        def command(_job, status, result):
            return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--source-plan", str(args.source_plan),
                    "--source-sha", digest, "--output", str(staging), "--worker-status", str(status), "--worker-result", str(result)]

        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
        print(f"{LABEL} | 共通入力・最大1 GPU", flush=True)
        results = run_parallel([job], args.gpus, scratch=args.output, state_dir=args.output / "logs",
                               lock_fd=lock.fileno(), worker_command=command, idle_devices=idle_placement_gpus)
        files = results["ucity"]["files"]
        report = read(staging / "metrics.json")
        scopes = report["scopes"]
        validate_sources(plan)
        if (files != {name: sha256_file(staging / name) for name in FILES}
                or sha256_file(args.source_plan) != digest or source_assets(plan, (CONDITION,)) != assets
                or any(report[field] != identity[field] for field in
                       ("scene", "source_plan_sha256", "tracking_parameters", "flow_parameters"))
                or any(scopes[key]["processed_frames"] != scene["frames"]
                       for key in ("image", "fixed_car_roi"))):
            raise ValueError("UCity source or output changed while evaluating")
        for name in FILES:
            (staging / name).rename(args.output / name)
        save(args.output / "summary.json", dict(identity, files=files, first_seed=report["first_seed"],
             tracking_actions=report["tracking_actions"], fixed_car_roi=report["fixed_car_roi"],
             pre_onset_saved_mask=report["pre_onset_saved_mask"],
             scopes={key: {"groups": {phase: {policy: select_metrics(value["metrics"][policy]) for policy in POLICIES}
                                     for phase, value in scope["groups"].items()}, "focus_intervals": scope["focus_intervals"]}
                     for key, scope in scopes.items()}))
        (args.output / "_SUCCESS").write_text("Matched event-only UCity replay verified.\n")
        print(f"Completed: {args.output / 'summary.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--follow", action="store_true")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    parser.add_argument("--source-plan", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209/plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/ucity_mask_tracking_20261211")
    parser.add_argument("--source-sha", help=argparse.SUPPRESS)
    parser.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.source_plan, args.output = (p.expanduser().resolve() for p in (args.source_plan, args.output))
    if args.plan:
        print(f"{LABEL}\nSource plan: {args.source_plan}\nOutput: {args.output}")
    elif args.follow:
        command = [sys.executable, "-u", "-m", "tools.eval_ucity_mask_tracking", "--source-plan", str(args.source_plan),
                   "--output", str(args.output), "--gpus", ",".join(args.gpus)]
        return launch_and_follow(command, args.output.with_name(args.output.name + ".log"))
    elif args.worker:
        worker(args)
    else:
        _run([sys.executable, "-m", "pytest", "-q", "tests/test_sequence_mask_flow_server.py",
              "tests/test_sequence_mask_tracking_server.py"], env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
