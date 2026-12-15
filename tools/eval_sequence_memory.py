"""Compare current inputs, native LSTM, selective memories and optional RGB oracles."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.activity_quantiles import ActivityIndex
from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import sha256_file
from event_state.evaluation.d5_video import render, video_files, publish_review
from event_state.evaluation.placement_feature_panels import select_panel_font
from event_state.evaluation.sequence_memory import LABELS, MemoryBackend, policies, validate_thresholds
from event_state.evaluation.sequence_memory_metrics import evaluate, summary_lines
from event_state.evaluation.sequence_memory_teacher import MemoryTeacher, TEACHER_SOURCES
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.eval_sequence_activity_gate import CONDITION, CONDITION_LABEL, UCITY, UCITY_ROI, source_plan
from tools.placement_gpu import idle_placement_gpus
from tools.render_sequence_retention_episode import InputProgress, read, save, source_assets
from tools.render_sequence_retention_review import validate_sources
from tools.run_memory_ablation import _run
from tools.run_temporal_downstream import idle_gpus

STUDY = "sequence_memory"
FIELDS = ("format_version", "dim", "backbone_sha256", "source_plan_sha256", "training_sequences",
          "teacher_source", "seed", "steps", "max_frames_per_sequence", "supervision")


def controller_info(path, digest, backbone):
    if path is None:
        return None
    if not (path.parent / "_SUCCESS").is_file():
        raise ValueError("D5 training has not completed")
    report = read(path.parent / "summary.json")
    if (report.get("study") != "sequence_memory_train" or report.get("condition") != CONDITION
            or report["format_version"] != 1 or report["dim"] != 384 or report["steps"] < 1
            or report["source_plan_sha256"] != digest or report["backbone_sha256"] != backbone
            or report["training_sequences"] != load_common("m3ed")["splits"]["train"]
            or report["teacher_source"] not in TEACHER_SOURCES
            or report["controller_sha256"] != sha256_file(path)):
        raise ValueError("D5 controller, source, backbone or training split mismatch")
    if report["max_frames_per_sequence"] is not None:
        raise ValueError("A smoke test controller cannot be scored as a full train3 run")
    return dict(path=str(path), sha256=report["controller_sha256"], **{k: report[k] for k in FIELDS})


def load_controller(info, device):
    if info is None:
        return None
    import torch
    from event_state.models.selective_memory import MemoryController

    payload = torch.load(info["path"], map_location="cpu", weights_only=True)
    if (sha256_file(info["path"]) != info["sha256"] or any(payload[k] != info[k] for k in FIELDS)
            or not all(torch.isfinite(v).all() for v in payload["controller"].values())):
        raise ValueError("Invalid D5 controller metadata or weights")
    model = MemoryController(dim=info["dim"])
    model.load_state_dict(payload["controller"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def describe(args, plan):
    digest = sha256_file(args.source_plan)
    backbone = plan["models"][CONDITION]["h"]["backbone_sha256"]
    controller = controller_info(args.controller, digest, backbone)
    names = policies(event_only=args.event_only, learned=controller is not None)
    identity = dict(study=STUDY, condition=CONDITION, condition_label=CONDITION_LABEL, backbone_sha256=backbone,
                source_plan=str(args.source_plan), source_plan_sha256=digest, reseed_onset=args.reseed_onset,
                occupancy=args.occupancy, stability=args.stability, controller=controller,
                teacher_source=None if args.event_only else args.teacher_source, policies=list(names),
                labels={k: LABELS[k] for k in names})
    if args.d5_video:
        font = select_panel_font(None)
        identity["video"] = dict(rgb_order=args.rgb_order, font=str(font) if font else None)
    return identity


def artifact_hashes(folder, scene, identity):
    files = ["frames.csv", "metrics.json"]
    if "video" in identity:
        files.extend(video_files(scene))
    return {name: sha256_file(folder / name) for name in files}


def run_worker(args):
    plan = source_plan(args.source_plan)
    identity = describe(args, plan)
    if identity["source_plan_sha256"] != args.source_plan_sha256 or (
            (identity["controller"] or {}).get("sha256") != args.controller_sha256):
        raise ValueError("Source plan or controller changed before worker launch")
    scene = next(s for s in plan["scenes"] if s["id"] == args.worker)
    activity = ActivityIndex.load(plan["activity_manifest"])
    if activity.identity["manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("Source activity manifest changed")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    staging = output.with_name("." + output.name + ".partial-" + uuid4().hex)
    staging.mkdir()
    progress = InputProgress(scene, args.worker_status, episode_phase="evaluating memory policies")
    progress.report("loading frozen T32 and heads", force=True)
    backend = MemoryBackend(plan["models"][CONDITION], plan["project_root"],
                            data_root=plan["data_root"], device="cuda")
    try:
        controller = load_controller(identity["controller"], backend.device)
        teacher = None if args.event_only else MemoryTeacher(backend, source=args.teacher_source)
        backend.configure(teacher=teacher, controller=controller, occupancy=args.occupancy,
            stability=args.stability, reseed_us=scene["q1_start_us"] if args.reseed_onset else None,
            roi=UCITY_ROI if scene["sequence"] == UCITY else None)
        if args.d5_video:
            scopes = render(scene, staging, backend, activity, identity["video"], args.worker_status)
            progress.completed = progress.total
        else:
            with (staging / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
                scopes = evaluate(scene, backend, activity, progress, csv.writer(stream))
        progress.report("checking inputs and saving metrics", force=True)
        if teacher is not None:
            teacher.verify()
        save(staging / "metrics.json", dict(identity=identity, scene=scene, models=backend.identity,
             teacher=None if teacher is None else teacher.identity, scopes=scopes))
    finally:
        backend.close()
    if describe(args, plan) != identity or output.exists():
        raise ValueError("Plan, controller or output changed during evaluation")
    files = artifact_hashes(staging, scene, identity)
    (staging / "_SUCCESS").write_text("All memory policies evaluated on the same inputs.\n")
    staging.rename(output)
    save(args.worker_result, dict(scene=scene["id"], files=files))
    progress.report("completed", force=True)


def collect(output, scene, identity, result):
    if (result["scene"] != scene["id"] or not (output / "_SUCCESS").is_file()
            or result["files"] != artifact_hashes(output, scene, identity)):
        raise ValueError(f"Incomplete or inconsistent GPU result: {output}")
    report = read(output / "metrics.json")
    model, teacher = report["models"], report["teacher"]
    if (report["identity"] != identity or report["scene"] != scene
            or model["backbone_sha256"] != identity["backbone_sha256"]
            or model["policies"] != identity["policies"]
            or model["reseed_us"] != (scene["q1_start_us"] if identity["reseed_onset"] else None)
            or (teacher is None) != (identity["teacher_source"] is None)):
        raise ValueError(f"Different scene or memory policies: {output}")
    if teacher is not None:
        info = teacher["sequences"][scene["sequence"]]
        if (teacher["source"] != identity["teacher_source"] or len(teacher["sequences"]) != 1
                or info["split"] != "val" or info["reads"] != scene["frames"] + scene["warmup_frames_before_start"]):
            raise ValueError("Teacher coverage or validation split mismatch")
    scopes = {key: {"groups": value["groups"]} for key, value in report["scopes"].items()}
    expected = {"image", "fixed_car_roi"} if scene["sequence"] == UCITY else {"image"}
    if set(scopes) != expected or any(
            scope["groups"]["all"]["frames"] != scene["frames"] or
            set(scope["groups"]["all"]["metrics"]) != set(identity["policies"]) for scope in scopes.values()):
        raise ValueError("Incomplete scene metrics")
    return dict(files=result["files"], teacher=teacher, scopes=scopes)


def options(args, output):
    values = ["--source-plan", str(args.source_plan), "--output", str(output),
              "--occupancy", str(args.occupancy), "--stability", str(args.stability),
              "--gpus", ",".join(args.gpus)]
    if args.d5_video:
        values += ["--d5-video", "--rgb-order", args.rgb_order]
    else:
        values += ["--event-only"] if args.event_only else ["--teacher-source", args.teacher_source]
    if args.controller:
        values += ["--controller", str(args.controller)]
    if args.reseed_onset:
        values += ["--reseed-onset"]
    return values


def execute(args):
    plan = source_plan(args.source_plan)
    identity = describe(args, plan)
    validate_sources(plan)
    assets = source_assets(plan, (CONDITION,))
    sources = [args.source_plan.parent, Path(plan["source_summary"]).resolve().parent,
               Path(plan["data_root"]).resolve()]
    if args.controller:
        sources.append(args.controller.parent)
    if any(args.output.is_relative_to(root) or root.is_relative_to(args.output) for root in sources):
        raise ValueError("Use a separate output directory for the memory study")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "plan.json", dict(identity, source_assets=assets, scenes=plan["scenes"]))
    jobs = [dict(name=s["id"], label=f'{s["sequence"]} | {CONDITION} {CONDITION_LABEL}',
                 kind=STUDY, remaining_cache_bytes=0) for s in plan["scenes"]]

    def command(job, status, result):
        args_list = options(args, args.output / job["name"])
        if identity["controller"]:
            args_list += ["--controller-sha256", identity["controller"]["sha256"]]
        return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job["name"], *args_list,
                "--source-plan-sha256", identity["source_plan_sha256"],
                "--worker-status", str(status), "--worker-result", str(result)]

    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[env] = "1"
    title = f"{CONDITION} {CONDITION_LABEL} | " + " / ".join(f"{k} {v}" for k, v in identity["labels"].items())
    print(f"{title} | 最大{min(len(jobs), len(args.gpus))} GPU並列", flush=True)
    results = run_parallel(jobs, args.gpus, scratch=args.output, state_dir=args.output / "logs",
                           worker_command=command, idle_devices=idle_placement_gpus)
    validate_sources(plan)
    if (set(results) != {j["name"] for j in jobs} or describe(args, plan) != identity
            or source_assets(plan, (CONDITION,)) != assets):
        raise ValueError("Missing memory results or changed source assets")
    completed, lines = {}, [title]
    for scene in plan["scenes"]:
        name = scene["id"]
        completed[name] = collect(args.output / name, scene, identity, results[name])
        lines += [scene["sequence"], *summary_lines(completed[name]["scopes"], identity["labels"])]
    text = "\n".join(lines)
    report = dict(identity, episodes=completed)
    if args.d5_video:
        prior = ROOT / "outputs/sequence_memory_20261213_event_with_controller"
        report["comparison_check"] = publish_review(args.output, plan["scenes"], identity, prior, text)
        print(f"動画・各時刻の指標 | {args.output / 'index.html'}", flush=True)
    save(args.output / "summary.json", report)
    (args.output / "comparison.txt").write_text(text + "\n", encoding="utf-8")
    (args.output / "_SUCCESS").write_text("Both memory episodes verified.\n")
    print(text, flush=True)
    print(f"Completed: {args.output / 'summary.json'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Print conditions without accessing data")
    modes.add_argument("--follow", action="store_true", help="Save and follow the evaluation log")
    modes.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--source-plan", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209/plan.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--event-only", action="store_true", help="Omit RGB teachers, D3 and D4")
    source.add_argument("--d5-video", action="store_true",
                        help="Replay the trained event-only D5 gate and save synchronized Semantic videos")
    parser.add_argument("--rgb-order", choices=("stored", "swap-rb"), default="swap-rb",
                        help="Reference display only, never fed into D5")
    source.add_argument("--teacher-source", choices=TEACHER_SOURCES, default="auto")
    parser.add_argument("--controller", type=Path, help="Add D5 with a completed train3 controller.pt")
    parser.add_argument("--occupancy", type=float, default=.01, help="D2 active pixel fraction")
    parser.add_argument("--stability", type=float, default=.95, help="D4 min teacher cosine for holding")
    parser.add_argument("--reseed-onset", action="store_true", help="Reinitialize D2–D5 at the archived Q1 boundary")
    parser.add_argument("--source-plan-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--controller-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.d5_video:
        if args.reseed_onset or args.occupancy != .01:
            parser.error("--d5-video uses the original continuous replay with D2 occupancy 0.01")
        args.event_only = True
        args.controller = args.controller or ROOT / "outputs/sequence_memory_train_20261213/controller.pt"
        args.output = args.output or ROOT / "outputs/d5_video_20261215"
    validate_thresholds(args.occupancy, args.stability)
    suffix = ("_event" if args.event_only else "") + ("_with_controller" if args.controller else "")
    suffix += "_onset" if args.reseed_onset else ""
    args.output = (args.output or ROOT / f"outputs/sequence_memory_20261213{suffix}").expanduser().resolve()
    args.source_plan = args.source_plan.expanduser().resolve()
    if args.controller:
        args.controller = args.controller.expanduser().resolve()
    if args.plan:
        print(f"{CONDITION} {CONDITION_LABEL} | UCity／Rittenhouse | 最大{min(2, len(args.gpus))} GPU並列")
        for name in policies(event_only=args.event_only, learned=args.controller is not None):
            print(name, LABELS[name])
        print(f"D2 発火画素率 {args.occupancy:.2%} | 開始時再初期化 {args.reseed_onset}")
        if not args.event_only:
            print(f"D4 保存時との類似度 {args.stability} | RGB教師 {args.teacher_source}")
        if args.controller:
            print(f"D5 ゲート {args.controller}")
        if args.d5_video:
            print(f"追加学習なし | RGB表示 {args.rgb_order} | {args.output / 'index.html'}")
        print(f"Source plan: {args.source_plan}\nOutput: {args.output}")
    elif args.follow:
        return launch_and_follow([sys.executable, "-u", "-m", "tools.eval_sequence_memory",
                                  *options(args, args.output)], args.output.with_name(args.output.name + ".log"))
    elif args.worker:
        run_worker(args)
    else:
        tests = ["tests/test_selective_memory_server.py", "tests/test_sequence_memory_metrics_server.py",
                 "tests/test_sequence_memory_teacher_server.py"]
        if args.d5_video:
            from event_state.evaluation.comparison_timing import ffmpeg_executable
            print(f"D5動画のCPU事前検査 | {ffmpeg_executable()}", flush=True)
            tests += ["tests/test_d5_video_panels_server.py", "tests/test_d5_video_server.py",
                      "tests/test_d5_video_stdlib.py"]
        _run([sys.executable, "-m", "pytest", "-q", *tests],
             env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        execute(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
