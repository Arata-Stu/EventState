#!/usr/bin/env python3
"""Review T16/T32 Semantic recognition around natural low-activity episodes."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.activity_quantiles import ActivityIndex
from event_state.dense.protocol import sha256_file
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.encoder_only_semantic_progress import last_line
from tools.memory_ablation_progress import latest_dispatch, read, running
from tools.placement_gpu import idle_placement_gpus
from tools.render_full_evaluation import review_page
from tools.run_memory_ablation import _run, _save
from tools.sequence_length_conditions import label

STUDY = "sequence_retention_review"
CONDITIONS = ("E1_b12_skip_seq16", "E1_b12_skip_seq32")
READOUTS = ("z", "h_keep", "h_onset_reset")
SELECTION = ROOT / "docs/evaluation_records/20261125_semantic_low_activity_intervals.json"
JST = timezone(timedelta(hours=9))
TITLE = "T16／T32：自然低活動でのSemantic認識"
NOTE = ("上段はRGB・イベント・InternImage疑似ラベル、中段はT16、下段はT32。"
        "各モデルは左からz、h履歴保持、低活動開始時に1回だけリセットしたhです。"
        "系列先頭から全入力で状態を更新します。固定ROIは物体追跡の正解ではありません。")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "preflight", "status", "watch"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--semantic-root", type=Path, default=ROOT / "outputs/stage2_sequence_length_semantic_20261208")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209")
    p.add_argument("--activity-manifest", type=Path, default=ROOT / "outputs/semantic_depth_activity_20261110/manifests/m3ed.json")
    p.add_argument("--selection", type=Path, default=SELECTION)
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--font", type=Path)
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    return p


def configure(a):
    for name in ("semantic_root", "output", "activity_manifest", "selection", "data_root"):
        setattr(a, name, getattr(a, name).expanduser().resolve())
    if a.font:
        a.font = a.font.expanduser().resolve()
    if not 1 <= a.interval <= 60:
        raise ValueError("Use --interval in [1,60]")
    if a.output == a.semantic_root or a.output in a.semantic_root.parents or a.semantic_root in a.output.parents:
        raise ValueError("The review must use a separate output directory")
    return a


def source_models(a):
    """Recheck completed readouts; live feature caches are not required."""
    from tools import run_sequence_length_semantic as semantic
    root = a.semantic_root
    if not (root / "_SUCCESS").is_file():
        raise ValueError("The source Semantic study is not complete")
    with (root / ".lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        identity, summary = read(root / "inputs.json"), read(root / "summary.json")
        if summary.get("study") != semantic.STUDY or identity.get("study") != semantic.STUDY:
            raise ValueError("Expected the completed sequence-length Semantic study")
        source = semantic.parser().parse_args([])
        for name in semantic.PATH_ARGS:
            value = root if name == "output" else identity["scratch"] if name == "scratch" else identity["paths"][name]
            setattr(source, name, Path(value))
        source.steps = identity["steps"]
        source.datasets, source.conditions = ["m3ed"], list(CONDITIONS)
        source = semantic.configure(source)
        if source.data != a.data_root:
            raise ValueError("Review data root differs from the evaluated inputs")
        checkpoints, baseline = semantic.checked_checkpoints(source), semantic.backend.load_baselines(source)
        if summary["baseline"] != baseline:
            raise ValueError("Source Semantic controls changed")
        snapshots = identity["data_snapshots"]
        semantic.backend.check_snapshot(snapshots["m3ed"])
        models = {}
        for condition in CONDITIONS:
            models[condition] = {}
            for feature in ("h", "z"):
                receipt = semantic.verify_saved(source, "m3ed", condition, feature,
                    checkpoints[f"m3ed_{condition}"], baseline, snapshots)
                if receipt != summary["semantic"][f"m3ed_{condition}_{feature}"]:
                    raise ValueError("Source summary differs from its verified receipt")
                models[condition][feature] = receipt
        return models


def build_plan(a):
    from event_state.evaluation.sequence_retention_scenes import select_scenes
    activity = ActivityIndex.load(a.activity_manifest)
    scenes = select_scenes(read(a.selection), activity)
    return dict(study=STUDY, version=1, project_root=str(ROOT), models=source_models(a), scenes=scenes,
        source_summary=str(a.semantic_root / "summary.json"),
        source_summary_sha256=sha256_file(a.semantic_root / "summary.json"),
        activity_manifest=str(a.activity_manifest), activity_manifest_sha256=activity.identity["manifest_sha256"],
        selection=str(a.selection), selection_sha256=sha256_file(a.selection), data_root=str(a.data_root),
        state_policies=list(READOUTS), object_tracking_evaluated=False,
        metric_scope="scene and semantic class; optional fixed image ROI; no instance identity annotations")


def validate_sources(plan):
    if (sha256_file(plan["source_summary"]) != plan["source_summary_sha256"]
            or sha256_file(plan["selection"]) != plan["selection_sha256"]
            or ActivityIndex.load(plan["activity_manifest"]).identity["manifest_sha256"] != plan["activity_manifest_sha256"]):
        raise ValueError("Review sources changed")


def checked_entry(output, run, plan_path, scene):
    from event_state.evaluation.comparison_timing import verify_video_timestamps
    run = Path(run)
    manifest = read(run / "manifest.json")
    if (not (run / "_SUCCESS").is_file() or manifest.get("study") != STUDY
            or manifest.get("version") != 1 or manifest.get("episode_id") != scene["id"]
            or manifest.get("scene") != scene or manifest.get("plan_sha256") != sha256_file(plan_path)):
        raise ValueError(f"Incomplete or different retention review: {run}")
    required = {"comparison.mp4", "frames.csv", "metrics.json", "predictions.h5"}
    if set(manifest.get("files", {})) != required:
        raise ValueError("Retention review lacks a required artifact")
    for name in required:
        if sha256_file(run / name) != manifest["files"][name]:
            raise ValueError(f"Review artifact changed: {run / name}")
    stamps, counts, windows, rates = [], [], [], []
    diagnostics = {metric: {f"{c}_{r}": [] for c in CONDITIONS for r in READOUTS}
                   for metric in ("mIoU", "car_IoU", "car_recall", "car_to_road_fraction")}
    reset_stamps = []
    with (run / "frames.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            stamp, count, window = (int(row[k]) for k in ("source_timestamp_us", "event_count", "window_us"))
            rate = float(row["event_rate_hz"])
            if (count < 0 or window <= 0 or not math.isclose(rate, count * 1e6 / window, rel_tol=1e-9)
                    or not math.isclose(float(row["video_time_s"]), (stamp-scene["start_us"])/1e6,
                                        rel_tol=0, abs_tol=.0000005)):
                raise ValueError("Retention CSV and native event clock differ")
            for metric, series in diagnostics.items():
                for key, values in series.items():
                    text = row[f"{key}_{metric}"]
                    value = float(text) if text else None
                    if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                        raise ValueError("Invalid frame metric in retention review")
                    values.append(value)
            if row["reset_before_this_input"] == "True":
                reset_stamps.append(stamp)
            stamps.append(stamp); counts.append(count); windows.append(window); rates.append(rate)
    if stamps != scene["timestamps_us"] or reset_stamps != [scene["reset_input_us"]]:
        raise ValueError("Retention review omitted a displayed input")
    verify_video_timestamps(run / "comparison.mp4", stamps, scene["end_us"])
    return dict(dataset="m3ed", task="semantic", sequence=scene["sequence"],
        src=(run / "comparison.mp4").relative_to(output).as_posix(),
        frames_csv=(run / "frames.csv").relative_to(output).as_posix(),
        duration_seconds=scene["duration_us"] / 1e6, timestamps_us=stamps,
        event_counts=counts, window_us=windows, rates_hz=rates,
        diagnostics=diagnostics, metrics_json=(run / "metrics.json").relative_to(output).as_posix(),
        prediction_archive=(run / "predictions.h5").relative_to(output).as_posix(),
        onset_seconds=(scene["q1_start_us"]-scene["start_us"]) / 1e6,
        low_end_seconds=(scene["q1_end_us"]-scene["start_us"]) / 1e6)


def worker_command(a, job, status, result, lock_fd, plan_path):
    command = [sys.executable, "-u", str(ROOT / "tools/render_sequence_retention_episode.py"),
        "--plan", str(plan_path), "--episode", job["name"], "--output", str(job["run"]), "--device", "cuda",
        "--worker-status", str(status), "--worker-result", str(result), "--parent-lock-fd", str(lock_fd)]
    if a.font:
        command += ["--font", str(a.font)]
    return command


def execute(a, plan):
    output = a.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = output / "plan.json"
        if plan_path.is_file():
            if read(plan_path) != plan:
                raise ValueError("Different review inputs; choose a new --output")
        elif any(p.name != ".lock" for p in output.iterdir()):
            raise FileExistsError("Existing unidentified output is preserved; choose a new --output")
        else:
            _save(plan_path, plan)
        (output / "_SUCCESS").unlink(missing_ok=True)
        _save(output / "status.json", dict(phase="validating", pid=os.getpid(), started_at=time.time()))
        template = (ROOT / "tools/templates/sequence_retention_review.html").read_text()
        labels = {c: c + " " + label(c) + "｜z／h保持／開始時1回reset" for c in CONDITIONS}
        entries, pending = {}, []
        for scene in plan["scenes"]:
            parent = output / "runs" / scene["id"]
            for run in sorted(parent.glob("render-*"), reverse=True):
                if (run / "_SUCCESS").is_file():
                    entries[scene["id"]] = checked_entry(output, run, plan_path, scene)
                    break
            if scene["id"] not in entries:
                pending.append(dict(name=scene["id"], label=scene["sequence"] + " | T16/T32 z・h保持・開始時reset",
                    kind="retention_review", remaining_cache_bytes=0,
                    run=str(parent / ("render-" + uuid4().hex))))
        def page():
            review_page(output, template, [entries[s["id"]] for s in plan["scenes"] if s["id"] in entries],
                        labels, title=TITLE, note=NOTE)
        page()
        monitor = None
        try:
            if pending:
                monitor = subprocess.Popen([sys.executable, "-u", "-m", "tools.render_sequence_retention_review",
                    "--output", str(output), "--watch", "--gpus", ",".join(a.gpus),
                    "--interval", str(a.interval), "--parent-pid", str(os.getpid())], cwd=ROOT)
                _save(output / "status.json", dict(phase="rendering", pid=os.getpid(), started_at=time.time()))
                def completed(key, result):
                    if result.get("episode_id") != key:
                        raise ValueError("Video worker returned another episode")
                    scene = next(s for s in plan["scenes"] if s["id"] == key)
                    entries[key] = checked_entry(output, Path(result["run"]), plan_path, scene)
                    validate_sources(plan)
                    page()
                run_parallel(pending, a.gpus, scratch=output, state_dir=output / "logs" / ("dispatch-" + uuid4().hex),
                    lock_fd=lock.fileno(), idle_devices=idle_placement_gpus,
                    worker_command=lambda j,s,r: worker_command(a,j,s,r,lock.fileno(),plan_path), on_complete=completed)
            validate_sources(plan)
            if set(entries) != {s["id"] for s in plan["scenes"]}:
                raise RuntimeError("Not all natural low-activity episodes were rendered")
            if source_models(a) != plan["models"]:
                raise ValueError("Source checkpoint/head receipts changed during the review")
            for scene in plan["scenes"]:
                checked_entry(output, (output / entries[scene["id"]]["src"]).parent, plan_path, scene)
            _save(output / "status.json", dict(phase="complete", pid=os.getpid(), finished_at=time.time()))
            (output / "_SUCCESS").write_text("Both natural low-activity videos, native clocks and source heads verified.\n")
            print(f"Completed retention review: {output / 'index.html'}", flush=True)
        except BaseException:
            _save(output / "status.json", dict(phase="failed", pid=os.getpid(), finished_at=time.time()))
            raise
        finally:
            if monitor is not None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()


def snapshot(output, gpu_count, now):
    plan = read(output / "plan.json")
    scenes = plan.get("scenes", [])
    dispatch = latest_dispatch(output)
    live = running(output)
    lines, complete = [], 0
    for scene in scenes:
        runs = sorted((output / "runs" / scene["id"]).glob("render-*"), reverse=True)
        done = False
        for run in runs:
            m = read(run / "manifest.json")
            files = m.get("files", {})
            if ((run / "_SUCCESS").is_file() and m.get("study") == STUDY and m.get("scene") == scene
                    and m.get("plan_sha256") == sha256_file(output / "plan.json")
                    and set(files) == {"comparison.mp4", "frames.csv", "metrics.json", "predictions.h5"}
                    and all((run / name).is_file() and (run / name).stat().st_size > 0 for name in files)):
                done = True
                break
        prefix = f"  {scene['sequence']} | T16/T32 z・h保持・開始時1回reset | "
        if done:
            complete += 1
            lines.append(prefix + "動画生成完了、親の最終照合は別")
            continue
        status = read(dispatch / f"{scene['id']}.status.json") if dispatch else {}
        text = status.get("phase", "待機")
        if status.get("gpu") is not None:
            text += f" | GPU {status['gpu']}"
        if status.get("completed_inputs") is not None:
            text += f" | {status['completed_inputs']}/{status.get('total_inputs', '?')}入力"
        remaining = status.get("remaining_seconds")
        if type(remaining) in (int, float) and math.isfinite(remaining) and remaining >= 0:
            end = datetime.fromtimestamp(now + remaining, JST)
            text += f" | 現在工程の概算残り{remaining / 60:.1f}分、{end:%m/%d %H:%M} JST"
        if dispatch:
            line = last_line(dispatch / f"{scene['id']}.log")
            if line:
                text += " | " + line[-180:]
        lines.append(prefix + text)
    done = bool(scenes) and complete == len(scenes) and (output / "_SUCCESS").is_file()
    lines.insert(0, f"自然低活動review {complete}/{len(scenes) or 2} | "
                 + ("完了" if done else "実行中" if live else "未起動または停止中"))
    lines.insert(1, "  対象: " + " / ".join(c + " " + label(c) for c in CONDITIONS))
    if not done:
        lines.append(f"  最大{min(gpu_count, len(scenes) or 2)} GPUで系列別に並列。新規学習なし。"
                     "GPU待ち・初期照合・未計測の動画書出し/最終照合を含む全体終了時刻は未確定。")
    else:
        lines.append(f"  閲覧: {output / 'index.html'}")
    return lines, done


def main(argv=None):
    p = parser()
    a = configure(p.parse_args(argv))
    if a.follow:
        forwarded = list(sys.argv[1:] if argv is None else argv)
        forwarded.remove("--follow")
        command = [str(ROOT / "env/bin/python"), "-u", "-m", "tools.render_sequence_retention_review",
                   "--execute", *forwarded]
        return launch_and_follow(command, a.output.parent / (a.output.name + ".log"))
    if a.status or a.watch:
        while a.parent_pid is None or os.getppid() == a.parent_pid:
            now = time.time()
            lines, done = snapshot(a.output, len(a.gpus), now)
            print(f"{datetime.fromtimestamp(now, JST):%m/%d %H:%M JST} " + "\n".join(lines), flush=True)
            if done or not a.watch:
                return 0
            time.sleep(a.interval)
        return 0
    if not (a.execute or a.preflight):
        selection = read(a.selection)
        print("Read-only plan; no training or inference launched.")
        for condition in CONDITIONS:
            print(condition + " " + label(condition) + " | z / h保持 / 開始時1回reset")
        for row in selection["sequences"]:
            if row["dataset"] == "m3ed":
                clip = row["clip"]
                print(f"{row['sequence']} | 自然低活動{(clip['q1_source_end_us']-clip['q1_source_start_us'])/1e6:.2f}秒"
                      "＋前後5秒。状態は系列先頭から更新。")
        print(f"Output: {a.output / 'index.html'}")
        return 0
    if not (ROOT / "env/bin/python").is_file():
        raise FileNotFoundError("Use sig-gpu5's env/bin/python; inference is not run on the local Mac")
    print("Validating the completed Semantic study and archived low-activity episodes; no training.", flush=True)
    for condition in CONDITIONS:
        print(condition + " " + label(condition), flush=True)
    plan = build_plan(a)
    from event_state.evaluation.comparison_timing import ffmpeg_executable
    from tools.render_activity_comparison import cjk_font
    ffmpeg_executable()
    cjk_font(a.font)
    if a.preflight:
        print("Read-only preflight verified source heads, native activity timelines and both episodes.")
        return 0
    _run([sys.executable, "-m", "pytest", "-q", "tests/test_sequence_retention_backend_server.py",
          "tests/test_sequence_retention_render_server.py", "tests/test_sequence_retention_roi_server.py"],
         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    execute(a, plan)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
