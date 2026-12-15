#!/usr/bin/env python3
"""Compare E0/E1/M1/M2 Stage 1 features, without training or Semantic heads."""
from __future__ import annotations

import argparse
from contextlib import closing
import csv
import fcntl
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.activity_quantiles import ActivityIndex, canonical_sha256
from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_timing import ffmpeg_executable, verify_video_timestamps
from event_state.evaluation.placement_feature_panels import select_panel_font
from event_state.evaluation.selective_memory_backend import CONDITIONS, MemoryBackend
from event_state.evaluation.selective_memory_review import landmarks, render
from event_state.evaluation.sequence_memory_teacher import TEACHER_SOURCES
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.eval_sequence_activity_gate import UCITY, source_plan
from tools.placement_gpu import idle_placement_gpus
from tools.render_full_evaluation import publish, review_page
from tools.render_sequence_retention_episode import read, save
from tools.run_memory_ablation import _run
from tools.run_selective_memory_stage1 import LABELS, verify_training_budget
from tools.run_temporal_downstream import idle_gpus

NAMES = {key: f"{key} {LABELS[key]}" for key in CONDITIONS}
TITLE = "M3ED ｜ Stage 1 の特徴と記憶"
NOTE = ("各系列でRGB教師のPCA色軸を固定。下2段の右端は、Memoryで教師とのcosが上がると赤、"
        "下がると青。黄枠はUCityの固定領域。色やcosは物体クラスを表しません。")
TESTS = ("tests/test_selective_memory_backend_server.py", "tests/test_selective_memory_features_server.py",
         "tests/test_selective_memory_panels_server.py", "tests/test_selective_memory_review_stdlib.py")
RECORDS = ROOT / "docs/evaluation_records"
SUMMARY = ROOT / "outputs/stage1_selective_memory_20261214/full/summary.json"
SOURCE_PLAN = ROOT / "outputs/sequence_retention_review_20261209/plan.json"


def checkpoints(summary, *, check_files):
    rows = read(summary)
    if set(rows) != {f"m3ed_{key}_w1" for key in CONDITIONS}:
        raise ValueError("Expected the four matched M3ED training results")
    if check_files and not (summary.parent / "_SUCCESS").is_file():
        raise ValueError("Stage 1 full run is incomplete")
    entries = {}
    for key in CONDITIONS:
        name = f"m3ed_{key}_w1"
        row = rows[name]
        path = Path(row["checkpoint"])
        if (row["condition"] != key or row["label"] != LABELS[key] or not path.is_absolute()
                or path.parts[-3:] != (name, "checkpoints", "step_00099999.pt")):
            raise ValueError(f"Unexpected Stage 1 condition or checkpoint: {name}")
        verify_training_budget(dict(steps=99999, planned_frames=99999 * 64), row["training_summary"])
        if check_files and (path.parent.parent.parent != summary.parent or
                            sha256_file(path) != row["checkpoint_sha256"]):
            raise ValueError(f"Checkpoint is outside this run or changed: {path}")
        entries[key] = row
    if len({row["checkpoint_sha256"] for row in entries.values()}) != len(entries):
        raise ValueError("Duplicated student weights across conditions")
    return entries


def resolve_plan(a, *, preview):
    summary, archive = a.summary, a.source_plan
    if preview and summary == SUMMARY and not summary.is_file():
        summary = RECORDS / "20261215_stage1_selective_memory_full_summary_received.json"
    if preview and archive == SOURCE_PLAN and not archive.is_file():
        archive = RECORDS / "20261209_sequence_retention_plan_received.json"
    entries = checkpoints(summary, check_files=not preview)
    source = source_plan(archive)
    # Use the previous review only for the timestamp selection. There is no
    # onset reset, backbone reuse or Semantic head in this feature comparison.
    scenes = []
    for scene in source["scenes"]:
        scene = dict(scene, id=scene["sequence"], kind="archived Q1 and context",
                     intervention="none", metric_scope="projected Stage 1 features")
        if (scene["activity_manifest_sha256"] != source["activity_manifest_sha256"]
                or len(scene["window_start_us"]) != scene["frames"]
                or scene["window_start_us"][1:] != scene["timestamps_us"][:-1]):
            raise ValueError("Archived source or display timestamps differ")
        scenes.append(scene)
    font = None if preview else select_panel_font(a.font)
    return dict(version=1, summary=str(summary), summary_sha256=sha256_file(summary),
                source_plan=str(archive), source_plan_sha256=sha256_file(archive), entries=entries,
                activity_manifest=source["activity_manifest"],
                activity_manifest_sha256=source["activity_manifest_sha256"], scenes=scenes,
                options=dict(rgb_order=a.rgb_order, teacher_source=a.teacher_source,
                             font=str(font) if font else None))


def activity_index(plan):
    activity = ActivityIndex.load(plan["activity_manifest"])
    if activity.identity["manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("Different activity quantiles from the original review")
    for scene in plan["scenes"]:
        first = scene["warmup_frames_before_start"]
        stamps = activity.timestamps(scene["sequence"])
        if tuple(scene["timestamps_us"]) != stamps[first:first + scene["frames"]]:
            raise ValueError("Display window differs from complete native timeline")
    return activity


def artifacts(scene):
    return ["comparison.mp4", "projection.json", "frames.csv", "metrics.json",
            *(mark["filename"] for mark in landmarks(scene).values())]


def worker(a):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned GPU unavailable: {gpu}")
    plan = read(a.output / "plan.json")
    if canonical_sha256(plan) != a.plan_digest:
        raise ValueError("Worker plan changed")
    scene = next(s for s in plan["scenes"] if s["sequence"] == a.worker)
    activity = activity_index(plan)
    run = a.output / a.worker / ("render-" + uuid4().hex)
    run.mkdir(parents=True)
    print(f"{a.worker} | 4条件の重みを照合・読込中 | {run}", flush=True)
    with closing(MemoryBackend(plan["entries"], ROOT, device="cuda")) as backend:
        metrics = render(scene, run, backend, activity, plan["options"], a.worker_status)
    save(run / "metrics.json", metrics)
    save(run / "manifest.json", dict(plan_sha256=a.plan_digest,
         files={key: sha256_file(run / key) for key in artifacts(scene)}))
    publish(run / "_SUCCESS", "Feature replay complete.\n")
    save(a.worker_result, dict(run=str(run)))


def video_entry(root, run, scene, digest):
    manifest = read(run / "manifest.json")
    if (not (run / "_SUCCESS").is_file() or manifest["plan_sha256"] != digest
            or manifest["files"] != {k: sha256_file(run / k) for k in artifacts(scene)}):
        raise ValueError(f"Unverified feature replay: {run}")
    with (run / "frames.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    stamps = scene["timestamps_us"]
    if [int(r["source_timestamp_us"]) for r in rows] != stamps:
        raise ValueError("Missing or reordered frame statistics")
    verify_video_timestamps(run / "comparison.mp4", stamps, scene["end_us"])
    prefix = run.relative_to(root).as_posix()
    marks = [dict(m, src=f"{prefix}/{m['filename']}") for m in landmarks(scene).values()]
    fields = [f"{k}_cos" for k in CONDITIONS] + ["M1_delta", "M2_delta", "M1_past", "M2_past"]
    if scene["sequence"] == UCITY:
        fields += ["roi_" + k for k in fields]
    return dict(dataset="m3ed", task="Stage 1", sequence=scene["sequence"],
                src=f"{prefix}/comparison.mp4", frames_csv=f"{prefix}/frames.csv",
                duration_seconds=scene["duration_us"] / 1e6, timestamps_us=stamps,
                event_counts=[int(r["event_count"]) for r in rows],
                window_us=[int(r["window_us"]) for r in rows],
                rates_hz=[float(r["event_rate_hz"]) for r in rows],
                memory={key: [round(float(r[key]), 6) for r in rows] for key in fields},
                snapshots=marks, q1_start_us=scene["q1_start_us"], q1_end_us=scene["q1_end_us"])


def execute(a, plan, lock):
    out = a.output
    path = out / "plan.json"
    if path.exists():
        if read(path) != plan:
            raise ValueError("Source or settings changed. Choose a new --output")
    elif any(p.name != ".lock" for p in out.iterdir()):
        raise FileExistsError(out)
    else:
        save(path, plan)
    # Re-verify all previously published artifacts before certifying this run again.
    (out / "_SUCCESS").unlink(missing_ok=True)
    digest = canonical_sha256(plan)
    scenes = {s["sequence"]: s for s in plan["scenes"]}
    template = (ROOT / "tools/templates/full_sequence_review.html").read_text(encoding="utf-8")
    if template.count("__REVIEW_DATA__") != 1 or 'id="snapshots"' not in template:
        raise ValueError("Expected the matching feature review HTML template")
    videos, reports, pending = {}, {}, []

    def include(seq, run):
        videos[seq] = video_entry(out, run, scenes[seq], digest)
        reports[seq] = dict(directory=run.relative_to(out).as_posix(), **read(run / "metrics.json"))
        note = NOTE + (" 参照画像はR/B交換表示。" if a.rgb_order == "swap-rb" else " 参照画像は保存色順。")
        review_page(out, template, [videos[k] for k in scenes if k in videos], NAMES, title=TITLE, note=note)
        print(f"[{len(videos)}/{len(scenes)}] {seq} | {out / 'index.html'}", flush=True)

    for seq in scenes:
        completed = list((out / seq).glob("render-*/_SUCCESS"))
        if completed:
            include(seq, completed[0].parent)
        else:
            pending.append(dict(name=seq, kind="video", remaining_cache_bytes=0, label=" / ".join(NAMES.values())))

    def command(job, status, result):
        return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job["name"],
                "--output", str(out), "--worker-status", str(status), "--worker-result", str(result),
                "--plan-digest", digest]

    if pending:
        run_parallel(pending, a.gpus, scratch=out, state_dir=out / "logs" / uuid4().hex,
                     worker_command=command, lock_fd=lock.fileno(), idle_devices=idle_placement_gpus,
                     on_complete=lambda seq, result: include(seq, Path(result["run"])))
    if set(videos) != set(scenes) or resolve_plan(a, preview=False) != plan:
        raise ValueError("Incomplete results or changed comparison inputs")
    save(out / "summary.json", dict(plan_sha256=digest, conditions=NAMES, episodes=reports))
    publish(out / "_SUCCESS", "Both feature comparisons verified.\n")
    print(f"Completed | {out / 'index.html'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for flag in ("plan", "preflight", "execute", "follow"):
        mode.add_argument("--" + flag, action="store_true")
    p.add_argument("--summary", type=Path, default=SUMMARY)
    p.add_argument("--source-plan", type=Path, default=SOURCE_PLAN)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/selective_memory_review_20261215")
    p.add_argument("--gpus", type=parse_gpus, default="0,1,2")
    p.add_argument("--teacher-source", choices=TEACHER_SOURCES, default="auto")
    p.add_argument("--rgb-order", choices=("stored", "swap-rb"), default="swap-rb")
    p.add_argument("--font", type=Path)
    for key, kind in (("worker", str), ("worker-status", Path), ("worker-result", Path), ("plan-digest", str)):
        p.add_argument("--" + key, type=kind, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    for key in ("output", "summary", "source_plan", "font"):
        if getattr(a, key):
            setattr(a, key, getattr(a, key).expanduser().resolve())
    if a.worker:
        return worker(a)
    if a.follow:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute", "--output", str(a.output),
                   "--summary", str(a.summary), "--source-plan", str(a.source_plan), "--gpus", ",".join(a.gpus),
                   "--teacher-source", a.teacher_source, "--rgb-order", a.rgb_order]
        if a.font:
            command += ["--font", str(a.font)]
        return launch_and_follow(command, Path(str(a.output) + ".log"))
    preview = not (a.execute or a.preflight)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    plan = resolve_plan(a, preview=preview)
    print(" / ".join(NAMES.values()))
    for s in plan["scenes"]:
        print(f"{s['sequence']} | 先行再生 {s['warmup_frames_before_start']:,}窓 | 表示 {s['frames']:,}窓")
    print(f"追加学習なし | 最大{min(len(a.gpus), 2)} GPU並列 | {a.output / 'index.html'}", flush=True)
    if preview:
        print(f"計画のみ・実データ未検証 | {plan['summary']} | {plan['source_plan']}")
        return
    activity_index(plan)
    print(f"CPU事前検査 | {ffmpeg_executable()}", flush=True)
    _run([sys.executable, "-m", "pytest", "-q", *TESTS], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    if a.execute:
        a.output.mkdir(parents=True, exist_ok=True)
        with (a.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(a, plan, lock)


if __name__ == "__main__":
    raise SystemExit(main())
