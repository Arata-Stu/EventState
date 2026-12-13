#!/usr/bin/env python3
"""Review M3ED E0/z, E1/z and E1/h with a same-head history control."""
import argparse
from contextlib import closing
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.activity_quantiles import canonical_sha256
from event_state.activity_reporting import validate_activity_source
from event_state.dense.protocol import sha256_file
from event_state.evaluation.activity_scenes import eligible_sequences, select_full_sequences
from event_state.evaluation.comparison_timing import ffmpeg_executable, verify_video_timestamps
from event_state.evaluation.full_video import encode_native_video
from event_state.evaluation.m3ed_readout_features import CONDITIONS, ReadoutProjection, calibrate
from event_state.evaluation.m3ed_readout_panels import HEAT_LIMIT, ReadoutPanels
from event_state.evaluation.placement_feature_panels import select_panel_font
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.render_activity_comparison import event_frame, rgb_frame
from tools.render_full_evaluation import publish, review_page, review_video
from tools.render_placement_feature_sequence import aligned_frames, select_recording
from tools.render_sequence_retention_episode import InputProgress, read, save

TITLE = "M3ED ｜ LSTMの学習時と推論時の効果"
NOTE = ("上段は参照RGB・イベント・疑似ラベル・履歴によるhの変化。中段はSemantic予測、下段はその入力特徴です。"
        "右2列は同じE1・同じhヘッドで、履歴だけを変えています。右上は1−cos(h保持, hリセット)で、明るさは変化量です。"
        "PCAの色は系列内で固定し、右2列でだけ共通です。")
GROUPS = {name: f"Q{i}" for i, name in enumerate(("p00_20", "p20_40", "p40_60", "p60_80", "p80_100"), 1)}
COLUMNS = ("source_timestamp_us", "video_time_s", "event_count", "window_us", "event_rate_hz",
           "activity_group", "rgb_available", "pseudo_label_available", "mean_h_cosine_distance",
           "E0_z_vs_E1_z_changed_fraction", "E1_z_vs_E1_h_changed_fraction", "h_vs_reset_changed_fraction",
           "valid_pseudo_pixels", "only_keep_correct_pixels", "only_reset_correct_pixels")
ARTIFACTS = ("projection.json", "frames.csv", "comparison.mp4")


def input_identity(plan, sources, rgb_order, font):
    if (plan["dataset"], plan["task"]) != ("m3ed", "semantic"):
        raise ValueError("Expected M3ED Semantic")
    if sources["activity_manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("The activity manifest differs from the evaluated M3ED inputs")
    return dict(version=1, selection_sha256=canonical_sha256(plan), sources=sources, rgb_order=rgb_order,
                font=str(font) if font else None, heat_limit=HEAT_LIMIT, conditions=list(CONDITIONS))


def frame_stats(pred, target):
    keep, reset = pred["E1_h"], pred["E1_reset"]
    changes = [float((a != b).mean()) for a, b in
               ((pred["E0_z"], pred["E1_z"]), (pred["E1_z"], keep), (keep, reset))]
    if target is None:
        return changes + [0, None, None]
    valid = (target >= 0) & (target < 11)
    return changes + [int(valid.sum()), int((valid & (keep == target) & (reset != target)).sum()),
                      int((valid & (reset == target) & (keep != target)).sum())]


def render(backend, scene, records, folder, identity, status_path):
    """The PCA pass and the movie pass each start with empty recurrent state."""
    import torch

    seq, total = scene["sequence"], len(records)
    ffmpeg = ffmpeg_executable()
    panels = ReadoutPanels(seq, identity["font"])

    def replay(phase):
        progress = InputProgress(scene, status_path, episode_phase=phase)
        for item in progress.inputs(aligned_frames(backend, seq, records)):
            i, _, maps, _ = item
            if i == 0 and not torch.allclose(maps["E1_h"], maps["E1_reset"], atol=1e-5, rtol=1e-5):
                raise ValueError("First h differs from its empty-state control")
            yield item

    with torch.inference_mode():
        fit = calibrate(replay("1/2 PCA・全系列の特徴抽出"), total)
        save(folder / "projection.json", fit)
        projector = ReadoutProjection(fit, backend.device)
        coverage = dict(original_frames=total, prediction_frames=0, rgb_frames=0, target_frames=0)

        def frames(table):
            for _, frame, maps, row in replay("2/2 Semantic・特徴描画・動画圧縮"):
                stamp = row["timestamp"]
                elapsed = (stamp - scene["start_us"]) / 1e6
                rgb = rgb_frame("m3ed", "semantic", backend.cfg, backend.prepared_root, seq, stamp, missing_ok=True)
                if rgb is not None and identity["rgb_order"] == "swap-rb":
                    rgb = rgb[..., ::-1].copy()
                features, distance = projector.render(maps)
                pred = backend.predict(maps)
                target = backend.target(seq, stamp)
                canvas = panels.draw(rgb=rgb, events=event_frame(frame["events"], "m3ed", "semantic"),
                                     target=target, predictions=pred, features=features, history_distance=distance,
                                     timestamp_us=stamp, elapsed_s=elapsed, event_rate_hz=row["event_rate_hz"],
                                     activity_group=GROUPS[row["group"]])
                table.writerow([stamp, elapsed, row["event_count"], row["window_us"], row["event_rate_hz"],
                                row["group"], rgb is not None, target is not None, float(distance.mean()),
                                *frame_stats(pred, target)])
                coverage["prediction_frames"] += 1
                coverage["rgb_frames"] += int(rgb is not None)
                coverage["target_frames"] += int(target is not None)
                yield canvas.tobytes()

        video = folder / "comparison.mp4"
        with (folder / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
            table = csv.writer(stream)
            table.writerow(COLUMNS)
            encode_native_video(ffmpeg, video, scene["timestamps_us"], scene["end_us"], panels.size, frames(table))
    if (coverage["prediction_frames"] != total or not coverage["rgb_frames"] or not coverage["target_frames"]
            or coverage["target_frames"] != backend.expected_gt_frames(seq)):
        raise ValueError(f"Incomplete M3ED stream for {seq}: {coverage}")
    coverage["timing"] = verify_video_timestamps(video, scene["timestamps_us"], scene["end_us"])
    return coverage


def worker(a):
    from event_state.evaluation.m3ed_readouts import ReadoutBackend

    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal():
        raise ValueError("Expected one physical GPU assigned by the launcher")
    identity = read(a.output / "inputs.json")
    plan = read(a.output / "plan.json")
    if input_identity(plan, identity["sources"], a.rgb_order, identity["font"]) != identity:
        raise ValueError("Review plan changed during dispatch")
    scene, activity, records = select_recording(plan, a.worker)
    run = a.output / a.worker / ("render-" + uuid4().hex)
    folder = run / scene["id"]
    folder.mkdir(parents=True, exist_ok=False)
    with closing(ReadoutBackend(ROOT, identity["sources"])) as backend:
        validate_activity_source(activity, a.worker, read(backend.prepared_root / a.worker / "metadata.json"))
        del activity
        images = backend.prepared_root / a.worker / "aligned_rgb"
        if not any((images / f"{row['timestamp']}.png").is_file() for row in records):
            raise FileNotFoundError(f"No timestamp-matched M3ED reference images in {images}")
        coverage = render(backend, scene, records, folder, identity, a.worker_status)
    save(run / "manifest.json", dict(**identity, status="complete", dataset="m3ed", task="semantic",
                                    hashes={name: sha256_file(folder / name) for name in ARTIFACTS},
                                    videos={scene["id"]: coverage}))
    (run / "_SUCCESS").touch(exist_ok=False)
    save(a.worker_result, {"run": str(run)})
    print(f"Verified {len(records):,} frames | {folder / 'comparison.mp4'}", flush=True)


def checked_entry(output, run, plan, scene, identity):
    manifest = read(run / "manifest.json")
    if any(manifest[key] != value for key, value in identity.items()):
        raise ValueError(f"Different inputs or configuration: {run}")
    video = manifest["videos"][scene["id"]]
    if (video["prediction_frames"] != scene["frames"] or not 0 < video["target_frames"] <= scene["frames"]
            or not 0 < video["rgb_frames"] <= scene["frames"]):
        raise ValueError(f"Incomplete prediction or reference coverage: {run}")
    for name in ARTIFACTS:
        if sha256_file(run / scene["id"] / name) != manifest["hashes"][name]:
            raise ValueError(f"Artifact changed: {run}/{name}")
    return review_video(output, run, plan, scene, CONDITIONS)


def execute(a, plan, identity, lock):
    out = a.output
    inputs = out / "inputs.json"
    if inputs.exists():
        if read(inputs) != identity or read(out / "plan.json") != plan:
            raise ValueError("Inputs or display options changed. Use a fresh --output directory.")
    else:
        if any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError(f"Preserving unrelated output: {out}")
        save(out / "plan.json", plan)
        save(inputs, identity)
    (out / "_SUCCESS").unlink(missing_ok=True)
    template = (ROOT / "tools/templates/full_sequence_review.html").read_text(encoding="utf-8")
    scenes = {s["sequence"]: s for s in plan["scenes"]}
    entries, jobs = {}, []

    def update_page():
        note = NOTE + (" 参照RGBのみR/B交換。" if a.rgb_order == "swap-rb" else " 参照RGBは保存時の色順。")
        review_page(out, template, [entries[s] for s in scenes if s in entries], CONDITIONS, title=TITLE, note=note)

    for seq, scene in scenes.items():
        for marker in sorted((out / seq).glob("render-*/_SUCCESS"), reverse=True):
            try:
                entries[seq] = checked_entry(out, marker.parent, plan, scene, identity)
                print(f"Reusing verified video: {seq}", flush=True)
                break
            except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
                print(f"Preserving an unusable attempt: {error}", flush=True)
        if seq not in entries:
            jobs.append(dict(name=seq, label=" / ".join(CONDITIONS.values()), kind="video", remaining_cache_bytes=0))
    update_page()

    def command(job, status, result):
        return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job["name"],
                "--output", str(out), "--rgb-order", a.rgb_order, "--worker-status", str(status),
                "--worker-result", str(result)]

    def completed(seq, result):
        entries[seq] = checked_entry(out, Path(result["run"]), plan, scenes[seq], identity)
        update_page()
        print(f"[{len(entries)}/{len(scenes)}] {seq} | {out / 'index.html'}", flush=True)

    if jobs:
        run_parallel(jobs, a.gpus, scratch=out, state_dir=out / "logs" / uuid4().hex,
                     idle_devices=idle_placement_gpus, worker_command=command, on_complete=completed,
                     lock_fd=lock.fileno(), poll_interval=5)
    if set(entries) != set(scenes):
        raise ValueError("Missing M3ED videos")
    publish(out / "_SUCCESS", f"{len(entries)} verified videos\n")
    print(f"Completed M3ED readout review: {out / 'index.html'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("preflight", "execute", "follow"):
        mode.add_argument("--" + name, action="store_true")
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--gpus", type=parse_gpus, default="0,1,2")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/m3ed_readout_review_20261214")
    p.add_argument("--rgb-order", choices=("stored", "swap-rb"), default="swap-rb",
                   help="Affects only the reference RGB panel")
    p.add_argument("--font", type=Path)
    a = p.parse_args(argv)
    a.output = a.output.expanduser().resolve()
    if a.worker:
        if not (a.worker_result and a.worker_status):
            p.error("Missing launcher arguments")
        return worker(a)
    if a.follow:
        args = ["--execute", "--output", str(a.output),
                "--gpus", ",".join(a.gpus), "--rgb-order", a.rgb_order]
        if a.font:
            args.extend(["--font", str(a.font.expanduser().resolve())])
        return launch_and_follow([sys.executable, "-u", str(Path(__file__).resolve()), *args],
                                 Path(str(a.output) + ".log"))
    sequences, _ = eligible_sequences("m3ed", "semantic")
    print(" / ".join(CONDITIONS.values()))
    print(f"M3ED公開val 全区間 | {', '.join(sequences)} | 最大{min(len(sequences), len(a.gpus))} GPU並列")
    print(f"追加学習なし。PCAと動画の各工程で実測から残り時間を表示。出力 {a.output}")
    if not (a.preflight or a.execute):
        print("Use --preflight to check inputs or --follow to render.")
        return
    from event_state.evaluation.m3ed_readouts import resolve_sources

    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    plan = select_full_sequences(ROOT / "outputs/semantic_depth_activity_20261110/manifests/m3ed.json",
                                 dataset="m3ed", task="semantic")
    sources = resolve_sources(ROOT)
    if sources["backbones"]["E0"]["backbone_evidence"] == "recipe_and_path_only":
        print("E0の過去の重みハッシュが残っていません。条件・保存先と既存のヘッドを照合します。")
    identity = input_identity(plan, sources, a.rgb_order, select_panel_font(a.font))
    print(f"Verified sources | {sum(s['frames'] for s in plan['scenes']):,} windows | {ffmpeg_executable()}")
    if a.execute:
        a.output.mkdir(parents=True, exist_ok=True)
        with (a.output / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                p.error(f"Review is running: {a.output}")
            execute(a, plan, identity, lock)


if __name__ == "__main__":
    raise SystemExit(main())
