"""Stream the scored D5 predictions and gates directly into the M3ED review."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_timing import ffmpeg_executable, verify_video_timestamps
from event_state.evaluation.full_video import encode_native_video
from event_state.evaluation.selective_memory_review import landmarks
from event_state.evaluation.sequence_memory import policies
from event_state.evaluation.sequence_memory_metrics import evaluate
from tools.eval_sequence_activity_gate import UCITY, UCITY_ROI
from tools.render_activity_comparison import event_frame, rgb_frame
from tools.render_sequence_retention_episode import InputProgress, read


SHOWN = ("D1", "D2", "D5")
METRICS = ("car_IoU", "car_recall", "car_false_positive_rate")
GATES = ("past_weight", "write", "age_s")


def video_files(scene):
    return ["comparison.mp4", *(m["filename"] for m in landmarks(scene).values())]


def _series(rows, column, field):
    output = []
    for row in rows:
        if row[column] == "" and field in METRICS:
            output.append(None)  # No labeled pixels or zero denominator at this timestamp.
            continue
        value = float(row[column])
        if not math.isfinite(value) or value < 0 or (field != "age_s" and value > 1):
            raise ValueError(f"Invalid D5 video metric: {column}")
        output.append(round(value, 6))
    return output


def video_entry(root, scene):
    """Attach chart values only to the matching native video frames."""
    name = scene["id"]
    folder = root / name
    with (folder / "frames.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    stamps = scene["timestamps_us"]
    starts = scene["window_start_us"]
    if ([int(r["source_timestamp_us"]) for r in rows] != stamps
            or [int(r["window_start_us"]) for r in rows] != starts or len(rows) != scene["frames"]):
        raise ValueError(f"D5 timestamps differ from the archived episode: {name}")
    verify_video_timestamps(folder / "comparison.mp4", stamps, scene["end_us"])
    counts = [int(r["event_count"]) for r in rows]
    widths = [t - s for t, s in zip(stamps, starts, strict=True)]
    if min(widths) <= 0 or min(counts) < 0:
        raise ValueError("Invalid native event windows")
    scopes = {"image": ""}
    if scene["sequence"] == UCITY:
        scopes["fixed_car_roi"] = "roi_"
    series = {}
    for scope, prefix in scopes.items():
        for policy in SHOWN:
            fields = METRICS if policy == "D1" else METRICS + GATES
            for field in fields:
                key = f"{policy}_{field}"
                series[prefix + key] = _series(rows, f"{scope}_{key}", field)
    return dict(dataset="m3ed", task="semantic", sequence=scene["sequence"], d5=True,
                src=f"{name}/comparison.mp4", frames_csv=f"{name}/frames.csv",
                duration_seconds=scene["duration_us"] / 1e6, timestamps_us=stamps,
                q1_start_us=scene["q1_start_us"], q1_end_us=scene["q1_end_us"],
                event_counts=counts, window_us=widths,
                rates_hz=[n * 1e6 / w for n, w in zip(counts, widths, strict=True)],
                memory=series, snapshots=[dict(m, src=f"{name}/{m['filename']}")
                                          for m in landmarks(scene).values()])


def publish_review(root, scenes, identity, prior, text):
    """Compare with the previous event-only run without modifying its reports."""
    from tools.render_full_evaluation import review_page

    template = (Path(__file__).resolve().parents[2] / "tools/templates/full_sequence_review.html").read_text(
        encoding="utf-8")
    if template.count("__REVIEW_DATA__") != 1 or "current.d5" not in template:
        raise ValueError("D5 review template missing")
    videos = [video_entry(root, scene) for scene in scenes]
    labels = {key: f"{key} {identity['labels'][key]}" for key in SHOWN}
    order = "R/B交換" if identity["video"]["rgb_order"] == "swap-rb" else "保存色順"
    note = (f"RGBは参照表示のみ（{order}）。D5はイベントのみで推論。"
            "車の判定はInternImageの疑似ラベルに基づきます。黄枠はUCityの固定領域です。"
            "動画内の車IoUは全画面の値です。")
    check = dict(reference=str(prior), same_inputs=None, same_displayed_metrics=None)
    if (prior / "_SUCCESS").is_file() and (prior / "summary.json").is_file() and (prior / "comparison.txt").is_file():
        old = read(prior / "summary.json")
        check.update(same_inputs=all(old.get(k) == v for k, v in identity.items() if k != "video"),
                     same_displayed_metrics=(prior / "comparison.txt").read_text(encoding="utf-8").strip() == text.strip(),
                     same_frame_tables={s["id"]: sha256_file(root / s["id"] / "frames.csv") ==
                                        old["episodes"][s["id"]]["files"]["frames.csv"] for s in scenes})
        if check["same_inputs"] and check["same_displayed_metrics"]:
            note += " 既存評価と設定・比較表の表示値が一致しました。"
        else:
            note += " 注意　既存評価と設定または表示値が異なります。今回は再推論時の値を表示しています。"
    else:
        note += " 既存評価との照合は未実施です。"
    print(note, flush=True)
    review_page(root, template, videos, labels, title="M3ED ｜ 前方車の認識とD5の記憶", note=note)
    return check


def render(scene, folder, backend, activity, options, status):
    """Render one event-only replay and return the usual full-image/ROI metrics."""
    from event_state.evaluation.d5_video_panels import D5Panels

    sequence = scene["sequence"]
    roi = UCITY_ROI if sequence == UCITY else None
    if (tuple(backend.policies) != policies(event_only=True, learned=True)
            or backend.teacher is not None or backend.roi != roi):
        raise ValueError("Expected the event-only D5 replay and matched diagnostic region")
    if options["rgb_order"] not in ("stored", "swap-rb"):
        raise ValueError("Unknown display order for the RGB reference")
    panels = D5Panels(sequence, options["font"])
    progress = InputProgress(scene, status, warmup_phase="系列先頭から履歴を再生",
                             episode_phase="Semantic評価・D5描画・動画圧縮")
    progress.report(progress.warmup_phase, force=True)
    marks = landmarks(scene)

    def pictures(frames):
        for index, (frame, target, predictions, maps) in enumerate(frames):
            stamp = frame["timestamp"]
            # Read the reference only after the event-only predictions were scored.
            rgb = rgb_frame("m3ed", "semantic", backend.cfg, backend.prepared_root, sequence, stamp,
                            missing_ok=True)
            if rgb is not None and options["rgb_order"] == "swap-rb":
                rgb = rgb[..., ::-1].copy()
            image = panels.draw(rgb=rgb, events=event_frame(frame["events"], "m3ed", "semantic"),
                                target=target, predictions=predictions, roi=roi,
                                relative_s=(stamp - scene["q1_start_us"]) / 1e6, **maps)
            if index in marks:
                image.save(folder / marks[index]["filename"])
            yield image.tobytes()

    def encode(frames):
        encode_native_video(ffmpeg_executable(), folder / "comparison.mp4", scene["timestamps_us"],
                            scene["end_us"], panels.size, pictures(frames))

    with (folder / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
        return evaluate(scene, backend, activity, progress, csv.writer(stream), render_d5=encode)
