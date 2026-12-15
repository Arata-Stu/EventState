"""Align the frozen students, RGB teacher and the archived M3ED event clock."""
from __future__ import annotations

import csv
from itertools import islice
import math
from statistics import fmean

from event_state.activity_reporting import validate_activity_source
from event_state.evaluation.comparison_timing import ffmpeg_executable, verify_video_timestamps
from event_state.evaluation.full_video import encode_native_video
from event_state.evaluation.placement_feature_panels import calibration_indices
from event_state.evaluation.selective_memory_features import FeatureProjection, fit_teacher, stats_keys
from event_state.evaluation.sequence_memory_teacher import MemoryTeacher
from tools.eval_sequence_activity_gate import UCITY, UCITY_ROI
from tools.render_activity_comparison import event_frame, rgb_frame
from tools.render_sequence_retention_episode import InputProgress, read, save


GROUPS = {f"p{n:02d}_{n+20}": f"Q{i}" for i, n in enumerate(range(0, 100, 20), 1)}
CLOCK = ("source_timestamp_us", "video_time_s", "window_us", "event_count", "event_rate_hz",
         "activity_group", "relative_s", "phase", "reference_rgb_available")


def landmarks(scene):
    """Pick actual frame endpoints for inspection, including a post-Q1 reference."""
    onset = scene["q1_start_us"]
    end = scene["q1_end_us"]
    targets = [("before", onset - 2_000_000), ("onset", scene["reset_input_us"])]
    targets.extend((f"hold_{t}s", onset + t * 1_000_000) for t in (5, 15, 20, 40, 45)
                   if onset + t * 1_000_000 <= end)
    targets.append(("recovery", end + 2_000_000))
    stamps = scene["timestamps_us"]
    result = {}
    for name, target in targets:
        index = min(range(len(stamps)), key=lambda i: abs(stamps[i] - target))
        result[index] = dict(index=index, filename=name + ".png",
                             relative_s=(stamps[index] - onset) / 1e6)
    return result


def phase(scene, stamp):
    # Frame t covers (previous_timestamp, t]. The window ending at onset
    # precedes Q1, even though its video timestamp is exactly 0 s relative.
    if stamp <= scene["q1_start_us"]:
        return "before"
    return "low" if stamp <= scene["q1_end_us"] else "recovery"


def summarize(rows, fields):
    """Average original 384D diagnostics over native windows, never over video pixels."""
    groups = {"all": rows}
    for label in ("before", "low", "recovery"):
        groups[label] = [r for r in rows if r["phase"] == label]
    groups["hold_5_20"] = [r for r in groups["low"] if 5 < r["relative_s"] <= 20]
    groups["late_40_end"] = [r for r in groups["low"] if r["relative_s"] > 40]
    for label in GROUPS.values():
        groups[label] = [r for r in rows if r["activity_group"] == label]
    return {
        name: dict(frames=len(selected), mean=(
            {key: fmean(r[key] for r in selected) for key in fields} if selected else None
        )) for name, selected in groups.items()
    }


def aligned_inputs(scene, stream, activity, backend, progress):
    """Advance one state per student from frame 1. Never reset at the Q1 boundary."""
    prefix = scene["warmup_frames_before_start"]
    count = prefix + scene["frames"]
    seq = scene["sequence"]
    seen = 0
    for seen, frame in enumerate(progress.inputs(islice(stream, count)), 1):
        stamp = frame["timestamp"]
        row = activity.lookup(seq, stamp)
        if (frame["sequence_name"] != seq or frame["frame_index"] != seen or
                any(row[k] != frame[k] for k in ("previous_timestamp", "event_count"))):
            raise ValueError(f"Input differs from the activity manifest at {seq}/{stamp}")
        i = seen - prefix - 1
        if i >= 0 and (stamp != scene["timestamps_us"][i] or
                       frame["previous_timestamp"] != scene["window_start_us"][i] or
                       (phase(scene, stamp) == "low" and GROUPS[row["group"]] != "Q1")):
            raise ValueError(f"Archived clip or Q1 assignment changed at {seq}/{stamp}")
        features = backend.step(frame, emit=i >= 0)
        if i >= 0:
            yield i, frame, row, features
    if seen != count:
        raise ValueError(f"Incomplete replay of {seq}: {seen}/{count}")


def teacher_frame(scene, i):
    return dict(sequence_name=scene["sequence"], timestamp=scene["timestamps_us"][i],
                previous_timestamp=scene["window_start_us"][i],
                frame_index=scene["warmup_frames_before_start"] + i + 1)


def render(scene, folder, backend, activity, options, status):
    import torch
    from event_state.dense.source import prepared_frames
    from event_state.evaluation.selective_memory_panels import MemoryPanels

    seq = scene["sequence"]
    validate_activity_source(activity, seq, read(backend.prepared_root / seq / "metadata.json"))
    roi = UCITY_ROI if seq == UCITY else None
    fields = stats_keys(roi)
    panels = MemoryPanels(seq, options["font"])
    teacher = MemoryTeacher(backend, source=options["teacher_source"])
    progress = InputProgress(scene, status, warmup_phase="系列先頭から4条件の状態を再生",
                             episode_phase="特徴抽出・可視化・動画圧縮")
    progress.report("RGB教師の共通PCA基底を計算")
    marks = landmarks(scene)
    rows = []
    with torch.inference_mode():
        # Sample only the teacher to calibrate the display. No future token
        # enters a student, a gate, or the per-frame cosine computation.
        samples = {i: teacher.get(teacher_frame(scene, i)) for i in calibration_indices(scene["frames"])}
        fit = fit_teacher(list(samples.values()))
        fit["sample_indices"] = list(samples)
        fit["timestamps_us"] = [scene["timestamps_us"][i] for i in samples]
        save(folder / "projection.json", fit)
        projection = FeatureProjection(fit, backend.device)
        stream = prepared_frames(backend.prepared_root, seq, backend.cfg, "m3ed")

        def video_frames(writer):
            for i, frame, row, inputs in aligned_inputs(scene, stream, activity, backend, progress):
                stamp = frame["timestamp"]
                target = samples.pop(i) if i in samples else teacher.get(frame)
                display, stats = projection.render(target, *inputs, roi=roi)
                if set(stats) != set(fields) or not all(math.isfinite(x) for x in stats.values()):
                    raise ValueError("Incomplete projected feature diagnostics")
                rgb = rgb_frame("m3ed", "semantic", backend.cfg, backend.prepared_root, seq, stamp,
                                missing_ok=True)
                if rgb is not None and options["rgb_order"] == "swap-rb":
                    rgb = rgb[..., ::-1].copy()
                elapsed = (stamp - scene["start_us"]) / 1e6
                relative = (stamp - scene["q1_start_us"]) / 1e6
                group = GROUPS[row["group"]]
                image = panels.draw(rgb=rgb, events=event_frame(frame["events"], "m3ed", "semantic"),
                                    elapsed_s=elapsed, relative_s=relative, activity_group=group,
                                    roi=roi, **display)
                if i in marks:
                    image.save(folder / marks[i]["filename"])
                items = dict(source_timestamp_us=stamp, video_time_s=elapsed, window_us=row["window_us"],
                             event_count=row["event_count"], event_rate_hz=row["event_rate_hz"],
                             activity_group=group, relative_s=relative, phase=phase(scene, stamp),
                             reference_rgb_available=int(rgb is not None), **stats)
                writer.writerow(items)
                rows.append(items)
                yield image.tobytes()

        video = folder / "comparison.mp4"
        with (folder / "frames.csv").open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=(*CLOCK, *fields))
            writer.writeheader()
            encode_native_video(ffmpeg_executable(), video, scene["timestamps_us"], scene["end_us"],
                                panels.size, video_frames(writer))

    progress.report("動画時刻と教師入力を照合", force=True)
    timing = verify_video_timestamps(video, scene["timestamps_us"], scene["end_us"])
    teacher.verify()
    info = teacher.identity["sequences"][seq]
    groups = summarize(rows, fields)
    if (samples or info["split"] != "val" or info["reads"] != len(rows) or
            len(rows) != scene["frames"] or groups["low"]["frames"] != scene["q1_frames"]):
        raise ValueError("Expected every archived event and teacher timestamp exactly once")
    return dict(sequence=seq, timing=timing, teacher=teacher.identity, roi=roi,
                missing_rgb_frames=sum(1 - row["reference_rgb_available"] for row in rows),
                state="continuous from first input", groups=groups, snapshots=list(marks.values()))
