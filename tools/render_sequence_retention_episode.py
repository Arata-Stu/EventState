#!/usr/bin/env python3
"""Stream one native-clock T16/T32 retention episode to video and lossless masks.

Inference and dependencies are loaded only inside the server renderer. Existing
outputs and failed staging directories are preserved for inspection.
"""
import argparse
from collections import deque
from contextlib import ExitStack, closing
import csv
from datetime import datetime, timedelta, timezone
import fcntl
from itertools import chain
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_timing import ffmpeg_executable, validate_scene, verify_video_timestamps
from event_state.evaluation.full_video import encode_native_video
from event_state.evaluation.sequence_retention_panels import READOUTS, RetentionPanels

STUDY = "sequence_retention_review"
CONDITIONS = ("E1_b12_skip_seq16", "E1_b12_skip_seq32")
METRICS = ("mIoU", "car_IoU", "car_recall", "car_to_road_fraction")
JST = timezone(timedelta(hours=9))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prediction_keys():
    return tuple(f"{condition}_{readout}" for condition in CONDITIONS for readout in READOUTS)


def source_assets(plan, conditions=CONDITIONS):
    """Bind all directly used weights and reports; never change source artifacts."""
    assets = {str(Path(plan["source_summary"]).resolve()): plan["source_summary_sha256"]}
    for condition in conditions:
        for feature in ("h", "z"):
            receipt = plan["models"][condition][feature]
            for field, digest in (("head", "head_sha256"), ("checkpoint", "backbone_sha256"), ("report", "report_sha256")):
                filename = str(Path(receipt[field]).expanduser().resolve())
                expected = receipt[digest]
                if filename in assets and assets[filename] != expected:
                    raise ValueError("Retention plan names contradictory source identities")
                assets[filename] = expected
            for field, digest in (("feature_provenance_path", "feature_provenance_sha256"),
                                  ("history_path", "history_sha256")):
                if field in receipt:
                    assets[str(Path(receipt[field]).expanduser().resolve())] = receipt[digest]
            if "head_config_sha256" in receipt:
                assets[str(Path(receipt["head"]).expanduser().resolve().parent / "config.json")] = receipt["head_config_sha256"]
    for filename, expected in assets.items():
        if sha256_file(filename) != expected:
            raise ValueError(f"Retention source changed: {filename}")
    return assets


class InputProgress:
    def __init__(self, scene, status_path=None, *, episode_phase="rendering native episode",
                 warmup_phase="warmup from sequence start"):
        self.scene, self.path = scene, status_path
        self.started = time.time()
        self.total = scene["warmup_frames_before_start"] + scene["frames"]
        self.completed, self.next_report = 0, 0.
        self.observations = deque(maxlen=8)
        self.phase = None
        self.episode_phase = episode_phase
        self.warmup_phase = warmup_phase

    def report(self, phase, *, force=False, **extra):
        now = time.time()
        if phase != self.phase:
            self.phase = phase
            self.observations.clear()
            self.next_report = 0.
        if not force and now < self.next_report:
            return
        self.next_report = now + 30
        value = dict(started_at=self.started, pid=os.getpid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                     phase=phase, completed_inputs=self.completed, total_inputs=self.total,
                     remaining_cache_bytes=0, **extra)
        if phase == self.warmup_phase:
            phase_completed = min(self.completed, self.scene["warmup_frames_before_start"])
            phase_total = self.scene["warmup_frames_before_start"]
        elif phase == self.episode_phase:
            phase_completed = max(0, self.completed - self.scene["warmup_frames_before_start"])
            phase_total = self.scene["frames"]
        else:
            phase_completed, phase_total = 0, 0
        value.update(phase_completed_inputs=phase_completed, phase_total_inputs=phase_total)
        self.observations.append((now, phase_completed))
        first_time, first_count = self.observations[0]
        if phase_completed > first_count:
            seconds = (phase_total - phase_completed) * (now - first_time) / (phase_completed - first_count)
            value["remaining_seconds"] = max(0., seconds)
        if self.path:
            save(self.path, value)
        suffix = "残り時間を計測中"
        if "remaining_seconds" in value:
            seconds = value["remaining_seconds"]
            finish = datetime.fromtimestamp(now + seconds, JST)
            suffix = f"現在工程の残り約{seconds/3600:.2f}時間、{finish:%m/%d %H:%M} JST目安（同工程の実測、後工程は別）"
        print(f"[{self.scene['id']}] {phase} | 入力 {self.completed:,}/{self.total:,} | {suffix}", flush=True)

    def inputs(self, frames):
        for number, frame in enumerate(frames, start=1):
            if number > self.total:
                raise ValueError("Replay consumed more inputs than the selected prefix and scene")
            yield frame
            self.completed = max(self.completed, number)
            phase = (self.warmup_phase if self.completed <= self.scene["warmup_frames_before_start"]
                     else self.episode_phase)
            self.report(phase)


def checked_mask(mask, shape, *, target=False):
    import numpy as np
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    value = np.asarray(mask)
    if value.shape != tuple(shape) or value.dtype.kind not in "iu":
        raise ValueError("Retention masks require native integer label geometry")
    valid = (value >= 0) & (value < 11)
    if target:
        valid |= value == 255
    if not valid.all():
        raise ValueError("Retention mask contains an invalid semantic label")
    return value.astype(np.uint8, copy=False)


class PredictionArchive:
    """One native frame per row; all masks remain exact uint8 label IDs."""
    def __init__(self, path, scene, shape, *, models):
        import h5py
        import numpy as np
        self.file = h5py.File(path, "x")
        self.scene, self.shape, self.position = scene, tuple(shape), 0
        count = len(scene["timestamps_us"])
        self.file.attrs.update(format_version=1, study=STUDY, complete=False,
            scene_json=json.dumps(scene, ensure_ascii=False, allow_nan=False),
            models_json=json.dumps(models, ensure_ascii=False, allow_nan=False), ignore_index=255,
            label_scope="semantic class pixels; no instance IDs or automatic object tracking")
        for name, dtype in (("timestamps_us", "i8"), ("window_start_us", "i8"), ("event_count", "i8"),
                            ("gt_available", "bool"), ("elapsed_since_onset_s", "f8")):
            self.file.create_dataset(name, (count,), dtype=dtype, compression="gzip", compression_opts=1)
        options = dict(shape=(count, *self.shape), dtype="u1", chunks=(1, *self.shape),
                       compression="gzip", compression_opts=1, shuffle=True)
        self.file.create_dataset("target", fillvalue=np.uint8(255), **options)
        for condition in CONDITIONS:
            for readout in READOUTS:
                self.file.create_dataset(f"predictions/{condition}/{readout}", **options)

    def append(self, timestamp, row, predictions, target):
        import numpy as np
        index = self.position
        if index >= len(self.scene["timestamps_us"]) or timestamp != self.scene["timestamps_us"][index]:
            raise ValueError("Prediction archive requires every native timestamp exactly once")
        if set(predictions) != set(CONDITIONS) or any(set(predictions[c]) != set(READOUTS) for c in CONDITIONS):
            raise ValueError("Prediction archive is missing a compared readout")
        masks = {c: {r: checked_mask(predictions[c][r], self.shape) for r in READOUTS} for c in CONDITIONS}
        target = checked_mask(target, self.shape, target=True) if target is not None else None
        self.file["timestamps_us"][index] = timestamp
        self.file["window_start_us"][index] = int(row["previous_timestamp"])
        self.file["event_count"][index] = int(row["event_count"])
        self.file["gt_available"][index] = target is not None
        self.file["elapsed_since_onset_s"][index] = (timestamp - self.scene["q1_start_us"]) / 1e6
        self.file["target"][index] = np.full(self.shape, 255, dtype=np.uint8) if target is None else target
        for condition in CONDITIONS:
            for readout in READOUTS:
                self.file[f"predictions/{condition}/{readout}"][index] = masks[condition][readout]
        self.position += 1
        return masks, target

    def finish(self):
        if self.position != len(self.scene["timestamps_us"]):
            raise ValueError("Prediction archive ended before all native frames were saved")
        self.file.attrs["complete"] = True
        self.file.flush()

    def close(self):
        self.file.close()


def confusion_masks(predictions, target):
    import numpy as np
    from event_state.evaluation.sequence_retention_metrics import metrics_from_confusion
    shape = next(iter(predictions[CONDITIONS[0]].values())).shape
    valid = target != 255 if target is not None else np.zeros(shape, dtype=bool)
    count = int(valid.sum())
    matrices, metrics = {}, {}
    for condition in CONDITIONS:
        for readout in READOUTS:
            key = f"{condition}_{readout}"
            matrix = np.bincount((target[valid].astype(np.int64) * 11 + predictions[condition][readout][valid]).ravel(),
                                 minlength=121).reshape(11, 11).tolist() if target is not None else [[0] * 11 for _ in range(11)]
            matrices[key] = matrix
            metrics[key] = metrics_from_confusion(matrix)
    valid_difference, all_difference = {}, {}
    for condition in CONDITIONS:
        different = predictions[condition]["h_keep"] != predictions[condition]["h_onset_reset"]
        valid_difference[condition] = int(different[valid].sum())
        all_difference[condition] = float(different.mean())
    return matrices, metrics, valid_difference, all_difference, count


def validate_model_inputs(backends):
    """Only sequence length/gradient horizon may differ between these inputs."""
    first = backends[CONDITIONS[0]]
    root = Path(first.prepared_root).resolve()
    representation = first.cfg.dataset.representation
    expected = tuple(tuple(float(v) for v in getattr(representation, name))
                     for name in ("normalize_mean", "normalize_std"))
    for backend in backends.values():
        rep = backend.cfg.dataset.representation
        actual = tuple(tuple(float(v) for v in getattr(rep, name)) for name in ("normalize_mean", "normalize_std"))
        if Path(backend.prepared_root).resolve() != root or tuple(backend.frame_size) != tuple(first.frame_size) or actual != expected:
            raise ValueError("T16/T32 prepared inputs or normalization differ")


def canvas_frames(backends, frames, records, scene, panel, archive, table, metrics, progress):
    from event_state.evaluation.sequence_retention_replay import replay_multiple
    from tools.render_activity_comparison import event_frame, rgb_frame
    first = backends[CONDITIONS[0]]
    headers = ["source_timestamp_us", "video_time_s", "window_start_us", "elapsed_since_onset_s", "reset_before_this_input",
               "event_count", "window_us", "event_rate_hz", "activity_group", "gt_available", "valid_pixels", "rgb_available"]
    headers += [f"{key}_{metric}" for key in prediction_keys() for metric in METRICS]
    headers += [f"{c}_keep_reset_disagreement_all_pixels" for c in CONDITIONS]
    table.writerow(headers)
    for frame, row, predictions in replay_multiple(backends, progress.inputs(frames), records, scene):
        timestamp = int(row["timestamp"])
        progress.completed = max(progress.completed, int(frame["frame_index"]))
        progress.report("rendering native episode")
        target = first.ground_truth(scene["sequence"], timestamp)
        if target is not None:
            target = checked_mask(target, first.frame_size, target=True)
        for condition in CONDITIONS[1:]:
            import numpy as np
            compared = backends[condition].ground_truth(scene["sequence"], timestamp)
            if ((target is None) != (compared is None) or target is not None
                    and not np.array_equal(target, checked_mask(compared, first.frame_size, target=True))):
                raise ValueError("T16/T32 ground-truth availability or label pixels differ")
        masks, target = archive.append(timestamp, row, predictions, target)
        matrices, per_frame, disagreement, all_disagreement, valid_pixels = confusion_masks(masks, target)
        metrics.update(timestamp, int(row["previous_timestamp"]), confusions=matrices, disagreements=disagreement,
                       valid_pixels=valid_pixels, gt_available=target is not None)
        rgb = rgb_frame("m3ed", "semantic", first.cfg, first.prepared_root, scene["sequence"], timestamp, missing_ok=True)
        values = [timestamp, (timestamp - scene["start_us"]) / 1e6, row["previous_timestamp"],
                  (timestamp - scene["q1_start_us"]) / 1e6, timestamp == scene["reset_input_us"],
                  row["event_count"], row["window_us"], row["event_rate_hz"], row["group"],
                  target is not None, valid_pixels, rgb is not None]
        values += [per_frame[key][metric] for key in prediction_keys() for metric in METRICS]
        values += [all_disagreement[c] for c in CONDITIONS]
        table.writerow(values)
        yield panel.draw(rgb=rgb, events=event_frame(frame["events"], "m3ed", "semantic"), target=target,
                         predictions=masks, metrics=per_frame, timestamp=timestamp, row=row)
    if progress.completed != progress.total:
        raise ValueError("Retention replay did not consume the complete warmup and display interval")


def render(args):
    from event_state.activity_quantiles import ActivityIndex
    from event_state.activity_reporting import validate_activity_source
    from event_state.dense.source import prepared_frames
    from event_state.evaluation.sequence_retention_backend import SequenceRetentionBackend
    from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics
    from tools.render_activity_comparison import cjk_font

    plan_path = args.plan.expanduser().resolve(strict=True)
    plan_sha = sha256_file(plan_path)
    plan = read(plan_path)
    if plan.get("study") != STUDY or set(plan.get("models", {})) != set(CONDITIONS):
        raise ValueError("Expected the receipt-bound T16/T32 retention-review plan")
    matches = [scene for scene in plan["scenes"] if scene["id"] == args.episode]
    if len(matches) != 1:
        raise ValueError("Expected one requested retention episode in the plan")
    scene = matches[0]
    stamps = validate_scene(scene)
    if args.output.is_symlink() or args.output.exists():
        raise FileExistsError(f"Preserving existing retention output: {args.output}")
    output = args.output.expanduser().resolve()
    if args.parent_lock_fd is not None:
        if (not stat.S_ISREG(os.fstat(args.parent_lock_fd).st_mode)
                or not os.path.samestat(os.fstat(args.parent_lock_fd), (plan_path.parent / ".lock").stat())):
            raise ValueError("Worker received another review's parent lock descriptor")
        fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.device == "cuda":
        from tools.run_temporal_downstream import idle_gpus
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
            raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    assets = source_assets(plan)
    activity = ActivityIndex.load(plan["activity_manifest"])
    if activity.identity["manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("Retention activity manifest differs from the selected scene")
    records = [activity.lookup(scene["sequence"], timestamp) for timestamp in activity.timestamps(scene["sequence"])]
    record_stamps = {r["timestamp"] for r in records}
    if not records or any(t not in record_stamps for t in stamps):
        raise ValueError("Activity timeline does not cover every selected native input")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / ("." + output.name + ".partial-" + uuid4().hex)
    staging.mkdir()
    progress = InputProgress(scene, args.worker_status)
    progress.report("initializing two receipt-bound models", force=True, partial=str(staging))
    try:
        with ExitStack() as stack:
            backends = {}
            for condition in CONDITIONS:
                backend = SequenceRetentionBackend(plan["models"][condition], plan["project_root"],
                    data_root=plan["data_root"], device=args.device)
                stack.callback(backend.close)
                if tuple(backend.frame_size) != (352, 640):
                    raise ValueError("Expected native 352x640 M3ED Semantic geometry")
                backends[condition] = backend
            first = backends[CONDITIONS[0]]
            validate_model_inputs(backends)
            validate_activity_source(activity, scene["sequence"], read(first.prepared_root / scene["sequence"] / "metadata.json"))
            identities = {condition: backend.identity for condition, backend in backends.items()}
            cutpoints = [cut["event_rate_hz"] for cut in activity.identity["cutpoints"]]
            panel = RetentionPanels(scene, records, cutpoints, cjk_font(args.font), CONDITIONS, first.frame_size)
            metrics = EpisodeMetrics(prediction_keys(), scene)
            video = staging / "comparison.mp4"
            frames = prepared_frames(first.prepared_root, scene["sequence"], first.cfg, "m3ed")
            with closing(PredictionArchive(staging / "predictions.h5", scene, first.frame_size, models=identities)) as archive:
                with (staging / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
                    canvases = canvas_frames(backends, frames, records, scene, panel, archive, csv.writer(stream), metrics, progress)
                    first_canvas = next(canvases)
                    encode_native_video(ffmpeg_executable(), video, stamps, scene["end_us"], first_canvas.size,
                                        (canvas.tobytes() for canvas in chain((first_canvas,), canvases)))
                archive.finish()
            progress.report("verifying video timestamps and lossless masks", force=True)
            summary = metrics.summary()
            summary.update(episode_id=scene["id"], prediction_archive="predictions.h5",
                           natural_low_activity_onset_evaluated=True, automatic_object_tracking=False)
            save(staging / "metrics.json", summary)
            timing = verify_video_timestamps(video, stamps, scene["end_us"])
        if sha256_file(plan_path) != plan_sha or source_assets(plan) != assets:
            raise ValueError("Retention plan or source artifacts changed during inference")
        files = {name: sha256_file(staging / name) for name in ("comparison.mp4", "frames.csv", "metrics.json", "predictions.h5")}
        save(staging / "manifest.json", dict(study=STUDY, version=1, episode_id=scene["id"], scene=scene,
             plan_sha256=plan_sha, models=identities, files=files, timing=timing,
             state_policy="continuous from sequence start; clear h/c once before reset_input_us",
             label_scope="InternImage pseudo Semantic classes; no instance IDs or automatic object tracking"))
        (staging / "_SUCCESS").write_text("All native inputs, six predictions, lossless masks and timestamps verified.\n")
        if output.exists():
            raise FileExistsError(f"Output appeared while rendering; preserving both attempts: {output}")
        staging.rename(output)
        progress.report("completed", force=True)
        if args.worker_result:
            save(args.worker_result, dict(episode_id=scene["id"], run=str(output)))
        print(f"Completed retention episode: {output / 'comparison.mp4'}", flush=True)
    except BaseException as error:
        if staging.exists():
            save(staging / "_FAILED.json", dict(error=type(error).__name__, message=str(error), partial=str(staging)))
        progress.report("failed; partial artifacts preserved", force=True, partial=str(staging))
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--episode", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--worker-status", type=Path)
    p.add_argument("--worker-result", type=Path)
    p.add_argument("--parent-lock-fd", type=int)
    p.add_argument("--font", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return p


if __name__ == "__main__":
    render(parser().parse_args())
