"""Server-side synthetic render/archive checks; no pretrained assets or GPU required."""
from contextlib import ExitStack, closing
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
import pytest

from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics
from event_state.evaluation.sequence_retention_panels import RetentionPanels
from tools import render_sequence_retention_episode as renderer


def scene():
    return dict(id="synthetic_episode", sequence="car_urban_day_ucity_small_loop", kind="Q1 onset reset",
        timestamps_us=[40000, 80000, 120000], start_us=40000, end_us=160000, duration_us=120000,
        frames=3, terminal_hold_us=40000, warmup_frames_before_start=0,
        q1_start_us=40000, q1_end_us=120000, reset_input_us=80000, low_fraction=1., high_fraction=0.)


def record(timestamp):
    return dict(sequence=scene()["sequence"], timestamp=timestamp, previous_timestamp=timestamp - 40000,
                event_count=10, window_us=40000, event_rate_hz=250., group="p00_20")


def predictions(shape=(2, 3), value=8):
    return {condition: {readout: np.full(shape, value, dtype=np.uint8) for readout in renderer.READOUTS}
            for condition in renderer.CONDITIONS}


def test_lossless_hdf5_schema_round_trip_and_missing_targets(tmp_path):
    path = tmp_path / "predictions.h5"
    masks = predictions()
    target = np.array([[8, 5, 255], [8, 8, 5]], dtype=np.uint8)
    with closing(renderer.PredictionArchive(path, scene(), target.shape, models={})) as archive:
        for number, timestamp in enumerate(scene()["timestamps_us"]):
            archive.append(timestamp, record(timestamp), masks, None if number == 1 else target)
        archive.finish()
    with h5py.File(path) as stored:
        assert stored.attrs["complete"]
        assert stored["timestamps_us"][:].tolist() == scene()["timestamps_us"]
        assert stored["gt_available"][:].tolist() == [True, False, True]
        assert stored["elapsed_since_onset_s"][:].tolist() == [0., .04, .08]
        assert np.array_equal(stored["target"][0], target)
        assert np.all(stored["target"][1] == 255)
        for condition in renderer.CONDITIONS:
            for readout in renderer.READOUTS:
                dataset = stored[f"predictions/{condition}/{readout}"]
                assert dataset.dtype == np.dtype("uint8")
                assert dataset.compression == "gzip"
                assert np.array_equal(dataset[:], np.stack([masks[condition][readout]] * 3))


def test_archive_rejects_bad_class_ids_and_missing_or_reordered_frames(tmp_path):
    with closing(renderer.PredictionArchive(tmp_path / "predictions.h5", scene(), (2, 3), models={})) as archive:
        with pytest.raises(ValueError, match="every native timestamp"):
            archive.append(80000, record(80000), predictions(), None)
        bad = predictions()
        bad[renderer.CONDITIONS[0]]["z"] = np.full((2, 3), -1, dtype=np.int8)
        with pytest.raises(ValueError, match="invalid semantic"):
            archive.append(40000, record(40000), bad, None)
        bad[renderer.CONDITIONS[0]]["z"] = np.ones((2, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="integer label"):
            archive.append(40000, record(40000), bad, None)
        with pytest.raises(ValueError, match="before all native"):
            archive.finish()


def test_car_confusion_is_class_pixel_based_and_missing_gt_stays_na():
    target = np.array([[8, 8, 5], [255, 8, 5]], dtype=np.uint8)
    masks = predictions()
    for condition in renderer.CONDITIONS:
        for readout in renderer.READOUTS:
            masks[condition][readout][:] = np.array([[8, 5, 8], [8, 8, 5]], dtype=np.uint8)
    matrices, metrics, differences, all_differences, valid = renderer.confusion_masks(masks, target)
    assert valid == 5
    for value in metrics.values():
        assert value["car_IoU"] == .5
        assert value["car_recall"] == 2 / 3
        assert value["car_to_road_fraction"] == 1 / 3
    assert set(differences.values()) == {0}
    missing = renderer.confusion_masks(masks, None)
    assert missing[-1] == 0
    assert all(value["mIoU"] is None for value in missing[1].values())


def test_render_eta_does_not_extrapolate_prefix_speed_into_prediction_work(tmp_path, monkeypatch):
    ticks = iter((0., 1., 31., 32., 62.))
    monkeypatch.setattr(renderer.time, "time", lambda: next(ticks))
    selected = dict(id="eta_fixture", warmup_frames_before_start=5, frames=3)
    progress = renderer.InputProgress(selected, tmp_path / "status.json")
    progress.completed = 2
    progress.report("warmup from sequence start", force=True)
    progress.completed = 5
    progress.report("warmup from sequence start", force=True)
    progress.completed = 6
    progress.report("rendering native episode", force=True)
    assert "remaining_seconds" not in renderer.read(progress.path)
    progress.completed = 7
    progress.report("rendering native episode", force=True)
    status = renderer.read(progress.path)
    assert status["remaining_seconds"] == 30.
    assert status["phase_total_inputs"] == 3


def setup_render(tmp_path):
    selected = scene()
    prepared = tmp_path / "prepared"
    (prepared / selected["sequence"]).mkdir(parents=True)
    (prepared / selected["sequence"] / "metadata.json").write_text("{}")
    plan = dict(study=renderer.STUDY, models={c: {f: dict(condition=c) for f in ("h", "z")} for c in renderer.CONDITIONS},
                scenes=[selected], activity_manifest="activity.json", activity_manifest_sha256="activity-id",
                data_root=str(tmp_path / "data"), project_root=str(tmp_path), source_summary="summary.json",
                source_summary_sha256="unused-fixture")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    args = SimpleNamespace(plan=plan_path, episode=selected["id"], output=tmp_path / "render-run",
                           worker_status=tmp_path / "status.json", worker_result=tmp_path / "result.json",
                           parent_lock_fd=None, font=None, device="cpu")
    records = [record(timestamp) for timestamp in selected["timestamps_us"]]
    inputs = [dict(timestamp=row["timestamp"], previous_timestamp=row["previous_timestamp"],
                   sequence_name=selected["sequence"], frame_index=i + 1, events=None, event_count=10)
              for i, row in enumerate(records)]
    activity = SimpleNamespace(identity=dict(manifest_sha256="activity-id", cutpoints=[dict(event_rate_hz=x) for x in (100,200,300,400)]),
                               timestamps=lambda sequence: selected["timestamps_us"],
                               lookup=lambda sequence,timestamp: record(timestamp))

    class Backend:
        frame_size = (352, 640)
        prepared_root = prepared
        cfg = SimpleNamespace(dataset=SimpleNamespace(representation=SimpleNamespace(
            normalize_mean=[0., 0., 0.], normalize_std=[1., 1., 1.])))
        def __init__(self, receipts, project_root, **kwargs):
            self.identity = dict(condition=receipts["h"]["condition"])
        def ground_truth(self, sequence, timestamp):
            return None if timestamp == 120000 else np.full(self.frame_size, 8, dtype=np.uint8)
        def close(self):
            pass

    class Panels:
        def __init__(self, *args):
            pass
        def draw(self, **kwargs):
            return Image.new("RGB", (6, 6), "blue")

    def replay(backends, frames, records, scene):
        for frame, row in zip(frames, records):
            yield frame, row, predictions((352, 640))

    patches = [patch("event_state.activity_quantiles.ActivityIndex.load", return_value=activity),
        patch("event_state.activity_reporting.validate_activity_source"),
        patch("event_state.dense.source.prepared_frames", return_value=iter(inputs)),
        patch("event_state.evaluation.sequence_retention_backend.SequenceRetentionBackend", Backend),
        patch("event_state.evaluation.sequence_retention_replay.replay_multiple", side_effect=replay),
        patch("tools.render_activity_comparison.cjk_font", return_value="unused-font"),
        patch("tools.render_activity_comparison.rgb_frame", return_value=np.zeros((352, 640, 3), dtype=np.uint8)),
        patch("tools.render_activity_comparison.event_frame", return_value=np.zeros((352, 640, 3), dtype=np.uint8)),
        patch.object(renderer, "RetentionPanels", Panels), patch.object(renderer, "source_assets", return_value={}),
        patch.object(renderer, "ffmpeg_executable", return_value="unused-ffmpeg"),
        patch.object(renderer, "verify_video_timestamps", return_value=dict(verified=True, original_frames=3))]
    return args, patches


def test_complete_render_publishes_only_after_all_masks_metrics_and_timestamps(tmp_path):
    args, patches = setup_render(tmp_path)
    def encode(executable, output, timestamps, end, size, frames):
        assert len(list(frames)) == 3
        assert not args.output.exists()
        Path(output).write_bytes(b"synthetic-video")
    with ExitStack() as stack:
        for context in patches:
            stack.enter_context(context)
        stack.enter_context(patch.object(renderer, "encode_native_video", side_effect=encode))
        renderer.render(args)
    assert (args.output / "_SUCCESS").is_file()
    manifest = renderer.read(args.output / "manifest.json")
    assert manifest["episode_id"] == scene()["id"]
    assert set(manifest["files"]) == {"comparison.mp4", "frames.csv", "metrics.json", "predictions.h5"}
    assert all(renderer.sha256_file(args.output / name) == digest for name,digest in manifest["files"].items())
    assert renderer.read(args.worker_result) == dict(episode_id=scene()["id"], run=str(args.output))
    summary = renderer.read(args.output / "metrics.json")
    assert summary["automatic_object_tracking"] is False
    assert summary["natural_low_activity_onset_evaluated"] is True
    with (args.output / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert rows[0]["E1_b12_skip_seq16_h_keep_car_recall"] == "1.0"
    assert rows[-1]["E1_b12_skip_seq32_h_onset_reset_mIoU"] == ""


def test_failed_render_preserves_partial_and_existing_output_is_never_overwritten(tmp_path):
    args, patches = setup_render(tmp_path)
    def fail(executable, output, timestamps, end, size, frames):
        next(iter(frames))
        raise RuntimeError("synthetic encoder failure")
    with ExitStack() as stack:
        for context in patches:
            stack.enter_context(context)
        stack.enter_context(patch.object(renderer, "encode_native_video", side_effect=fail))
        with pytest.raises(RuntimeError, match="synthetic encoder"):
            renderer.render(args)
        assert not args.output.exists()
        partials = list(tmp_path.glob(".render-run.partial-*"))
        assert len(partials) == 1
        assert (partials[0] / "_FAILED.json").is_file()
        assert (partials[0] / "predictions.h5").is_file()
        assert not (partials[0] / "_SUCCESS").exists()
        args.output.mkdir()
        sentinel = args.output / "keep.txt"
        sentinel.write_text("keep")
        with pytest.raises(FileExistsError, match="Preserving existing"):
            renderer.render(args)
        assert sentinel.read_text() == "keep"


def test_native_encoder_keeps_original_timestamps_and_terminal_hold(tmp_path):
    output = tmp_path / "native.mp4"
    timestamps = [40000, 80000, 200000]
    images = [bytes([i, 0, 0]) * 64 for i in (20, 40, 60)]
    renderer.encode_native_video(renderer.ffmpeg_executable(), output, timestamps, 240000, (8, 8), images)
    timing = renderer.verify_video_timestamps(output, timestamps, 240000)
    assert timing


def test_panel_layout_uses_common_class_colors_and_even_native_geometry():
    from tools.render_activity_comparison import cjk_font
    try:
        font = cjk_font()
    except FileNotFoundError:
        pytest.skip("Japanese render font unavailable in this synthetic fixture environment")
    selected = scene()
    records = [record(timestamp) for timestamp in selected["timestamps_us"]]
    panel = RetentionPanels(selected, records, [100., 200., 300., 400.], font, renderer.CONDITIONS, (352, 640))
    masks = predictions((352, 640))
    target = np.full((352, 640), 8, dtype=np.uint8)
    per_frame = renderer.confusion_masks(masks, target)[1]
    image = panel.draw(rgb=np.zeros((352, 640, 3), dtype=np.uint8), events=np.zeros((352, 640, 3), dtype=np.uint8),
                       target=target, predictions=masks, metrics=per_frame, timestamp=80000, row=records[1])
    assert image.size == (1920, 1420)
    assert image.getpixel((10, 66 + 352 + 66 + 10)) == (0, 0, 142)
