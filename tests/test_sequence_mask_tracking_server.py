"""Synthetic comparisons for event-only seeding, holding, moving and retiring a mask."""

import numpy as np
import pytest

from event_state.evaluation import sequence_mask_flow as flow
from event_state.evaluation.sequence_mask_tracking import SequenceMaskTracker
from event_state.evaluation.sequence_retention_metrics import CAR_CLASS, ROAD_CLASS


def fixture_frame():
    labels = np.full((80, 120), ROAD_CLASS, dtype=np.uint8)
    mask = np.zeros_like(labels, dtype=bool)
    mask[53:65, 49:70] = True
    events = np.zeros_like(labels)
    events[53, 49:70] = 200
    events[64, 49:70] = 200
    events[53:65, 49] = 200
    events[53:65, 69] = 200
    labels[mask] = CAR_CLASS
    return labels, mask, events


def test_seed_requires_local_evidence_then_both_policies_hold_on_missing_events():
    tracker = SequenceMaskTracker()
    labels, seed, event_image = fixture_frame()
    quiet = np.zeros_like(event_image)
    boot = tracker.step(labels, quiet)
    assert not boot["diagnostics"]["seeded"] and tracker.initial_mask is None
    distractor = quiet.copy()
    distractor[45:73, 2:20] = 255
    assert not tracker.step(labels, distractor)["diagnostics"]["seeded"]
    assert tracker.step(labels, event_image)["diagnostics"]["seeded"]
    assert not tracker.initial_mask.flags.writeable
    assert not tracker.mask_for("z_fixed_mask").flags.writeable
    assert np.array_equal(tracker.initial_mask, seed)

    road = np.full_like(labels, ROAD_CLASS)
    step = tracker.step(road, quiet)
    assert step["diagnostics"]["fixed_action"] == step["diagnostics"]["flow_action"] == "held"
    assert not step["diagnostics"]["flow_measured"]
    assert np.array_equal(step["predictions"]["z"], road)
    assert np.array_equal(step["predictions"]["z_fixed_mask"] == CAR_CLASS, seed)
    assert np.array_equal(step["predictions"]["z_flow_mask"] == CAR_CLASS, seed)


def test_flow_keeps_the_anchor_through_dropout_and_replaces_the_old_position(monkeypatch):
    tracker = SequenceMaskTracker()
    labels, seed, event_image = fixture_frame()
    road = np.full_like(labels, ROAD_CLASS)
    quiet = np.zeros_like(event_image)
    new_events = np.roll(event_image, 25, axis=1)
    requests = []

    def measured(previous, current, mask):
        requests.append((previous.copy(), current.copy(), mask.copy()))
        return (25.0, 0.0) if np.any(current) else None

    monkeypatch.setattr(flow, "estimate_mask_translation", measured)
    tracker.step(labels, event_image)
    tracker.step(road, quiet)
    step = tracker.step(road, new_events)
    moved = np.roll(seed, 25, axis=1)
    assert step["diagnostics"]["flow_action"] == "warped"
    assert step["diagnostics"]["flow_dx"] == 25.0 and step["diagnostics"]["flow_applied"]
    assert np.array_equal(requests[-1][0], event_image)
    assert np.array_equal(requests[-1][2], seed)
    assert np.array_equal(step["predictions"]["z_fixed_mask"] == CAR_CLASS, seed)
    assert np.array_equal(step["predictions"]["z_flow_mask"] == CAR_CLASS, moved)
    assert np.all(step["predictions"]["z_flow_mask"][seed] == ROAD_CLASS)
    assert np.array_equal(tracker.mask_for("z_flow_mask"), moved)


def test_supported_semantic_match_reanchors_both_policies_and_exit_is_not_reseeded(monkeypatch):
    tracker = SequenceMaskTracker()
    labels, seed, event_image = fixture_frame()
    tracker.step(labels, event_image)
    monkeypatch.setattr(flow, "estimate_mask_translation", lambda *_: None)
    moved_labels = np.roll(labels, 5, axis=1)
    moved_events = np.roll(event_image, 5, axis=1)
    step = tracker.step(moved_labels, moved_events)
    moved = np.roll(seed, 5, axis=1)
    assert step["diagnostics"]["fixed_action"] == step["diagnostics"]["flow_action"] == "refreshed"
    assert np.array_equal(tracker.mask_for("z_fixed_mask"), moved)
    assert np.array_equal(tracker.mask_for("z_flow_mask"), moved)
    assert np.array_equal(tracker.initial_mask, seed)

    observations = iter([(36.0, 0.0), (26.0, 0.0)])
    monkeypatch.setattr(flow, "estimate_mask_translation", lambda *_: next(observations))
    road = np.full_like(labels, ROAD_CLASS)
    assert tracker.step(road, moved_events)["diagnostics"]["flow_action"] == "warped"
    exit_step = tracker.step(road, moved_events)
    assert exit_step["diagnostics"]["flow_action"] == "exited"
    assert tracker.mask_for("z_flow_mask") is None
    assert np.array_equal(exit_step["predictions"]["z_flow_mask"], road)
    fresh = tracker.step(labels, event_image)
    assert fresh["diagnostics"]["flow_action"] == "inactive"
    assert not fresh["diagnostics"]["seeded"] and tracker.mask_for("z_flow_mask") is None


def test_fractional_motion_keeps_the_latest_anchor_without_rounding_a_pixel_each_frame(monkeypatch):
    tracker = SequenceMaskTracker()
    labels, seed, event_image = fixture_frame()
    tracker.step(labels, event_image)
    road = np.full_like(labels, ROAD_CLASS)
    received_anchors = []

    def measured(previous, current, mask):
        received_anchors.append(previous.copy())
        return (0.6, 0.0)

    monkeypatch.setattr(flow, "estimate_mask_translation", measured)
    inputs = [np.roll(event_image, n, axis=1) for n in range(1, 6)]
    motions = [tracker.step(road, image)["diagnostics"]["flow_applied"] for image in inputs]
    assert motions == [True, False, True, False, True]
    assert all(np.array_equal(old, new) for old, new in zip(received_anchors, [event_image, *inputs[:-1]], strict=True))
    assert np.array_equal(tracker.mask_for("z_flow_mask"), np.roll(seed, 3, axis=1))


def test_motion_diagnostics_include_a_warp_followed_by_observation_refresh(monkeypatch):
    tracker = SequenceMaskTracker()
    labels, _, event_image = fixture_frame()
    tracker.step(labels, event_image)
    monkeypatch.setattr(flow, "estimate_mask_translation", lambda *_: (5.0, 0.0))
    step = tracker.step(np.roll(labels, 5, axis=1), np.roll(event_image, 5, axis=1))
    assert step["diagnostics"]["flow_action"] == "refreshed"
    assert step["diagnostics"]["flow_measured"] and step["diagnostics"]["flow_applied"]


def test_input_rejects_rgb_and_geometry_change():
    tracker = SequenceMaskTracker()
    labels, _, event_image = fixture_frame()
    with pytest.raises(ValueError, match="aligned"):
        tracker.step(labels, np.repeat(event_image[..., None], 3, axis=2))
    tracker.step(labels, event_image)
    with pytest.raises(ValueError, match="geometry changed"):
        tracker.step(labels[:-1], event_image[:-1])


def test_ucity_replay_scores_old_footprint_after_an_event_observed_move(monkeypatch):
    import csv
    from io import StringIO
    from types import SimpleNamespace
    from tools.eval_ucity_mask_tracking import UCITY, evaluate
    from tools.render_sequence_retention_episode import InputProgress

    road = np.full((352, 640), ROAD_CLASS, dtype=np.uint8)
    observed = road.copy()
    observed[260:280, 340:356] = CAR_CLASS
    active = (observed == CAR_CLASS).astype(np.uint8) * 255
    moved = np.roll(observed, 25, axis=1)
    inference = {80_000: (observed, active), 120_000: (road, np.zeros_like(active)),
                 160_000: (road, np.roll(active, 25, axis=1))}
    target = {80_000: observed, 120_000: observed, 160_000: moved}
    scene = {"id": "fixture", "warmup_frames_before_start": 1, "frames": 3,
             "q1_start_us": 80_000, "q1_end_us": 120_000, "timestamps_us": list(inference)}
    frames = [dict(sequence_name=UCITY, timestamp=s, previous_timestamp=s-40_000, event_count=8)
              for s in (40_000, *inference)]
    activity = SimpleNamespace(lookup=lambda _, stamp: dict(previous_timestamp=stamp-40_000, event_count=8))
    backend = SimpleNamespace(frame_size=road.shape, step=lambda frame: inference[frame["timestamp"]],
                              ground_truth=lambda _, stamp: target[stamp])
    monkeypatch.setattr(flow, "estimate_mask_translation", lambda _, events, _mask: (25., 0.) if events.any() else None)
    stream = StringIO()
    result = evaluate(scene, iter(frames), activity, backend, SequenceMaskTracker(), csv.writer(stream), InputProgress(scene))

    assert result["first_seed"]["reference_car_pixels"] == 320
    footprint = result["scopes"]["pre_onset_saved_mask"]["groups"]
    assert footprint["q1"]["metrics"]["z_fixed_mask"]["car_recall"] == 1.0
    assert footprint["q1"]["metrics"]["z_flow_mask"]["car_recall"] == 1.0
    assert footprint["recovery"]["metrics"]["z_fixed_mask"]["car_false_positive_pixels"] == 320
    assert footprint["recovery"]["metrics"]["z_flow_mask"]["car_false_positive_pixels"] == 0
    assert len(list(csv.DictReader(StringIO(stream.getvalue())))) == 3
