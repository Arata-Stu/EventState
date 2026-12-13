"""Small CPU replay checking per-input CSV, mask support and diagnostic scope."""
import csv
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from event_state.activity_quantiles import canonical_sha256
from event_state.evaluation.sequence_memory import policies as memory_policies
from event_state.evaluation.sequence_memory_metrics import UCITY, UCITY_ROI, evaluate
from tools.render_sequence_retention_episode import InputProgress


@pytest.mark.parametrize("sequence", [UCITY, "car_urban_day_rittenhouse"])
def test_replay_uses_warmup_and_matches_valid_pixels_per_scope(tmp_path, monkeypatch, sequence):
    scene = dict(id="fixture", sequence=sequence, warmup_frames_before_start=1, frames=3,
                 timestamps_us=[100_000, 6_100_000, 21_100_000], q1_start_us=100_000, q1_end_us=20_100_000)
    (tmp_path / sequence).mkdir()
    (tmp_path / sequence / "metadata.json").write_text("{}")
    clock = [0, 50_000, *scene["timestamps_us"]]
    frames = {t: dict(sequence_name=sequence, timestamp=t, previous_timestamp=prev, event_count=3)
              for prev, t in zip(clock, clock[1:])}
    monkeypatch.setattr("event_state.dense.source.prepared_frames", lambda *_: frames.values())
    activity = SimpleNamespace(lookup=lambda name, t: frames[t],
                               source_metadata_sha256={sequence: canonical_sha256({})})
    policies = memory_policies(event_only=sequence != UCITY, learned=sequence == UCITY)
    road = np.full((352, 640), 5, dtype=np.uint8)
    car = np.full_like(road, 8)
    target = np.full_like(road, 255)
    x, y = UCITY_ROI[:2]
    target[y, x:x + 2] = [8, 5]
    target[y, x - 1] = 8  # Outside the fixed UCity crop.
    seen = []

    def step(frame, *, predict):
        seen.append((frame["timestamp"], predict))
        if not predict:
            return None
        result = dict(predictions={p: road if p == "D0" else car for p in policies},
                      diagnostics={p: dict(read=None if p == "D0" else 0.25) for p in policies})
        if sequence == UCITY:
            result["roi_diagnostics"] = {p: dict(read=None if p == "D0" else 0.75) for p in policies}
        return result

    backend = SimpleNamespace(prepared_root=tmp_path, cfg=None, frame_size=road.shape, policies=policies,
        diagnostic_fields=("read",), step=step, ground_truth=lambda name, t: None if t == 100_000 else target)
    stream = StringIO()
    reports = evaluate(scene, backend, activity, InputProgress(scene), csv.writer(stream))
    assert seen == [(50_000, False), (100_000, True), (6_100_000, True), (21_100_000, True)]
    stream.seek(0)
    prefix, q1, recovery = csv.DictReader(stream)
    assert prefix["gt_available"] == "False" and prefix["image_D0_mIoU"] == ""
    assert prefix["image_D0_evaluated_pixels"] == "0" and prefix["image_D0_read"] == ""
    assert q1["image_D0_car_to_road_pixels"] == q1["image_D0_car_gt_pixels"] == "2"
    assert q1["image_D2_car_predicted_pixels"] == q1["image_D2_car_union_pixels"] == "3"
    assert q1["image_D2_read"] == "0.25"
    assert recovery["image_D2_noncar_gt_pixels"] == recovery["image_D2_car_false_positive_pixels"] == "1"
    assert reports["image"]["groups"]["all"]["diagnostic_frames"]["D2"]["read"] == 3
    if sequence == UCITY:
        assert q1["fixed_car_roi_D5_read"] == "0.75"
        assert q1["fixed_car_roi_D5_evaluated_pixels"] == "2"
        assert q1["fixed_car_roi_D5_car_gt_pixels"] == "1"
        hold = reports["fixed_car_roi"]["groups"]["hold_5_20"]
        assert hold["diagnostics"]["D5"]["read"] == .75
        assert hold["metrics"]["D5"]["car_precision"] == .5
    else:
        assert set(reports) == {"image"}
        assert not any("fixed_car_roi" in field or "_D5_" in field or "_D3_" in field for field in q1)
