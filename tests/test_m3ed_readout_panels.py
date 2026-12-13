"""CPU rendering fixtures for the training server's installed video dependencies."""

import numpy as np
import pytest

from event_state.evaluation.m3ed_readout_panels import HEAT_LIMIT, READOUTS, ReadoutPanels


@pytest.fixture
def frame():
    target = np.full((352, 640), 8, dtype=np.uint8)
    target[:, 320:] = 255
    predictions = {key: np.full_like(target, i + 1) for i, key in enumerate(READOUTS)}
    features = {key: np.full((22, 40, 3), 30 + i, np.uint8) for i, key in enumerate(READOUTS)}
    return dict(rgb=np.full((352, 640, 3), [180, 32, 9], np.uint8),
                events=np.full((352, 640, 3), 99, np.uint8), target=target,
                predictions=predictions, features=features,
                history_distance=np.zeros((22, 40)), timestamp_us=1234567,
                elapsed_s=1.2, event_rate_hz=1234, activity_group="Q1")


def test_readouts_share_class_colors_and_do_not_mix_feature_grids(frame):
    from tools.visualize_dsec_semantic_sequences import PALETTE

    panel = ReadoutPanels("car_urban_day_ucity_small_loop", None)
    frame["features"]["E1_h"][0, 0] = [0, 1, 2]
    frame["predictions"] = dict(reversed(frame["predictions"].items()))
    image = panel.draw(**frame)
    assert image.size == (1920, 1080) and image.mode == "RGB"
    pixels = np.asarray(image)
    assert tuple(pixels[200, 30]) == (180, 32, 9)
    assert tuple(pixels[200, 500]) == (99, 99, 99)
    assert np.array_equal(pixels[200, 980], PALETTE[8])
    assert tuple(pixels[200, 1350]) == (35, 35, 35)
    for col in range(4):
        assert np.array_equal(pixels[500, col * 480 + 21], PALETTE[col + 1])
        assert np.all(pixels[780, col * 480 + 21] == col + 30)
    assert np.all(pixels[710:722, 960:972] == [0, 1, 2])
    assert np.all(pixels[722, 960:972] == 32)
    frame.update(rgb=None, target=None)
    missing = np.asarray(panel.draw(**frame))
    assert not np.array_equal(missing[200, 30], pixels[200, 30])
    assert not np.array_equal(missing[200, 980], pixels[200, 980])


def test_cosine_heatmap_has_fixed_limits_and_rejects_nonfinite_values(frame):
    panel = ReadoutPanels("car_urban_day_rittenhouse", None)
    frame["history_distance"][0, 1:4] = [HEAT_LIMIT / 2, HEAT_LIMIT, 1.0]
    pixels = np.asarray(panel.draw(**frame))
    for col, index in enumerate((0, 128, 255, 255)):
        assert np.array_equal(pixels[80, 1440 + 12 * col], panel.heat[index])
    frame["history_distance"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        panel.draw(**frame)


def test_ignore_id_is_for_targets_only(frame):
    frame["predictions"]["E1_reset"][10, 15] = 255
    with pytest.raises(ValueError, match="class ID"):
        ReadoutPanels("car_urban_day_rittenhouse", None).draw(**frame)


def test_shared_h_colours_and_history_in_original_channels():
    import torch
    from event_state.evaluation.m3ed_readout_features import calibrate, ReadoutProjection

    base = torch.randn(3, 4, 16, generator=torch.Generator().manual_seed(4))
    maps = {key: base.clone() for key in READOUTS}
    fit = calibrate([(0, None, maps, None)], 1)
    projector = ReadoutProjection(fit, "cpu")
    colors, distance = projector.render(maps)
    assert np.array_equal(colors["E1_h"], colors["E1_reset"])
    assert np.allclose(distance, 0, atol=1e-6)
    maps["E1_reset"][0, 0] *= -1
    changed, distance = projector.render(maps)
    assert np.array_equal(changed["E1_h"], colors["E1_h"])
    assert np.isclose(distance[0, 0], 2)
    assert np.allclose(distance[1:], 0, atol=1e-6)


def test_two_pass_native_video_and_diagnostics(tmp_path, monkeypatch):
    import csv
    import torch
    from tools import render_m3ed_readout_review as review

    stamps = [100000, 140000, 185000]
    scene = dict(id="fixture", sequence="sample", start_us=stamps[0], end_us=225000,
                 timestamps_us=stamps, warmup_frames_before_start=0, frames=3)
    records = [dict(timestamp=t, previous_timestamp=p, event_count=20, window_us=t-p,
                    event_rate_hz=20 * 1e6 / (t-p), group="p40_60")
               for t, p in zip(stamps, [60000] + stamps[:-1])]
    rgb = np.full((352, 640, 3), [13, 44, 199], np.uint8)
    monkeypatch.setattr(review, "rgb_frame", lambda *args, **kwargs: rgb)
    colors = []
    draw = ReadoutPanels.draw

    def inspect(self, **kwargs):
        colors.append(kwargs["rgb"][0, 0].tolist())
        return draw(self, **kwargs)

    monkeypatch.setattr(ReadoutPanels, "draw", inspect)

    class Backend:
        cfg = prepared_root = None
        device = "cpu"
        passes = 0

        def frames(self, sequence):
            self.passes += 1
            for i, row in enumerate(records):
                maps = {key: torch.full((22, 40, 12), 1.0 + i) for key in READOUTS}
                maps["E1_h"][:, :, 0] += i
                yield dict(**row, sequence_name=sequence, events=torch.ones(3, 360, 640)), maps

        def predict(self, maps):
            masks = {k: np.zeros((352, 640), np.uint8) for k in READOUTS}
            masks["E1_h"][0, :2] = 8
            return masks

        def target(self, sequence, timestamp):
            if timestamp == stamps[1]:
                return None
            mask = np.full((352, 640), 255, np.uint8)
            mask[0, :2] = [8, 0]
            return mask

        def expected_gt_frames(self, sequence):
            return 2

    backend = Backend()
    result = review.render(backend, scene, records, tmp_path, dict(font=None, rgb_order="swap-rb"), None)
    assert backend.passes == 2
    assert colors == [[199, 44, 13]] * 3
    assert result["timing"]["native_frames"] == result["prediction_frames"] == 3
    with (tmp_path / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["source_timestamp_us"]) for row in rows] == stamps
    assert rows[0]["only_keep_correct_pixels"] == rows[0]["only_reset_correct_pixels"] == "1"
    assert rows[1]["only_keep_correct_pixels"] == ""
    assert rows[2]["valid_pseudo_pixels"] == "2"
