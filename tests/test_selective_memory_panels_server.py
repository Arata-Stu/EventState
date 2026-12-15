"""Synthetic CPU checks for the M3ED selective-memory frame renderer."""

import numpy as np
import pytest

from event_state.evaluation.selective_memory_panels import DELTA_LIMIT, MemoryPanels


@pytest.fixture
def panels():
    return MemoryPanels("car_urban_day_ucity_small_loop")


@pytest.fixture
def frame():
    keys = ("teacher", "E0", "E1", "M1", "M2", "M1_pre", "M2_pre")
    colors = {key: np.full((22, 40, 3), i * 20, dtype=np.uint8) for i, key in enumerate(keys)}

    def maps():
        return {key: np.zeros((22, 40), np.float32) for key in ("M1", "M2")}

    return dict(rgb=np.full((352, 640, 3), [18, 87, 146], dtype=np.uint8),
                events=np.full((352, 640, 3), 241, np.uint8),
                colors=colors, cosine={key: .9431 for key in keys if key != "teacher"},
                past=maps(), write=maps(), delta=maps(), elapsed_s=3., relative_s=-2.,
                activity_group="Q2", roi=None)


def test_all_pca_outputs_and_inputs_are_patch_aligned(panels, frame):
    frame["colors"]["teacher"][0, 0] = [255, 9, 16]
    frame["colors"] = dict(reversed(frame["colors"].items()))
    image = panels.draw(**frame)
    assert image.mode == "RGB" and image.size == panels.size == (1920, 1200)
    pixels = np.asarray(image)
    assert (pixels[50, 5] == [18, 87, 146]).all()
    assert (pixels[50, 485] == 241).all()
    assert (pixels[36:48, 960:972] == [255, 9, 16]).all()
    assert (pixels[48, 960] == 0).all() and (pixels[36, 972] == 0).all()
    for col, level in enumerate((20, 40, 60, 80)):
        assert (pixels[336:600, 480 * col:480 * (col + 1)] == level).all()
    assert (pixels[700, 75] == 100).all() and (pixels[1000, 75] == 120).all()
    frame.update(rgb=None)
    missing = np.asarray(panels.draw(**frame))
    assert not np.array_equal(missing[50, 5], pixels[50, 5])
    assert np.array_equal(missing[:, 480:], pixels[:, 480:])


def test_signed_delta_saturation_and_gate_scales(panels, frame):
    frame["delta"]["M1"][0, :5] = [-1., -DELTA_LIMIT, 0., DELTA_LIMIT, 1.]
    frame["delta"]["M2"][0, 2] = -DELTA_LIMIT / 2
    frame["past"]["M1"][0, :3] = [0., .5, 1.]
    frame["write"]["M2"][0, 1] = 1.
    pixels = np.asarray(panels.draw(**frame))
    for col, index in enumerate((0, 0, 128, 256, 256)):
        np.testing.assert_array_equal(pixels[637, 1441 + 12 * col], panels.delta_lut[index])
    assert panels.delta_lut[0, 2] > panels.delta_lut[0, 0]  # negative is blue
    assert panels.delta_lut[-1, 0] > panels.delta_lut[-1, 2]  # positive is red
    np.testing.assert_array_equal(pixels[937, 1465], panels.delta_lut[64])
    for col, index in enumerate((0, 128, 256)):
        np.testing.assert_array_equal(pixels[637, 481 + 12 * col], panels.past_lut[index])
    for col in (0, 1):
        np.testing.assert_array_equal(pixels[937, 961 + 12 * col], panels.write_lut[col])


def test_fixed_box_uses_aligned_crop_and_leaves_center_visible(panels, frame):
    unmarked = np.asarray(panels.draw(**frame))
    frame["roi"] = (330, 245, 390, 305)
    marked = np.asarray(panels.draw(**frame))
    for row, col in ((0, 0), (0, 2), (1, 3), (2, 0), (3, 2)):
        top, left = row * 300 + 36, col * 480
        box = marked[top:top+264, left:left+480]
        np.testing.assert_array_equal(box[183, 247], [255, 235, 87])
        np.testing.assert_array_equal(box[228, 292], [255, 235, 87])
        np.testing.assert_array_equal(box[206, 270], unmarked[top + 206, left + 270])
    frame["roi"] = (0, 0, 640, 360)
    with pytest.raises(ValueError, match="ROI"):
        panels.draw(**frame)


@pytest.mark.parametrize("key,bad", [("delta", np.nan), ("write", .5), ("past", 1.01)])
def test_invalid_gate_inputs_fail(panels, frame, key, bad):
    frame[key]["M1"][0, 0] = bad
    with pytest.raises(ValueError):
        panels.draw(**frame)


def test_invalid_grid_and_input_geometry_fail(panels, frame):
    frame["colors"]["M1"] = np.zeros((40, 22, 3), np.uint8)
    with pytest.raises(ValueError, match="shape"):
        panels.draw(**frame)
    frame["colors"]["M1"] = frame["colors"]["M2"]
    frame["events"] = np.zeros((360, 640, 3), np.uint8)
    with pytest.raises(ValueError, match="shape"):
        panels.draw(**frame)
