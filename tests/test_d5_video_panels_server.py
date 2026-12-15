"""Small CPU checks for the event-only memory comparison video on the server."""
import numpy as np
import pytest

from event_state.evaluation.d5_video_panels import D5Panels, _car_iou, _FN, _FP, _TP
from event_state.evaluation.sequence_retention_metrics import CAR_CLASS, IGNORE_INDEX, ROAD_CLASS


@pytest.fixture(scope="module")
def panels():
    return D5Panels("car_urban_day_ucity_small_loop")


@pytest.fixture
def frame():
    road = np.full((352, 640), ROAD_CLASS, np.uint8)
    predictions = {key: road.copy() for key in ("D0", "D0h", "D1", "D2", "D5")}
    return dict(rgb=np.full((352, 640, 3), (90, 60, 150), dtype=np.uint8),
                events=np.full((352, 640, 3), 245, np.uint8), target=road,
                predictions=predictions, past_weight=np.zeros((22, 40), np.float32),
                write=np.zeros((22, 40), np.float32), relative_s=15., roi=None)


def test_prediction_order_and_native_car_comparison(panels, frame):
    pred = frame["predictions"]
    pred["D1"][0, 1] = CAR_CLASS
    pred["D2"][0, 2] = CAR_CLASS
    pred["D5"][0, [0, 1, 3]] = CAR_CLASS
    frame["target"][0, [0, 2]] = CAR_CLASS
    frame["target"][0, 3] = IGNORE_INDEX
    assert _car_iou(pred["D5"], frame["target"]) == pytest.approx(1 / 3)
    image = panels.draw(**frame)
    assert image.mode == "RGB" and image.size == panels.size == (1920, 1248)
    pixels = np.asarray(image)
    np.testing.assert_array_equal(pixels[96, :640], frame["rgb"][0])
    np.testing.assert_array_equal(pixels[96, 640:1280], frame["events"][0])
    np.testing.assert_array_equal(pixels[96, 1280:], panels.palette[frame["target"][0]])
    for col, key in enumerate(("D1", "D2", "D5")):
        np.testing.assert_array_equal(pixels[496, 640*col:640*(col+1)], panels.palette[pred[key][0]])
    np.testing.assert_array_equal(pixels[896, :5], [_TP, _FP, _FN, panels.palette[IGNORE_INDEX], (30, 20, 50)])


def test_binary_write_and_continuous_past_stay_patch_aligned(panels, frame):
    frame["past_weight"][0, :3] = (0., .5, 1.)
    frame["write"][0, 0] = 1.
    output = np.asarray(panels.draw(**frame))
    for i, level in enumerate((0, 128, 256)):
        assert (output[896:912, 640 + i*16:656 + i*16] == panels.past_lut[level]).all()
    assert (output[896:912, 1280:1296] == panels.write_lut[1]).all()
    assert (output[896:912, 1296:1312] == panels.write_lut[0]).all()
    assert (output[912, 1280] == panels.write_lut[0]).all()


def test_frame_support_and_missing_inputs(panels, frame):
    pred = frame["predictions"]["D5"]
    assert _car_iou(pred, frame["target"]) is None
    frame["target"].fill(IGNORE_INDEX)
    pred.fill(CAR_CLASS)
    assert _car_iou(pred, frame["target"]) is None
    assert _car_iou(pred, None) is None
    frame["rgb"] = None
    ignored = np.asarray(panels.draw(**frame))
    assert (ignored[896:1248, :640] == panels.palette[IGNORE_INDEX]).all()
    frame["target"] = None
    missing = np.asarray(panels.draw(**frame))
    assert not np.array_equal(missing[896:1248, :640], ignored[896:1248, :640])
    assert (missing[496:848, 1280:] == panels.palette[CAR_CLASS]).all()


def test_fixed_roi_uses_half_open_crop_on_every_tile(panels, frame):
    unmarked = np.asarray(panels.draw(**frame))
    frame["roi"] = (330, 245, 390, 305)
    marked = np.asarray(panels.draw(**frame))
    for row in range(3):
        for col in range(3):
            y, x = 96 + row * 400, col * 640
            for dy, dx in ((245, 330), (304, 389)):
                np.testing.assert_array_equal(marked[y + dy, x + dx], [255, 235, 87])
            for dy, dx in ((244, 329), (305, 390), (275, 360)):
                np.testing.assert_array_equal(marked[y + dy, x + dx], unmarked[y + dy, x + dx])
    np.testing.assert_array_equal(frame["rgb"][245, 330], [90, 60, 150])


@pytest.mark.parametrize("field,bad", [("past_weight", np.nan), ("past_weight", -1.),
                                      ("write", .2), ("write", np.inf)])
def test_invalid_gate(panels, frame, field, bad):
    frame[field][0, 0] = bad
    with pytest.raises(ValueError, match="22x40"):
        panels.draw(**frame)


def test_invalid_geometry_and_prediction_labels(panels, frame):
    with pytest.raises(ValueError, match="RGB"):
        panels.draw(**dict(frame, events=frame["events"][:-1]))
    with pytest.raises(ValueError, match="ROI"):
        panels.draw(**dict(frame, roi=(0, 0, 640, 353)))
    frame["predictions"]["D1"][0, 0] = IGNORE_INDEX
    with pytest.raises(ValueError, match="invalid semantic"):
        panels.draw(**frame)
