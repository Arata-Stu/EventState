"""Small OpenCV fixtures for the event-derived mask translation."""
import cv2
import numpy as np
import pytest

from event_state.evaluation.sequence_mask_flow import estimate_mask_translation, translate_mask


@pytest.fixture
def contours():
    mask = np.zeros((120, 144), dtype=bool)
    mask[25:87, 35:105] = True
    events = np.zeros(mask.shape, dtype=np.uint8)
    cv2.rectangle(events, (35, 25), (104, 86), color=150, thickness=1)
    for x, y in [(35, 35), (35, 60), (104, 48), (104, 70),
                 (54, 25), (85, 25), (54, 86), (85, 86)]:
        cv2.circle(events, (x, y), radius=3, color=250, thickness=-1)
    return mask, events


def test_estimate_translation_from_event_contours(contours):
    mask, event = contours
    shifted = np.zeros_like(event)
    shifted[3:, 7:] = event[:-3, :-7]
    motion = estimate_mask_translation(event, shifted, mask)
    assert motion == pytest.approx((7.0, 3.0), abs=0.5)


def test_static_supported_tracks_and_missing_events_are_distinct(contours):
    mask, event = contours
    assert estimate_mask_translation(event, event, mask) == pytest.approx((0.0, 0.0), abs=0.1)
    empty_frame = np.zeros_like(event)
    assert estimate_mask_translation(event, empty_frame, mask) is None
    assert estimate_mask_translation(empty_frame, event, mask) is None
    assert estimate_mask_translation(event, event, np.zeros_like(mask)) is None
    unrelated = empty_frame.copy()
    unrelated[-10:, -10:] = event[20:30, 30:40]
    assert estimate_mask_translation(event, unrelated, mask) is None


def test_mask_translation_clips_to_the_image_without_wraparound():
    mask = np.zeros((8, 9), dtype=bool)
    mask[3:6, 2:6] = True
    expected = np.zeros_like(mask)
    expected[1:4, 6:9] = True
    result = translate_mask(mask, 4.0, -2.0)
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.bool_
    assert not translate_mask(mask, 10**9, 0).any()
    with pytest.raises(ValueError, match="finite"):
        translate_mask(mask, float("nan"), 0)
