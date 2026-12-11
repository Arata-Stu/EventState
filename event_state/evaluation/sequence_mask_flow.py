"""Estimate a target mask's image translation from event contours."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


_EDGE_RADIUS = 6
_ACTIVITY_RADIUS = 2
_MIN_TRACKS = 5
_MAX_TRACKS = 96
_MAX_STEP_PX = 40.0
_MAX_CYCLE_ERROR_PX = 1.0
_MAX_PATCH_ERROR = 24.0
_INLIER_RADIUS_PX = 1.5
_MIN_INLIER_FRACTION = 0.60
FLOW_PARAMETERS = dict(method="OpenCV pyramidal Lucas-Kanade on GEP activity",
    edge_radius_pixels=_EDGE_RADIUS, activity_radius_pixels=_ACTIVITY_RADIUS,
    min_tracks=_MIN_TRACKS, max_tracks=_MAX_TRACKS, max_translation_pixels=_MAX_STEP_PX,
    max_cycle_error_pixels=_MAX_CYCLE_ERROR_PX, max_patch_error=_MAX_PATCH_ERROR,
    inlier_radius_pixels=_INLIER_RADIUS_PX, min_inlier_fraction=_MIN_INLIER_FRACTION)


def _validate_mask(mask: np.ndarray) -> None:
    if mask.ndim != 2 or mask.dtype.kind != "b" or not mask.size:
        raise ValueError("Expected a nonempty boolean H×W mask array")


def estimate_mask_translation(
    previous_image: np.ndarray, current_image: np.ndarray, previous_mask: np.ndarray
) -> tuple[float, float] | None:
    """Use event-supported contour tracks to estimate (dx right, dy down).

    Images are uint8 polarity-agnostic GEP activity with 0 for no
    event. Return None when the tracks cannot support a shared displacement.
    """
    import cv2
    import numpy as np

    _validate_mask(previous_mask)
    if any(image.shape != previous_mask.shape or image.dtype != np.uint8
           for image in (previous_image, current_image)):
        raise ValueError("Expected uint8 H×W event images on the mask grid")
    if not previous_mask.any() or min(previous_mask.shape) < 5:
        return None
    if min(np.count_nonzero(previous_image), np.count_nonzero(current_image)) < _MIN_TRACKS:
        return None

    edge_size = 2 * _EDGE_RADIUS + 1
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_size, edge_size))
    edge_band = cv2.morphologyEx(previous_mask.astype(np.uint8), cv2.MORPH_GRADIENT, edge_kernel)
    support_size = 2 * _ACTIVITY_RADIUS + 1
    support_kernel = np.ones((support_size, support_size), dtype=np.uint8)
    old_support = cv2.dilate((previous_image > 0).astype(np.uint8), support_kernel)
    new_support = cv2.dilate((current_image > 0).astype(np.uint8), support_kernel)
    corner_mask = edge_band & old_support
    if np.count_nonzero(corner_mask) < _MIN_TRACKS:
        return None

    # Smooth the sparse contours slightly to tolerate changes in event density.
    previous = cv2.GaussianBlur(previous_image, (5, 5), 1.1)
    current = cv2.GaussianBlur(current_image, (5, 5), 1.1)
    corners = cv2.goodFeaturesToTrack(
        previous, maxCorners=_MAX_TRACKS, qualityLevel=0.01, minDistance=4,
        mask=corner_mask, blockSize=5,
    )
    if corners is None or len(corners) < _MIN_TRACKS:
        return None

    lk = dict(winSize=(15, 15), maxLevel=2)
    moved, status, error = cv2.calcOpticalFlowPyrLK(previous, current, corners, None, **lk)
    if moved is None or status is None or error is None:
        return None
    origin, moved = corners.reshape(-1, 2), moved.reshape(-1, 2)
    motion = moved - origin
    height, width = current.shape
    good = (
        status.reshape(-1).astype(bool)
        & (error.reshape(-1) <= _MAX_PATCH_ERROR)
        & np.isfinite(moved).all(axis=1)
        & (np.linalg.norm(motion, axis=1) <= _MAX_STEP_PX)
        & (moved[:, 0] >= 0) & (moved[:, 0] <= width - 1)
        & (moved[:, 1] >= 0) & (moved[:, 1] <= height - 1)
    )
    origin, moved = origin[good], moved[good]
    if len(origin) < _MIN_TRACKS:
        return None
    x, y = np.rint(moved).astype(np.intp).T
    supported = new_support[y, x].astype(bool)
    origin, moved = origin[supported], moved[supported]
    if len(origin) < _MIN_TRACKS:
        return None
    returned, status, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, moved.reshape(-1, 1, 2), None, **lk
    )
    if returned is None or status is None:
        return None
    cycle_error = np.linalg.norm(returned.reshape(-1, 2) - origin, axis=1)
    consistent = status.reshape(-1).astype(bool) & (cycle_error <= _MAX_CYCLE_ERROR_PX)
    motion = (moved - origin)[consistent]
    if len(motion) < _MIN_TRACKS:
        return None

    center = np.median(motion, axis=0)
    inliers = np.linalg.norm(motion - center, axis=1) <= _INLIER_RADIUS_PX
    if (np.count_nonzero(inliers) < _MIN_TRACKS
            or np.mean(inliers) < _MIN_INLIER_FRACTION):
        return None
    dx, dy = np.median(motion[inliers], axis=0)
    return float(dx), float(dy)


def translate_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Forward-warp a boolean mask and fill uncovered pixels with False."""
    import cv2
    import numpy as np

    _validate_mask(mask)
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ValueError("Mask translation must be finite")
    height, width = mask.shape
    if abs(dx) >= width or abs(dy) >= height:
        return np.zeros_like(mask)
    matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float64)
    value = cv2.warpAffine(mask.astype(np.uint8), matrix, (width, height),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return value.astype(bool)
