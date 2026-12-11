"""One event-observed car with matched fixed and flow-propagated mask policies."""
from __future__ import annotations

from event_state.evaluation.sequence_retention_metrics import CAR_CLASS, NUM_CLASSES


MASK_POLICIES = ("z", "z_fixed_mask", "z_flow_mask")
TRACKING_PARAMETERS = dict(
    seed_region_xyxy=[0.25, 0.45, 0.75, 0.95],
    seed_anchor_xy=[0.50, 0.75],
    min_component_pixels=32,
    boundary_radius_pixels=3,
    min_boundary_event_pixels=8,
    min_boundary_event_fraction=0.025,
    min_observation_iou=0.20,
    max_observation_area_ratio=2.2,
    min_visible_fraction_for_flow=0.25,
)


class SequenceMaskTracker:
    """Keep one car from event-derived labels without using reference images or labels."""

    def __init__(self):
        self._initial_mask = None
        self._masks = dict.fromkeys(MASK_POLICIES[1:])
        self._flow_anchor = None
        self._flow_remainder = (0.0, 0.0)
        self._flow_observed_area = 0
        self._shape = None

    @property
    def initial_mask(self):
        """Read-only view of the shared initial observation, when available."""
        return None if self._initial_mask is None else self._initial_mask.view()

    def mask_for(self, policy):
        """Read-only view of the current saved mask for one propagation policy."""
        mask = self._masks[policy]
        return None if mask is None else mask.view()

    @staticmethod
    def _observations(z_labels, event_image):
        import cv2
        import numpy as np

        parameters = TRACKING_PARAMETERS
        radius = parameters["boundary_radius_pixels"]
        kernel_size = (2 * radius + 1,) * 2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        count, components, stats, centroids = cv2.connectedComponentsWithStats(
            (z_labels == CAR_CLASS).astype(np.uint8), connectivity=8)
        observations = []
        for index in range(1, count):
            area = stats[index, cv2.CC_STAT_AREA]
            if area < parameters["min_component_pixels"]:
                continue
            x, y, width, height, _ = (int(v) for v in stats[index])
            # Compute the contour band within a padded component bounding box.
            x0, y0 = max(0, x - radius), max(0, y - radius)
            x1 = min(z_labels.shape[1], x + width + radius)
            y1 = min(z_labels.shape[0], y + height + radius)
            bounds = np.s_[y0:y1, x0:x1]
            local = (components[bounds] == index).astype(np.uint8)
            boundary = cv2.morphologyEx(local, cv2.MORPH_GRADIENT, kernel) != 0
            event_pixels = np.count_nonzero(boundary & (event_image[bounds] > 0))
            if (event_pixels < parameters["min_boundary_event_pixels"]
                    or event_pixels < parameters["min_boundary_event_fraction"] * np.count_nonzero(boundary)):
                continue
            mask = components == index
            mask.setflags(write=False)
            center = (centroids[index, 0] / z_labels.shape[1], centroids[index, 1] / z_labels.shape[0])
            observations.append((mask, int(area), center))
        return observations

    @staticmethod
    def _seed(observations):
        x0, y0, x1, y1 = TRACKING_PARAMETERS["seed_region_xyxy"]
        ax, ay = TRACKING_PARAMETERS["seed_anchor_xy"]
        candidates = [(mask, area, (x - ax) ** 2 + (y - ay) ** 2)
                      for mask, area, (x, y) in observations if x0 <= x <= x1 and y0 <= y <= y1]
        return min(candidates, key=lambda candidate: (candidate[2], -candidate[1]))[0] if candidates else None

    @staticmethod
    def _match(observations, reference):
        import numpy as np

        ref_area = np.count_nonzero(reference)
        max_ratio = TRACKING_PARAMETERS["max_observation_area_ratio"]
        candidates = []
        for mask, area, _ in observations:
            if not ref_area / max_ratio <= area <= ref_area * max_ratio:
                continue
            overlap = np.count_nonzero(mask & reference)
            iou = overlap / (area + ref_area - overlap)
            if iou >= TRACKING_PARAMETERS["min_observation_iou"]:
                candidates.append((mask, iou))
        return max(candidates, key=lambda candidate: candidate[1])[0] if candidates else None

    def _advance_flow(self, observations, event_image):
        import numpy as np
        from event_state.evaluation.sequence_mask_flow import estimate_mask_translation, translate_mask

        policy = "z_flow_mask"
        previous = self._masks[policy]
        if previous is None:
            return "inactive", None, False
        displacement = estimate_mask_translation(self._flow_anchor, event_image, previous)
        proposed = previous
        warped = False
        if displacement is not None:
            dx = displacement[0] + self._flow_remainder[0]
            dy = displacement[1] + self._flow_remainder[1]
            ix, iy = round(dx), round(dy)
            self._flow_remainder = (dx - ix, dy - iy)
            self._flow_anchor = event_image.copy()
            warped = bool(ix or iy)
            if warped:
                proposed = translate_mask(previous, ix, iy)
            if warped and np.count_nonzero(proposed) < TRACKING_PARAMETERS["min_visible_fraction_for_flow"] * self._flow_observed_area:
                # A measured translation can move the track out of view. A
                # missing measurement alone leaves the saved mask in place.
                self._masks[policy], self._flow_anchor = None, None
                self._flow_remainder, self._flow_observed_area = (0.0, 0.0), 0
                return "exited", displacement, True
        observed = self._match(observations, proposed)
        if observed is not None:
            self._masks[policy], self._flow_anchor = observed, event_image.copy()
            self._flow_remainder = (0.0, 0.0)
            self._flow_observed_area = np.count_nonzero(observed)
            return "refreshed", displacement, warped
        if warped:
            proposed.setflags(write=False)
            self._masks[policy] = proposed
            return "warped", displacement, True
        return "held", displacement, False

    def step(self, z_labels, event_image):
        import numpy as np

        if (not isinstance(z_labels, np.ndarray) or z_labels.ndim != 2 or not z_labels.size
                or z_labels.dtype != np.uint8 or np.any(z_labels >= NUM_CLASSES)
                or not isinstance(event_image, np.ndarray) or event_image.dtype != np.uint8
                or event_image.shape != z_labels.shape):
            raise ValueError("Expected aligned two-dimensional uint8 Semantic labels and event activity")
        if self._shape is not None and self._shape != z_labels.shape:
            raise ValueError("Image geometry changed within a mask track")
        self._shape = z_labels.shape

        observations = self._observations(z_labels, event_image)
        fixed_policy, flow_policy = MASK_POLICIES[1:]
        seeded, displacement, flow_applied = False, None, False
        if self._initial_mask is None:
            seed = self._seed(observations)
            seeded = seed is not None
            fixed_action = flow_action = "seeded" if seeded else "uninitialized"
            if seeded:
                self._initial_mask = self._masks[fixed_policy] = self._masks[flow_policy] = seed
                self._flow_anchor = event_image.copy()
                self._flow_observed_area = np.count_nonzero(seed)
        else:
            observed = self._match(observations, self._masks[fixed_policy])
            fixed_action = "refreshed" if observed is not None else "held"
            if observed is not None:
                self._masks[fixed_policy] = observed
            flow_action, displacement, flow_applied = self._advance_flow(observations, event_image)

        predictions = {"z": z_labels}
        areas = {}
        for key, mask in self._masks.items():
            result = z_labels.copy()
            if mask is not None:
                result[mask] = CAR_CLASS
            predictions[key] = result
            areas[key] = int(np.count_nonzero(mask)) if mask is not None else 0
        return dict(predictions=predictions, diagnostics=dict(seeded=seeded,
            fixed_action=fixed_action, flow_action=flow_action,
            fixed_pixels=areas[fixed_policy], flow_pixels=areas[flow_policy],
            flow_dx=float(displacement[0]) if displacement is not None else None,
            flow_dy=float(displacement[1]) if displacement is not None else None,
            flow_measured=displacement is not None, flow_applied=flow_applied))
