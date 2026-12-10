"""Matched native and activity-gated inference with one saved residual model."""
from __future__ import annotations

import math

from event_state.evaluation.sequence_retention_backend import SequenceRetentionBackend


CONDITION = "E1_b12_skip_seq32"
CONDITION_LABEL = "E1 Encoder＋LSTM（h蒸留）・12層後スキップ・T32"
POLICIES = ("continuous", "local_activity_gate")
DEFAULT_HALF_OCCUPANCY = 0.01
DEFAULT_RADIUS = 1


def validate_gate(half_occupancy, radius):
    if not math.isfinite(half_occupancy) or not 0 < half_occupancy <= 1:
        raise ValueError("Half-update occupancy must be in (0,1]")
    if type(radius) is not int or radius < 0:
        raise ValueError("Neighborhood radius must be a nonnegative patch count")


def local_retention(events, patch_size, *, half_occupancy, radius):
    """GEP active-pixel occupancy on the model crop, in row-major patch order."""
    import torch
    from torch.nn import functional as F
    from event_state.models.tokens import patch_grid

    validate_gate(half_occupancy, radius)
    if events.ndim != 3 or events.shape[0] != 3:
        raise ValueError("Expected unnormalized white-background GEP [3,H,W]")
    grid = patch_grid(events.shape[-2:], patch_size)
    radius = min(radius, max(grid) - 1)
    # GEP's green channel is 1 minus the winning normalized polarity count.
    # Occupancy measures represented active pixels, not individual raw events.
    active = (events[1] < 1).float()[None, None]
    occupancy = F.avg_pool2d(active, patch_size)
    if radius:
        occupancy = F.avg_pool2d(occupancy, 2 * radius + 1, stride=1,
                                 padding=radius, count_include_pad=False)
    retain = torch.exp2(-occupancy.double() / half_occupancy).float().reshape(1, -1)
    return retain, grid


class SequenceActivityGateBackend(SequenceRetentionBackend):
    """Share the current final ViT tokens and h head between both policies."""

    def __init__(self, *args, half_occupancy, radius, **kwargs):
        validate_gate(half_occupancy, radius)
        super().__init__(*args, **kwargs)
        temporal = self.model.temporal_model
        if (self.condition != CONDITION or temporal.after_blocks != (12,)
                or len(temporal.stages) != 1 or temporal.skip_scale is None
                or temporal.skip_scale.numel() != 1):
            raise ValueError("Activity-gate replay requires the T32 final residual checkpoint")
        self.half_occupancy, self.radius = half_occupancy, radius
        self.identity.update(state_policy=list(POLICIES),
            h_execution="native final residual h versus gated h/c, same ViT z, alpha and h head",
            z_execution="shared native pre-residual ViT tokens; no separate z prediction",
            gate=dict(half_occupancy=half_occupancy, radius_patches=radius,
                      signal="local active-pixel occupancy from cropped unnormalized GEP",
                      retention="2 ** (-occupancy / half_occupancy)"))

    def reset(self):
        super().reset()
        self.gated_state = None

    def fork_without_history(self):
        branch = super().fork_without_history()
        branch.gated_state = None
        return branch

    def close(self):
        self.gated_state = None
        super().close()

    def step(self, frame, predict=True):
        value, position = self._frame_input(frame)
        patch_size = int(self.model.event_encoder.patch_size)
        with self._torch.inference_mode():
            retain, grid = local_retention(frame["events"][:, 4:356], patch_size,
                                           half_occupancy=self.half_occupancy, radius=self.radius)
            outputs = self.model(value[:, None], state=self.state)
            z = outputs["z"][:, 0]
            temporal = self.model.temporal_model
            recurrent, gated_state = temporal.stages[0].forward_gated_step(
                z, self.gated_state, retention=retain.to(self.device))
            gated_h = z + temporal.skip_scale.reshape(()) * recurrent
            self.state, self.gated_state = outputs["state"], gated_state
            self._sequence, self._timestamp, self._frame_index = position
            if not predict:
                return None
            return dict(predictions={
                POLICIES[0]: self._prediction(outputs["h"][0, 0], "h", grid),
                POLICIES[1]: self._prediction(gated_h[0], "h", grid),
            }, mean_retention=float(retain.mean()),
                inactive_patch_fraction=float((retain == 1).float().mean()))
