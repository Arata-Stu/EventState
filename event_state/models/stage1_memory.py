"""Differentiable, event-only selective memory for Stage 1 and inference."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .selective_memory import MemoryController
from .tokens import patch_grid


class Stage1Memory(nn.Module):
    """Run D5 gates on each patch over time, retaining gradients through writes.

    The candidate can be the encoder token or the continuous LSTM readout.
    Only the trainer uses RGB features, to supervise the returned logits and y.
    """

    def __init__(
        self,
        dim: int = 384,
        patch_size: int = 16,
        normalize_mean: Sequence[float] = (0., 0., 0.),
        normalize_std: Sequence[float] = (1., 1., 1.),
    ) -> None:
        super().__init__()
        if dim <= 0 or patch_size <= 0:
            raise ValueError("Memory requires positive feature and patch sizes")
        if (len(normalize_mean) != 3 or len(normalize_std) != 3
                or any(not math.isfinite(v) for v in (*normalize_mean, *normalize_std))
                or any(v <= 0 for v in normalize_std)):
            raise ValueError("Memory requires finite GEP normalization and positive std")
        self.dim = dim
        self.patch_size = patch_size
        self.controller = MemoryController(dim)
        # Match the dataset's float32 arithmetic before any AMP conversion.
        mean, std = torch.tensor([normalize_mean[1], normalize_std[1]], dtype=torch.float32)
        self.register_buffer("_green_white", (1. - mean) / std, persistent=False)

    def patch_activity(self, events: Tensor) -> Tensor:
        """Fraction of nonwhite GEP pixels, in the encoder's patch order."""
        if events.ndim != 5 or events.shape[2] != 3 or not events.is_floating_point():
            raise ValueError("Memory expects normalized GEP [B,T,3,H,W]")
        patch_grid(events.shape[-2:], self.patch_size)
        # Either red or blue events lower green. Pool only spatial dimensions.
        active = events[:, :, 1] < self._green_white.to(dtype=events.dtype)
        return F.avg_pool2d(active.float(), self.patch_size).flatten(2)

    def forward(
        self,
        candidate: Tensor,
        events: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[dict[str, Tensor], tuple[Tensor, Tensor]]:
        if candidate.ndim != 4 or candidate.shape[-1] != self.dim:
            raise ValueError("Memory candidates must be [B,T,N,dim]")
        batch, time, patches, dim = candidate.shape
        activity = self.patch_activity(events)
        if activity.shape != candidate.shape[:3] or time == 0:
            raise ValueError("Memory candidates and GEP patches must align")
        count = batch * patches
        # Match the trainer's LSTM state layout. A zero-padded state in a
        # joined Stream + Random batch must cold-start only the missing rows.
        if state is None:
            saved = candidate.new_zeros((count, dim), dtype=torch.float32)
            valid = torch.zeros((count, 1), dtype=torch.bool, device=candidate.device)
        else:
            features, flags = state
            if (features.shape != (1, count, dim) or flags.shape != (1, count, 1)
                    or flags.dtype != torch.bool):
                raise ValueError("Misaligned selective memory state")
            saved, valid = features[0].float(), flags[0]

        outputs, previous, reads, writes, logits = [], [], [], [], []
        # Preserve D5's FP32 controller, hard write threshold and straight-through
        # gradients under mixed precision. Do not detach the encoder or live state.
        with torch.autocast(device_type=candidate.device.type, enabled=False):
            sequence = zip(candidate.unbind(1), activity.unbind(1), strict=True)
            for t, (frame, occupancy) in enumerate(sequence):
                current = frame.reshape(count, dim).float()
                previous.append(saved.detach())  # For the trainer's oracle targets only.
                y, saved, read, write, scores = self.controller(
                    current, occupancy.reshape(count), saved
                )
                if t == 0:
                    y = torch.where(valid, y, current)
                    saved = torch.where(valid, saved, current)
                    read = torch.where(valid[:, 0], read, 0.)
                    write = torch.where(valid[:, 0], write, 1.)
                outputs.append(y)
                reads.append(read)
                writes.append(write)
                logits.append(scores)

        def stack(values: list[Tensor]) -> Tensor:
            return torch.stack([v.unflatten(0, (batch, patches)) for v in values], dim=1)

        diagnostics = dict(
            y=stack(outputs),
            memory_candidate=candidate,
            memory_previous=stack(previous),
            memory_read=stack(reads),
            memory_write=stack(writes),
            memory_logits=stack(logits),
        )
        return diagnostics, (saved.unsqueeze(0), torch.ones_like(valid).unsqueeze(0))
