"""Sequence-fixed feature colours and a same-E1, same-input history diagnostic."""
from __future__ import annotations

import random

from event_state.evaluation.placement_feature_panels import calibration_indices


CONDITIONS = {
    "E0_z": "E0 Encoder（z蒸留）・LSTMなし／z",
    "E1_z": "E1 Encoder＋LSTM（h蒸留）・学習時のみ／z",
    "E1_h": "E1 Encoder＋LSTM（h蒸留）・学習と推論／h",
    "E1_reset": "診断 E1 Encoder＋LSTM（h蒸留）・同じhヘッド／毎窓リセット",
}
# Independently learned channels have no guaranteed alignment. Only the two h
# maps are in the same feature space. Their colours must be directly comparable.
SPACES = {"E0_z": ("E0_z",), "E1_z": ("E1_z",), "E1_h": ("E1_h", "E1_reset")}


def _fit(samples):
    import torch
    from torch.nn.functional import normalize

    values = normalize(torch.cat(samples).double(), dim=-1)
    if min(values.shape) < 3 or not torch.isfinite(values).all():
        raise ValueError("Expected finite patch samples for three PCA components")
    mean = values.mean(0)
    centered = values - mean
    variance, vectors = torch.linalg.eigh(centered.T @ centered)
    axes = vectors[:, -3:].flip(1)
    axes *= axes[axes.abs().argmax(0), torch.arange(3)].sign()
    bounds = torch.quantile(centered @ axes, values.new_tensor([.01, .99]), dim=0)
    variance = variance.clamp_min(0)
    return dict(mean=mean.tolist(), axes=axes.tolist(), bounds=bounds.tolist(),
                explained_fraction=(variance[-3:].flip(0) / variance.sum().clamp_min(1e-30)).tolist())


def calibrate(frames, count):
    """Replay in order, saving a bounded sample of matching patches on CPU."""
    wanted = set(calibration_indices(count))
    samples = {key: [] for key in SPACES}
    sampled = []
    seen = 0
    for i, _, maps, _ in frames:
        if i != seen:
            raise ValueError("Calibration frames must start at zero and stay in order")
        seen += 1
        if i not in wanted:
            continue
        grid = maps["E0_z"].shape[:2]
        n = grid[0] * grid[1]
        indices = sorted(random.Random(i).sample(range(n), min(64, n)))
        sampled.append(dict(frame=i, patches=indices))
        for space, keys in SPACES.items():
            for key in keys:
                if maps[key].ndim != 3 or maps[key].shape[:2] != grid:
                    raise ValueError("Readout patch grids differ")
                samples[space].append(maps[key].flatten(0, 1)[indices].detach().float().cpu())
    if seen != count:
        raise ValueError("Incomplete calibration timeline")
    return dict(sampling=sampled, normalization="per-patch L2", percentiles=[1, 99],
                spaces={key: dict(readouts=list(SPACES[key]), **_fit(data)) for key, data in samples.items()})


class ReadoutProjection:
    def __init__(self, calibration, device):
        import torch

        self.transforms = {}
        for name, keys in SPACES.items():
            space = calibration["spaces"][name]
            if space["readouts"] != list(keys):
                raise ValueError(f"Unexpected readouts for {name}")
            mean, axes, bounds = (torch.tensor(space[k], device=device, dtype=torch.float32)
                                  for k in ("mean", "axes", "bounds"))
            self.transforms[name] = axes, mean @ axes + bounds[0], bounds[1] - bounds[0]

    def render(self, maps):
        import torch
        from torch.nn.functional import normalize

        unit = {key: normalize(maps[key].float(), dim=-1) for key in CONDITIONS}
        # Evaluate history in the original channel space, before PCA or clipping.
        keep, reset = unit["E1_h"], unit["E1_reset"]
        distance = (1 - (keep * reset).sum(-1)).clamp(0, 2)
        colors = []
        for space, keys in SPACES.items():
            axes, shift, span = self.transforms[space]
            for key in keys:
                rgb = (unit[key] @ axes - shift) / span.clamp_min(1e-8)
                colors.append(torch.where(span > 1e-8, rgb, 0.5))
        stack = torch.stack(colors)
        if not torch.isfinite(stack).all() or not torch.isfinite(distance).all():
            raise ValueError("Nonfinite feature map")
        pixels = (255 * stack.clamp(0, 1)).round().to(torch.uint8).cpu().numpy()
        return dict(zip(CONDITIONS, pixels)), distance.cpu().numpy()
