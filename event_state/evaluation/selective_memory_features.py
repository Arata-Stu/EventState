"""One teacher PCA basis for all projected Stage 1 readouts in a sequence."""
from __future__ import annotations

from .m3ed_readout_features import _fit
from .sequence_memory import patch_weights

GRID = (22, 40)
PATCH = 16
TOKENS = (GRID[0] * GRID[1], 384)
MEMORY = ("M1", "M2")
READOUTS = ("E0", "E1", *MEMORY, "M1_pre", "M2_pre")


def stats_keys(roi=None):
    keys = tuple(f"{key}_cos" for key in READOUTS) + tuple(
        f"{key}_{metric}" for metric in ("delta", "past", "write") for key in MEMORY
    )
    return keys if roi is None else keys + tuple("roi_" + key for key in keys)


def fit_teacher(samples):
    """Use only the selected RGB teacher frames. Store enough to replay the exact colours."""
    if not samples or any(x.shape != TOKENS or not x.is_floating_point() for x in samples):
        raise ValueError("Expected teacher frames of shape [880,384]")
    cpu = [x.detach().float().cpu() for x in samples]
    if any((x == 0).all(dim=-1).any() for x in cpu):
        raise ValueError("A teacher patch has zero norm")
    return dict(source="teacher", frame_count=len(cpu), grid=list(GRID),
                normalization="per-patch L2", percentiles=[1, 99], **_fit(cpu))


def _stack(maps, names, shape):
    import torch

    if set(maps) != set(names) or any(x.shape != shape for x in maps.values()):
        raise ValueError(f"Expected {names} on the same grid, each with shape {shape}")
    return torch.stack([maps[key].detach().float() for key in names])


class FeatureProjection:
    def __init__(self, fit, device):
        import torch

        mean, axes, bounds = (torch.tensor(fit[key], dtype=torch.float32, device=device)
                              for key in ("mean", "axes", "bounds"))
        if (fit["source"] != "teacher" or fit["grid"] != list(GRID)
                or mean.shape != (384,) or axes.shape != (384, 3) or bounds.shape != (2, 3)
                or not all(torch.isfinite(x).all() for x in (mean, axes, bounds))
                or (bounds[1] < bounds[0]).any()):
            raise ValueError("Invalid teacher PCA for M3ED")
        self.axes = axes
        self.shift = mean @ axes + bounds[0]
        self.span = bounds[1] - bounds[0]

    def render(self, teacher, projected, past, write, roi=None):
        """Compute cosine in 384D and visualize changes with fixed colours in 3D."""
        import torch
        from torch.nn.functional import normalize

        if "teacher" in projected:
            raise ValueError("Teacher must be provided separately from student readouts")
        names = ("teacher", *READOUTS)
        unit = normalize(_stack({"teacher": teacher, **projected}, names, TOKENS), dim=-1)
        # Compare both candidates with the very same teacher at this timestamp.
        cosine = (unit[1:] * unit[:1]).sum(-1).clamp(-1, 1)
        by_name = dict(zip(READOUTS, cosine.unbind(), strict=True))
        delta = torch.stack([by_name[key] - by_name[key + "_pre"] for key in MEMORY])
        past = _stack(past, MEMORY, TOKENS[:1])
        write = _stack(write, MEMORY, TOKENS[:1])
        maps = torch.cat((cosine, delta, past, write)).cpu()
        _, delta, past, write = maps.split((len(READOUTS), 2, 2, 2))
        if (not torch.isfinite(maps).all() or (past < 0).any() or (past > 1).any()
                or not ((write == 0) | (write == 1)).all()):
            raise ValueError("Invalid cosine or gate map")

        rgb = (unit @ self.axes - self.shift) / self.span.clamp_min(1e-8)
        rgb = torch.where(self.span > 1e-8, rgb, 0.5)
        if not (torch.isfinite(rgb).all() & unit[0].any(dim=-1).all()):
            raise ValueError("Nonfinite PCA colours or empty teacher patch")
        pixels = (rgb.clamp(0, 1) * 255).round().byte().reshape(len(names), *GRID, 3).cpu().numpy()

        maps = maps.double()
        values = maps.mean(dim=1).tolist()
        if roi is not None:
            x0, y0, x1, y1 = roi
            if not (0 <= x0 < x1 <= GRID[1] * PATCH and 0 <= y0 < y1 <= GRID[0] * PATCH):
                raise ValueError("ROI must lie within the aligned 640x352 crop")
            weights = patch_weights(roi, GRID, PATCH, "cpu").double()
            values.extend(((maps @ weights) / weights.sum()).tolist())
        stats = dict(zip(stats_keys(roi), values, strict=True))
        display = dict(colors=dict(zip(names, pixels, strict=True)),
                       cosine={key: stats[key + "_cos"] for key in READOUTS})
        for metric, pair in (("past", past), ("write", write), ("delta", delta)):
            display[metric] = dict(zip(MEMORY, pair.view(len(MEMORY), *GRID).numpy(), strict=True))
        return display, stats
