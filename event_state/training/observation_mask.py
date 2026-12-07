"""Student-only local missing observations after an event-bearing prefix.

Configuration validation deliberately has no tensor-library dependency. The
masking operation imports torch only when called by the training engine.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


PATCH_SIZE = 16


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def observation_mask_options(config: Any, *, sequence_length: int | None = None) -> dict[str, Any]:
    """Read the independent observation-mask recipe and check its geometry."""

    enabled = _value(config, "enabled", False)
    if type(enabled) is not bool:
        raise ValueError("training.observation_mask.enabled must be bool")
    options = dict(enabled=enabled)
    for name, default in (("probability", 0.5), ("patch_fraction", 0.25)):
        value = _value(config, name, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"training.observation_mask.{name} must be finite and in (0,1]")
        options[name] = float(value)
    for name, default in (("suffix_windows", 4), ("recovery_windows", 1),
                          ("min_prefix_windows", 2), ("min_active_pixels", 1),
                          ("min_active_frames", 1)):
        value = _value(config, name, default)
        if type(value) is not int or value < 1:
            raise ValueError(f"training.observation_mask.{name} must be a positive integer")
        options[name] = value
    if options["min_prefix_windows"] < 2:
        raise ValueError("training.observation_mask.min_prefix_windows must be at least 2")
    if options["min_active_pixels"] > PATCH_SIZE ** 2:
        raise ValueError("training.observation_mask.min_active_pixels cannot exceed 256")
    if enabled and sequence_length is not None:
        prefix = sequence_length - options["suffix_windows"] - options["recovery_windows"]
        if prefix < options["min_prefix_windows"]:
            raise ValueError("Observation prefix, missing suffix and recovery do not fit the clip")
        if options["min_active_frames"] > prefix:
            raise ValueError("Observation-mask evidence frames exceed the available prefix")
    return options


def validate_observation_mask_config(config: Any) -> None:
    """Restrict this experiment to GEP RGB h distillation with equal token weights."""

    training, dataset = _value(config, "training"), _value(config, "dataset")
    options = observation_mask_options(
        _value(training, "observation_mask", {}),
        sequence_length=int(_value(dataset, "sequence_length")),
    )
    if not options["enabled"]:
        return
    representation = _value(dataset, "representation")
    loss, model, teacher = _value(config, "loss"), _value(config, "model"), _value(config, "teacher")
    if (_value(dataset, "name") not in {"dsec", "m3ed"}
            or _value(representation, "type", "gep_rgb") != "gep_rgb"):
        raise ValueError("Observation mask requires DSEC or M3ED with gep_rgb")
    if (int(_value(_value(model, "event_encoder"), "in_channels")) != 3
            or int(_value(teacher, "patch_size", PATCH_SIZE)) != PATCH_SIZE
            or any(int(_value(dataset, name)) % PATCH_SIZE for name in ("input_height", "input_width"))):
        raise ValueError("Observation mask requires RGB GEP and a patch16-aligned input")
    if (not bool(_value(_value(loss, "h_distill"), "enabled", False))
            or _value(_value(loss, "z_objective"), "type", "none") != "none"
            or _value(loss, "kind", "dense") not in {"dense", "cosine_relation"}):
        raise ValueError("Observation mask requires RGB h distillation and no z objective")
    if _value(teacher, "type") == "vjepa2_1_vit_base_384":
        raise ValueError("Observation mask requires the image RGB distillation teacher")
    if bool(_value(dataset, "activity_mask", False)):
        raise ValueError("Observation mask cannot be combined with dataset.activity_mask")
    if bool(_value(_value(training, "event_dropout", {}), "enabled", False)):
        raise ValueError("Observation mask cannot be combined with training.event_dropout")
    means, stds = _value(representation, "normalize_mean"), _value(representation, "normalize_std")
    if (means is None or stds is None or len(means) != 3 or len(stds) != 3
            or any(not math.isfinite(float(value)) for value in (*means, *stds))
            or any(float(value) <= 0 for value in stds)):
        raise ValueError("Observation mask requires finite RGB normalization and positive std")


def apply_observation_mask(
    events: Tensor,
    *,
    config: Any,
    normalize_mean: Sequence[float],
    normalize_std: Sequence[float],
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Hide eligible patches in a suffix, leaving prefix and recovery untouched.

    ``patch_fraction`` targets a fraction of the entire spatial grid, capped by
    the number of eligible patches. Eligibility means colored GEP pixels in
    the prefix; it does not assert that the same object was observed. Losses
    and recurrent state updates are intentionally unaffected by this helper.
    """

    import torch

    from .event_dropout import empty_event_input

    if not isinstance(events, torch.Tensor) or events.ndim != 5 or not events.is_floating_point():
        raise ValueError("Observation-mask events must be floating [B,T,3,H,W]")
    batch, windows, channels, height, width = events.shape
    if min(batch, windows, height, width) < 1 or channels != 3 or height % PATCH_SIZE or width % PATCH_SIZE:
        raise ValueError("Observation mask requires nonempty RGB inputs aligned to patch16")
    options = observation_mask_options(config, sequence_length=int(windows))
    patch_h, patch_w = height // PATCH_SIZE, width // PATCH_SIZE
    patch_mask = torch.zeros((batch, windows, patch_h, patch_w), dtype=torch.bool, device=events.device)
    if not options["enabled"]:
        return events, patch_mask, {}
    if (len(normalize_mean) != 3 or len(normalize_std) != 3
            or any(not math.isfinite(float(value)) for value in (*normalize_mean, *normalize_std))
            or any(float(value) <= 0 for value in normalize_std)):
        raise ValueError("Observation mask requires finite RGB normalization and positive std")
    # Build white with the same float32 normalization as the dataset, before
    # casting to a possible lower-precision input dtype.
    empty = empty_event_input(events.float(), representation_type="gep_rgb",
                              normalize_mean=normalize_mean, normalize_std=normalize_std).to(events.dtype)
    stop = windows - options["recovery_windows"]
    start = stop - options["suffix_windows"]
    with torch.no_grad():
        std = events.new_tensor(list(normalize_std), dtype=torch.float32).view(1, 1, channels, 1, 1)
        raw_difference = (events[:, :start].detach().float() - empty.float()).abs() * std
        active_pixels = raw_difference.amax(dim=2) > (0.5 / 255.0)
        pixels_per_patch = active_pixels.reshape(
            batch, start, patch_h, PATCH_SIZE, patch_w, PATCH_SIZE,
        ).sum(dim=(3, 5))
        active_frames = (pixels_per_patch >= options["min_active_pixels"]).sum(dim=1)
        eligible = active_frames >= options["min_active_frames"]
        spatial_mask = torch.zeros_like(eligible)
        selected_clips = torch.rand(batch, device=events.device) < options["probability"]
        target_count = math.ceil(options["patch_fraction"] * patch_h * patch_w)
        for index in range(batch):
            if not bool(selected_clips[index]):
                continue
            indices = eligible[index].flatten().nonzero(as_tuple=False).flatten()
            count = min(target_count, indices.numel())
            if count:
                chosen = indices[torch.randperm(indices.numel(), device=events.device)[:count]]
                spatial_mask[index].view(-1)[chosen] = True
        patch_mask[:, start:stop] = spatial_mask[:, None]
        metrics = {
            "observation_mask_target_fraction": events.new_tensor(options["patch_fraction"]),
            "observation_mask_actual_fraction": spatial_mask.float().mean(),
            "observation_mask_eligible_fraction": eligible.float().mean(),
            "observation_mask_fraction": patch_mask.float().mean(),
            "observation_mask_applied_clip_fraction": spatial_mask.flatten(1).any(dim=1).float().mean(),
            "observation_mask_eligible_clip_fraction": eligible.flatten(1).any(dim=1).float().mean(),
        }
    pixel_mask = patch_mask.repeat_interleave(PATCH_SIZE, dim=-2).repeat_interleave(PATCH_SIZE, dim=-1)
    return torch.where(pixel_mask[:, :, None], empty, events), patch_mask, metrics


__all__ = ["apply_observation_mask", "observation_mask_options", "validate_observation_mask_config"]
