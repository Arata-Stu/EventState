"""Temporary ViT activation checkpointing for the sequence resource probe.

This changes only how ViT block activations are saved.  It does not wrap modules,
alter checkpoint keys, detach recurrent state, or change model train/eval modes.
Use the context around both forward and backward whenever possible.  A backward
after context exit also works because each checkpoint owns its original bound
forward, rather than looking up the temporarily replaced method again.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from typing import Any, Iterator


_MARKER = "_eventstate_sequence_memory_checkpoint"
_MISSING = object()


def _wrapped_forward(original: Any, checkpoint: Any, grad_enabled: Any) -> Any:
    # The factory binds a different original method for every block.  Calling a
    # block's current forward during recomputation would recurse or use a later
    # loop iteration after the temporary patch has been restored.
    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if not grad_enabled():
            return original(*args, **kwargs)
        return checkpoint(
            original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs
        )

    setattr(forward, _MARKER, True)
    return forward


@contextmanager
def vit_activation_checkpoint(model: Any, *, enabled: bool = True) -> Iterator[dict[str, Any]]:
    """Checkpoint ``model.event_encoder.backbone.blocks`` without new modules.

    Non-reentrant checkpointing preserves PyTorch's forward autocast context and
    the CPU/input-device RNG state during recomputation.  Tensor inputs must not
    be moved to a new device inside a block.  This context temporarily mutates
    block forward methods, so the same model must not be used concurrently from
    another thread.  Nested enabled contexts for the same blocks are rejected.

    ``enabled=False`` is a true no-op, requiring neither Torch nor a backbone.
    LSTM training mode, temporal state, and any detach policy are untouched.
    """
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be a boolean")
    metadata = dict(enabled=enabled, block_count=0, use_reentrant=False,
                    preserve_rng_state=True, scope="ViT blocks only")
    if not enabled:
        yield metadata
        return

    try:
        blocks = tuple(model.event_encoder.backbone.blocks)
    except (AttributeError, TypeError) as exc:
        raise ValueError("Expected model.event_encoder.backbone.blocks") from exc
    if not blocks or len({id(block) for block in blocks}) != len(blocks):
        raise ValueError("ViT blocks must be nonempty and distinct")
    originals = []
    for block in blocks:
        original = getattr(block, "forward", None)
        if not callable(original):
            raise ValueError("Every ViT block must have a callable forward")
        if getattr(original, _MARKER, False):
            raise RuntimeError("ViT activation checkpointing is already enabled")
        originals.append((block, block.__dict__.get("forward", _MISSING), original))

    # Lazy imports keep the disabled path independent of Torch.  The numerical
    # tests exercise the installed server version, not a local Mac dependency.
    import torch
    from torch.utils.checkpoint import checkpoint

    changed = []
    try:
        for block, saved, original in originals:
            block.forward = _wrapped_forward(original, checkpoint, torch.is_grad_enabled)
            changed.append((block, saved))
        metadata["block_count"] = len(blocks)
        yield metadata
    finally:
        for block, saved in reversed(changed):
            if saved is _MISSING:
                delattr(block, "forward")
            else:
                block.forward = saved


__all__ = ["vit_activation_checkpoint"]
