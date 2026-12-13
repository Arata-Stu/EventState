"""RGB supervision for the event-only Stage 1 read/write controller."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from event_state.models.selective_memory import oracle_targets


def memory_gate_loss(
    outputs: Mapping[str, Tensor],
    teacher: Tensor,
    project: Callable[[Tensor], Tensor],
    *,
    read_weight: float,
    write_weight: float,
    margin: float,
    min_cosine: float,
    stability: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compare the current candidate and pre-write memory in teacher space.

    The projector is learned by distilling y. Its current weights provide
    detached decisions for the auxiliary loss. Keep RGB out of stream state:
    t=0 has no in-clip predecessor, even on a continuing stream. All positions
    (including t=0) still receive the main feature distillation loss.
    """
    logits = outputs["memory_logits"][:, 1:].float()
    with torch.no_grad():
        target = teacher[:, 1:].float()
        current = project(outputs["memory_candidate"][:, 1:].float())
        previous = project(outputs["memory_previous"][:, 1:].float())
        read_target, write_target, valid = oracle_targets(
            F.cosine_similarity(current, target, dim=-1),
            F.cosine_similarity(previous, target, dim=-1),
            F.cosine_similarity(teacher[:, :-1].float(), target, dim=-1),
            margin=margin, min_cosine=min_cosine, stability=stability,
        )
        labels = torch.stack((read_target, write_target), dim=-1)

    # Empty or ambiguous clips contribute a differentiable zero, with no CPU sync.
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    support = valid.sum()
    read_bce, write_bce = (
        (bce * valid.unsqueeze(-1)).sum(dim=(0, 1, 2)) / support.clamp_min(1)
    ).unbind()
    loss = read_weight * read_bce + write_weight * write_bce
    read = outputs["memory_read"].detach().float()
    write = outputs["memory_write"].detach().float()
    return loss, {
        "memory_gate_loss": loss.detach(),
        "memory_read_bce": read_bce.detach(),
        "memory_write_bce": write_bce.detach(),
        "memory_supervised_fraction": support / max(1, valid.numel()),
        "memory_read": read.mean(),
        "memory_write": write.mean(),
        "memory_past_weight": (read * (1 - write)).mean(),
    }
