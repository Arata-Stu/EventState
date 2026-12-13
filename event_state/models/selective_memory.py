"""Per-patch controller. Its inference path never receives an RGB feature."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


SUPERVISION = dict(margin=0.02, min_cosine=0.0, stability=0.95)


def cosine(a, b):
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("Expected aligned [patch, channel] features")
    return F.cosine_similarity(a.float(), b.float(), dim=-1, eps=1e-8)


def oracle_targets(current_cos, saved_cos, teacher_stability, *, margin, min_cosine, stability):
    """Read the better candidate. Only overwrite on a sustained observation."""
    read = saved_cos > current_cos
    write = (current_cos > saved_cos) & (teacher_stability >= stability)
    reliable = ((current_cos - saved_cos).abs() >= margin) & (torch.maximum(current_cos, saved_cos) > min_cosine)
    return read.float(), write.float(), reliable.float()


class MemoryController(nn.Module):
    """Predict independent read and write gates on the student's h coordinates.

    Hard writes prevent gradual erosion during long pauses. The straight-through
    derivative trains the write decision jointly with the readout and distillation.
    """

    def __init__(self, dim=384):
        super().__init__()
        self.dim = dim
        self.compress = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 32), nn.GELU())
        self.gates = nn.Sequential(nn.Linear(32 * 3 + 2, 64), nn.GELU(), nn.Linear(64, 2))

    def _logits(self, current, activity, state):
        now, old = self.compress(current), self.compress(state)
        cues = torch.stack((cosine(current, state), torch.log1p(100 * activity)), dim=-1)
        return self.gates(torch.cat((now, old, now - old, cues), dim=-1))

    def forward(self, current, activity, state=None):
        """Return readout, new memory, read gate, write gate, and gate logits."""
        if (current.ndim != 2 or current.shape[-1] != self.dim
                or activity.shape != current.shape[:1]
                or (state is not None and state.shape != current.shape)):
            raise ValueError("Misaligned memory, current features or local activity")
        if state is None:
            return current, current, torch.zeros_like(activity), torch.ones_like(activity), None
        logits = self._logits(current, activity, state)
        read, prob = logits.sigmoid().unbind(-1)
        write = (prob >= 0.5).to(prob.dtype)
        if self.training:
            write = write + (prob - prob.detach())
        memory = torch.lerp(state, current, write[:, None])
        output = torch.lerp(current, memory, read[:, None])
        return output, memory, read, write, logits

    def training_step(self, current, activity, state, teacher_tokens, project_h, *,
                      previous_teacher=None):
        """Teacher supervision only. The frozen projection still passes dLoss/dOutput."""
        current, activity = current.detach(), activity.detach()
        output, memory, read, write, logits = self(current, activity, state)
        if state is None:
            if previous_teacher is not None:
                raise ValueError("Reset both memory and teacher at each sequence boundary")
            zero = next(self.parameters()).sum() * 0
            return zero, memory, dict(read=read.mean(), write=write.mean(), distill=zero.detach(),
                                      read_bce=zero.detach(), write_bce=zero.detach(), supervised=zero.detach())
        if previous_teacher is None:
            raise ValueError("Missing previous teacher for an active memory")
        # No supervision gradients through candidates, targets or previous gate decisions.
        teacher = teacher_tokens.detach().clone()
        with torch.no_grad():
            now = cosine(project_h(current), teacher)
            saved = cosine(project_h(state.detach()), teacher)
            stability = cosine(teacher, previous_teacher)
            read_target, write_target, valid = oracle_targets(now, saved, stability, **SUPERVISION)
        # Weak or ambiguous matches still contribute to feature distillation.
        gate_bce = F.binary_cross_entropy_with_logits(
            logits, torch.stack((read_target, write_target), dim=-1), reduction="none")
        read_bce, write_bce = ((gate_bce * valid[:, None]).sum(0) / valid.sum().clamp(min=1)).unbind()
        distill = (1 - cosine(project_h(output), teacher)).mean()
        loss = distill + read_bce + write_bce
        stats = dict(read=read.mean(), write=write.mean(), distill=distill,
                     read_bce=read_bce, write_bce=write_bce, supervised=valid.mean())
        return loss, memory, {key: value.detach() for key, value in stats.items()}
