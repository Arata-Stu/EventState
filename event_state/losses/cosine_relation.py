"""Existing token alignment plus independently ablated ScaleEvent structure terms."""

import math

import torch
from torch import Tensor

from .distillation import DistillationLoss, _validate_pair
from .scale_event import relation_components


class CosineRelationDistillationLoss(DistillationLoss):
    """Keep cosine/normalized MSE alignment and add spatial structure per frame.

    Diagnostic gradients are with respect to the projected prediction features,
    before any loss scaler or optimizer operations. They are detached metrics.
    """

    def __init__(self, cosine_weight: float = 1.0, mse_weight: float = 1.0,
                 *, intra_weight: float = 0.0, cross_weight: float = 0.0,
                 row_chunk_size: int = 128, gradient_diagnostics: bool = False) -> None:
        weights = (cosine_weight, mse_weight, intra_weight, cross_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Cosine relation weights must be finite and non-negative")
        if type(row_chunk_size) is not int or row_chunk_size <= 0:
            raise ValueError("gram_row_chunk_size must be a positive integer")
        if type(gradient_diagnostics) is not bool:
            raise ValueError("relation_gradient_diagnostics must be boolean")
        super().__init__(cosine_weight=cosine_weight, mse_weight=mse_weight)
        self.intra_weight = float(intra_weight)
        self.cross_weight = float(cross_weight)
        self.row_chunk_size = row_chunk_size
        self.gradient_diagnostics = gradient_diagnostics

    def components(self, prediction: Tensor, target: Tensor,
                   mask: Tensor | None = None) -> dict[str, Tensor]:
        _validate_pair(prediction, target)
        if mask is not None:
            raise ValueError("cosine_relation uses all patches and requires mask=None")
        # The relation matrices and their diagnostics must remain FP32 under AMP.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction, target = prediction.float(), target.detach().float()
            base = dict(super().components(prediction, target))
            if self.intra_weight or self.cross_weight:
                intra, cross = relation_components(prediction, target, self.row_chunk_size,
                    intra_enabled=self.intra_weight > 0, cross_enabled=self.cross_weight > 0)
            else:
                intra = cross = prediction.sum() * 0.0
            weighted_intra = self.intra_weight * intra
            weighted_cross = self.cross_weight * cross
            result = {**base, "base": base["loss"], "intra": intra, "cross": cross,
                      "weighted_intra": weighted_intra, "weighted_cross": weighted_cross}
            # Preserve the baseline loss tensor and its gradients exactly in the 0/0 arm.
            if self.intra_weight or self.cross_weight:
                result["loss"] = base["loss"] + weighted_intra + weighted_cross
            if self.gradient_diagnostics and torch.is_grad_enabled() and prediction.requires_grad:
                for name, term in (("base", base["loss"]), ("intra", intra), ("cross", cross)):
                    gradient, = torch.autograd.grad(term, prediction, retain_graph=True)
                    result[f"projected_{name}_grad_norm"] = torch.linalg.vector_norm(gradient).detach()
                result["projected_weighted_intra_grad_norm"] = (
                    self.intra_weight * result["projected_intra_grad_norm"])
                result["projected_weighted_cross_grad_norm"] = (
                    self.cross_weight * result["projected_cross_grad_norm"])
        return result
