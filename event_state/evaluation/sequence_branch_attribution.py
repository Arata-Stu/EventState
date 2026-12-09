"""Read a final residual branch through its *same* frozen linear h head.

Only the backend and numerical helper import Torch/NumPy, and only when called.
The recurrent output u includes the current input as well as carried history;
it is neither a pure-past representation nor the internal LSTM cell c.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

from event_state.evaluation.sequence_retention_backend import SequenceRetentionBackend


TERMS = ("z", "memory", "bias", "total_fp32", "rounding", "amp", "actual")
CAR_CLASS, ROAD_CLASS = 8, 5


@contextmanager
def _full_precision(torch, device):
    """Do not let CUDA TF32/autocast masquerade as an FP32 identity error."""
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=device.type, enabled=False):
            with torch.backends.cudnn.flags(allow_tf32=False):
                yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def decompose_head(head, z, u, alpha, *, h=None, use_amp=False,
                   car_class=CAR_CLASS, road_class=ROAD_CLASS):
    """Decompose one BCHW=1,C,Hpatch,Wpatch readout and numerical residuals.

    The seven named terms are car-minus-road logits. ``total_fp32`` is the
    directly evaluated native h baseline, agreeing with z+memory+bias up to
    checked FP32 arithmetic. Feature-cache rounding and AMP (including dense
    interpolation rounding) are separate residuals, never attributed to memory.

    ``reconstructed`` uses a FP64 telescoping sum of the direct baseline and
    both residuals. Its argmax must equal actual. Component-sum FP32 near-tie
    disagreements are reported separately rather than called semantic failure.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    if (getattr(head, "head_type", None) != "linear"
            or not isinstance(getattr(head, "classifier", None), nn.Conv2d)):
        raise ValueError("Branch attribution requires the saved linear h head")
    classifier = head.classifier
    if (classifier.kernel_size != (1, 1) or classifier.stride != (1, 1)
            or classifier.padding != (0, 0) or classifier.dilation != (1, 1)
            or classifier.groups != 1):
        raise ValueError("Expected one affine classifier per spatial token")
    if (z.ndim != 4 or z.shape[0] != 1 or z.shape != u.shape
            or z.dtype != torch.float32 or u.dtype != torch.float32
            or classifier.weight.dtype != torch.float32
            or classifier.weight.device != z.device or u.device != z.device
            or z.shape[1] != classifier.in_channels):
        raise ValueError("Expected matched FP32 z/u maps and head on one device")
    classes = classifier.out_channels
    if (type(car_class) is not int or type(road_class) is not int
            or car_class == road_class or min(car_class, road_class) < 0
            or max(car_class, road_class) >= classes):
        raise ValueError("Invalid car/road class pair")
    gain = torch.as_tensor(alpha, dtype=z.dtype, device=z.device)
    if gain.numel() != 1 or not torch.isfinite(gain).all():
        raise ValueError("Expected one finite final-layer residual alpha")
    gain = gain.reshape(())
    values = [z, u, classifier.weight]
    if classifier.bias is not None:
        values.append(classifier.bias)
    if any(not torch.isfinite(value).all() for value in values):
        raise ValueError("Nonfinite features or classifier weights")

    with torch.inference_mode(), _full_precision(torch, z.device):
        memory = gain * u
        expected_h = z + memory
        if h is None:
            h = expected_h
        if (h.shape != z.shape or h.dtype != torch.float32 or h.device != z.device
                or not torch.isfinite(h).all()):
            raise ValueError("Invalid native residual output h")
        if not torch.allclose(h, expected_h, rtol=1e-6, atol=2e-6):
            raise ValueError("Native h differs from the captured z + alpha*u")
        size = tuple(head.output_size)
        if len(size) != 2 or min(size) <= 0:
            raise ValueError("Invalid saved head output geometry")

        def dense(value):
            return F.interpolate(value, size=size, mode="bilinear", align_corners=False)

        zp = F.conv2d(z, classifier.weight, bias=None)
        mp = F.conv2d(memory, classifier.weight, bias=None)
        bp = (classifier.bias[None, :, None, None] if classifier.bias is not None
              else z.new_zeros((1, classes, 1, 1))).expand_as(zp)
        hp = classifier(h)
        rounded_h = h.half().float()
        if not torch.isfinite(rounded_h).all():
            raise ValueError("Native h overflows the evaluated FP16 feature-cache format")
        qp = classifier(rounded_h)
        component_patch = zp + mp + bp
        component_dense = dense(zp) + dense(mp) + dense(bp)
        native_logits, rounded_logits = dense(hp), dense(qp)
        if (not torch.allclose(component_patch, hp, atol=5e-4, rtol=5e-5)
                or not torch.allclose(component_dense, native_logits, atol=5e-4, rtol=5e-5)):
            raise ValueError("FP32 linear h-head decomposition failed")

    # Capture pre-upsampling AMP logits from the very same h-head forward.
    # The scoped hook is removed before another fork uses these shared weights.
    captured = []
    handle = classifier.register_forward_hook(lambda module, args, result: captured.append(result))
    try:
        with torch.inference_mode(), torch.autocast(
                device_type=z.device.type, dtype=torch.float16, enabled=use_amp):
            actual_logits = head(rounded_h)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Expected one h classifier evaluation")
    actual_patch = captured[0].float()
    actual_logits = actual_logits.float()
    with torch.inference_mode(), torch.autocast(
            device_type=z.device.type, dtype=torch.float16, enabled=use_amp):
        z_only_logits = head(z.half().float()).float()
    if not all(torch.isfinite(value).all() for value in (
            native_logits, rounded_logits, actual_logits, actual_patch, z_only_logits)):
        raise ValueError("Nonfinite branch-attribution logits")

    # All values entering this sum are represented exactly as FP32 or FP16;
    # evaluating differences in FP64 avoids invented disagreements at ties.
    base64 = native_logits.double()
    rounding64 = rounded_logits.double() - base64
    amp64 = actual_logits.double() - rounded_logits.double()
    reconstructed = base64 + rounding64 + amp64
    actual_mask = actual_logits.argmax(1)
    reconstructed_mask = reconstructed.argmax(1)
    error = (reconstructed - actual_logits.double()).abs()
    if not torch.equal(reconstructed_mask, actual_mask) or not torch.allclose(
            reconstructed, actual_logits.double(), atol=1e-10, rtol=1e-12):
        raise ValueError("Rounding/AMP residuals did not reconstruct the evaluated h prediction")

    def margin(value):
        return (value[0, car_class] - value[0, road_class]).float()

    dense_terms = dict(z=margin(dense(zp)), memory=margin(dense(mp)), bias=margin(dense(bp)),
        total_fp32=margin(native_logits), rounding=margin(rounding64),
        amp=margin(amp64), actual=margin(actual_logits))
    patch_terms = dict(z=margin(zp), memory=margin(mp), bias=margin(bp), total_fp32=margin(hp),
        rounding=margin(qp.double()-hp.double()), amp=margin(actual_patch.double()-qp.double()),
        actual=margin(actual_patch))
    identity_error = (component_dense - native_logits).abs()
    validation = dict(
        native_h_identity_max_abs=float((h-expected_h).abs().max()),
        fp32_reconstruction_max_abs=float(identity_error.max()),
        fp32_reconstruction_mean_abs=float(identity_error.mean()),
        fp32_reconstruction_argmax_disagreement=float(
            (component_dense.argmax(1) != native_logits.argmax(1)).float().mean()),
        numeric_reconstruction_max_abs=float(error.max()),
        numeric_reconstruction_argmax_disagreement=float(
            (reconstructed_mask != actual_mask).float().mean()),
        feature_rounding_logits_max_abs=float(rounding64.abs().max()),
        amp_logits_max_abs=float(amp64.abs().max()),
        actual_vs_fp32_argmax_disagreement=float(
            (actual_mask != native_logits.argmax(1)).float().mean()),
        reconstruction_matches_actual=True,
    )
    return dict(margins=dense_terms, token_terms=patch_terms,
        predictions=dict(actual=actual_mask[0], fp32=native_logits.argmax(1)[0],
            reconstructed=reconstructed_mask[0], z_same_head=z_only_logits.argmax(1)[0]),
        validation=validation, alpha=float(gain))


class BranchAttributionBackend(SequenceRetentionBackend):
    """Same audited model/head, exposing current and recurrent branch logits."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        temporal = self.model.temporal_model
        if (getattr(temporal, "after_blocks", None) != (12,)
                or len(temporal.stages) != 1 or temporal.skip_scale is None
                or temporal.skip_scale.numel() != 1):
            raise ValueError("Attribution requires exactly one final residual insertion")
        self.alpha = float(temporal.skip_scale.detach().reshape(()))
        if not math.isfinite(self.alpha):
            raise ValueError("Nonfinite learned skip alpha")
        self.identity = dict(self.identity,
            used_h_head_only=True, attribution_head=self.identity["heads"]["h"],
            alpha=self.alpha, z_execution="native final ViT feature before residual addition; h head only",
            attribution_terms=list(TERMS),
            attribution_pair=dict(positive_class=CAR_CLASS, negative_class=ROAD_CLASS),
            memory_definition="alpha times PatchwiseLSTM output_projection; includes current input; not internal c",
            token_archive_note="pre-bilinear terms; dense AMP interpolation rounding is validated separately",
            reconstruction="FP32 z+memory+bias; native FP32 total plus separate feature-rounding and AMP residuals")

    def step(self, frame, predict=True):
        if not predict:
            return super().step(frame, predict=False)
        torch = self._torch
        from event_state.models.tokens import tokens_to_map
        sequence = frame["sequence_name"]
        stamp, previous, index = (int(frame[k]) for k in ("timestamp", "previous_timestamp", "frame_index"))
        if index != self._frame_index + 1 or stamp <= previous:
            raise ValueError("Attribution inference requires contiguous inputs from sequence start")
        if self._sequence is not None and (sequence != self._sequence or previous != self._timestamp):
            raise ValueError("Attribution history crossed a sequence or input boundary")
        events = frame["events"].float()
        if (tuple(events.shape) != (3, 360, 640) or not torch.isfinite(events).all()
                or ((events < 0) | (events > 1)).any()):
            raise ValueError("Expected finite raw native M3ED GEP RGB input in [0,1]")
        value = events[:, 4:356].to(self.device)
        mean = value.new_tensor(list(self.cfg.dataset.representation.normalize_mean))[:, None, None]
        std = value.new_tensor(list(self.cfg.dataset.representation.normalize_std))[:, None, None]
        value = ((value-mean)/std)[None]
        captured = []
        handle = self.model.temporal_model.stages[0].register_forward_hook(
            lambda module, args, result: captured.append(result[0]))
        try:
            with torch.inference_mode():
                outputs = self.model(value[:, None], state=self.state)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise ValueError("Expected one final recurrent output before residual addition")
        self.state = outputs["state"]
        self._sequence, self._timestamp, self._frame_index = sequence, stamp, index
        grid = tuple(v//int(self.model.event_encoder.patch_size) for v in value.shape[-2:])
        z, u, h = (tokens_to_map(v[0, 0], grid)[None]
                   for v in (outputs["z"], captured[0], outputs["h"]))
        data = decompose_head(self.heads["h"], z, u, self.model.temporal_model.skip_scale,
                              h=h, use_amp=self.use_amp["h"])
        result = dict(margins={k: v.cpu().numpy().astype(self._np.float32) for k, v in data["margins"].items()},
            token_terms={k: v.cpu().numpy().astype(self._np.float32) for k, v in data["token_terms"].items()},
            predictions={k: v.cpu().numpy().astype(self._np.uint8) for k, v in data["predictions"].items()},
            validation=data["validation"], alpha=data["alpha"])
        result["patch_margins"] = result["token_terms"]
        return result


__all__ = ["BranchAttributionBackend", "decompose_head", "TERMS", "CAR_CLASS", "ROAD_CLASS"]
