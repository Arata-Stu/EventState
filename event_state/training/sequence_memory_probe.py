"""Small adapters around the native Stage 1 optimizer step for VRAM probing."""
from __future__ import annotations

import copy
import hashlib
import math

import torch


def runtime_config(plan, profile, length, output, device, *, stream_layout=None):
    """Change measured execution only; retain the source objective/optimizer."""
    from omegaconf import OmegaConf
    from event_state.dense.common_protocol import audit_common

    raw = copy.deepcopy(plan["source"]["config"])
    audit_common(raw)
    ds, training, teacher = raw["dataset"], raw["training"], raw["teacher"]
    if (ds["name"] != "m3ed" or ds["train_sequences"] != plan["split"]["train"]
            or not teacher.get("cache_features")
            or raw["model"]["temporal"].get("after_blocks") != [12]
            or raw["model"]["temporal"].get("residual_skip") is not True
            or not raw["loss"]["h_distill"].get("enabled")
            or raw["loss"]["z_objective"].get("type") != "none"):
        raise ValueError("Probe requires the existing common M3ED cached-teacher final-skip E1 model")
    ds.update(sequence_length=length, root=plan["paths"]["prepared_root"],
              prepared_root=plan["paths"]["prepared_root"],
              event_cache_dir=plan["paths"]["prepared_root"])
    teacher.update(cache_features=True, cache_dir=plan["paths"]["teacher_cache_dir"],
                   checkpoint=plan["paths"]["teacher_checkpoint"])
    # Build architecture only; the full source student is restored strictly
    # after native runtime construction. Teacher identity remains unchanged.
    raw["model"]["event_encoder"].update(pretrained_init=False, checkpoint=None)
    raw["model"]["temporal"]["detach_state_every"] = None
    for key in ("initialize_from", "initialize_sha256", "sequence_length_study", "resume"):
        training.pop(key, None)
    training.update(precision="fp16", batch_size=2, gradient_accumulation=1,
                    num_workers=0, pin_memory=False, persistent_workers=False,
                    validation_enabled=False)
    # Always construct identical native joined loaders. The worker changes only
    # trainer execution batching after those loaders have been constructed.
    training["sampling"].update(mode="mixed", batching="joined",
                                 random_batch_size=1, stream_batch_size=1,
                                 random_weight=1.0, stream_weight=1.0)
    if stream_layout is not None:
        if not stream_layout["supported"]:
            raise ValueError("Unsupported Stream layout must not enter native runtime construction")
        training["sampling"]["stream_segments_per_sequence"] = stream_layout["segments_per_sequence"]
    raw["device"], raw["seed"] = str(device), plan["measurement"]["seed"]
    raw["output"]["directory"] = str(output)
    return OmegaConf.create(raw)


def cpu_payload_sha256(tensor):
    if tensor.device.type != "cpu":
        raise ValueError("Hash native batches before transfer to avoid extra GPU memory")
    array = tensor.detach().contiguous().numpy()
    data = memoryview(array).cast("B")
    digest = hashlib.sha256()
    for start in range(0, len(data), 64 * 1024 * 1024):
        digest.update(data[start:start + 64 * 1024 * 1024])
    return digest.hexdigest()


def is_cuda_oom(error):
    """Do not misclassify CPU memory errors or ambiguous cuDNN failures."""
    return (isinstance(error, torch.cuda.OutOfMemoryError)
            or (isinstance(error, RuntimeError) and "cuda out of memory" in str(error).lower()))


def finite_metrics(metrics):
    """JSON-safe observations preserve invalid diagnostic values explicitly."""
    return {key: (float(value) if math.isfinite(float(value)) else None)
            for key, value in metrics.items() if isinstance(value, (int, float))}


def assert_finite_forward_metrics(metrics):
    """AMP may skip overflowing scaled gradients, never invalid forward losses."""
    for name in ("loss", "h_distill_loss", "h_projected_cosine"):
        value = metrics.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FloatingPointError(f"Non-finite or missing forward metric {name}: {value}")


def optimizer_state_evidence(optimizer, model):
    groups = {"event_encoder": [], "temporal": [], "h_projector": []}
    for name, parameter in model.named_parameters():
        group = ("event_encoder" if name.startswith("event_encoder.")
                 else "temporal" if name.startswith("temporal_model.")
                 else "h_projector" if name.startswith("h_projector.") else None)
        if group is not None and parameter in optimizer.state:
            state = optimizer.state[parameter]
            step = state.get("step", 0)
            groups[group].append(int(step.item() if isinstance(step, torch.Tensor) else step))
    return {name: {"parameters_with_optimizer_state": len(values),
                   "max_optimizer_step": max(values, default=0)}
            for name, values in groups.items()}


def assert_actual_update(evidence, successful_updates):
    if successful_updates < 1:
        raise RuntimeError("AMP skips alone do not demonstrate an optimizer-update fit")
    for name in ("event_encoder", "temporal", "h_projector"):
        if evidence[name]["max_optimizer_step"] < 1:
            raise RuntimeError(f"No actual AdamW update was recorded for {name}")


class ObservedIterator:
    """Observe native CPU batches without retaining event/teacher tensors."""
    def __init__(self, iterator, name):
        self.iterator, self.name, self.records = iterator, name, []

    @property
    def epoch(self):
        return self.iterator.epoch

    def __next__(self):
        batch = next(self.iterator)
        teacher = batch.get("teacher_features")
        if not isinstance(teacher, torch.Tensor):
            raise ValueError("Memory probe requires actual cached RGB teacher features in every input")
        self.records.append(dict(
            branch=self.name, epoch=self.epoch, sequences=list(batch["sequence_name"]),
            timestamps=batch["timestamps"].tolist(), frame_indices=batch["frame_indices"].tolist(),
            events_shape=list(batch["events"].shape), teacher_shape=list(teacher.shape),
            is_sequence_start=batch["is_sequence_start"].tolist(),
            event_dtype=str(batch["events"].dtype), teacher_dtype=str(teacher.dtype),
            events_sha256=cpu_payload_sha256(batch["events"]),
            teacher_sha256=cpu_payload_sha256(teacher),
        ))
        return batch


def _tensor_state(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensor_state(item)


class TemporalObserver:
    """Record small scalar proofs; never retain a recurrent graph or tensor."""
    def __init__(self, model):
        self.records = []
        self.handle = model.temporal_model.register_forward_pre_hook(self._before)
        self.after_handle = model.temporal_model.register_forward_hook(self._after)

    def _before(self, module, args):
        # Native FourStageLSTM(backbone, frames, batch, time, state).
        if len(args) != 5:
            raise ValueError("Unexpected native FourStageLSTM call signature")
        _, _, batch, length, state = args
        tensors = list(_tensor_state(state))
        record = dict(batch_size=int(batch), sequence_length=int(length),
                      supplied_state=bool(tensors), state_shapes=[list(t.shape) for t in tensors],
                      state_dtypes=[str(t.dtype) for t in tensors],
                      state_all_detached=all(t.grad_fn is None for t in tensors))
        if tensors:
            # The first tensor is stage-0 hidden: [layers, B*tokens, channels].
            hidden = tensors[0].detach()
            if hidden.shape[1] % batch:
                raise ValueError("State flattened batch does not match native token lanes")
            record["hidden_lane_norms"] = [float(part.norm())
                                           for part in hidden.chunk(batch, dim=1)]
        else:
            record["hidden_lane_norms"] = []
        self.records.append(record)

    def _after(self, module, args, output):
        if not isinstance(output, tuple) or len(output) != 3 or not self.records:
            raise ValueError("Unexpected native FourStageLSTM output signature")
        z, levels, state = output
        self.records[-1].update(z_dtype=str(z.dtype),
            readout_dtypes=[str(level.dtype) for level in levels],
            output_state_dtypes=[str(t.dtype) for t in _tensor_state(state)])

    def close(self):
        self.handle.remove()
        self.after_handle.remove()


def full_gradient_config(model, config):
    """Ensure there is no undeclared within-clip TBPTT cutoff."""
    if config.model.temporal.get("detach_state_every") is not None:
        raise ValueError("VRAM probe must retain full within-clip temporal gradients")
    lstms = []
    for name, module in model.named_modules():
        if hasattr(module, "detach_state_every") and module.detach_state_every is not None:
            raise ValueError(f"Within-clip detach remains configured: {name}")
        if isinstance(module, torch.nn.LSTM):
            lstms.append(dict(name=name, num_layers=module.num_layers, dropout=float(module.dropout)))
    if not lstms:
        raise ValueError("Probe did not construct a native nn.LSTM")
    return {"within_clip_detach": None, "between_clip_detach": True,
            "native_lstm_modules": lstms,
            "evidence_scope": "native implementation and no-detach config; endpoint-gradient verified by server fixture"}
