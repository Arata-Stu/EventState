"""Native Stage 1 training adapters for the matched long-sequence study.

The encoder sees a complete clip in all arms. Detach32 operates inside the
existing PatchwiseLSTM, rather than chunking the encoder through the generic
trainer's TBPTT path. Source model keys and the inference architecture are kept.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

from event_state.models.temporal.lstm import PatchwiseLSTM
from event_state.training.engine import EventStateTrainer
from event_state.training.sequence_memory_probe import (
    assert_finite_forward_metrics, cpu_payload_sha256, runtime_config as probe_config,
)


class LongSequenceTrainer(EventStateTrainer):
    def _forward_student(self, events, state=None):
        # EventStateTrainer's generic detach option chunks the whole encoder.
        # Here the actual LSTM owns the cutoff while ViT retains a full T batch.
        return self.model.forward_sequence(events, state=state)


def configure_temporal_detach(model, cutoff):
    if cutoff is not None and (type(cutoff) is not int or cutoff < 1):
        raise ValueError("Expected a positive temporal cutoff or None")
    stages = [module for module in model.temporal_model.modules() if isinstance(module, PatchwiseLSTM)]
    if not stages:
        raise ValueError("The long study requires a native PatchwiseLSTM")
    for stage in stages:
        if stage.lstm.dropout != 0:
            raise ValueError("Matched temporal study requires zero recurrent dropout")
        stage.detach_state_every = cutoff
    return dict(temporal_only_detach=cutoff, encoder_forward="one complete clip", native_lstm_count=len(stages))


def runtime_config(plan, condition, phase, output, device):
    from omegaconf import OmegaConf
    from tools.sequence_memory_protocol import stream_layout

    if phase not in ("smoke", "full") or condition not in plan["arms"]:
        raise ValueError("Unknown long-sequence condition or phase")
    arm = plan["arms"][condition]
    length = arm["sequence_length"]
    counts = {}
    for sequence in plan["split"]["train"]:
        metadata = json.loads((Path(plan["paths"]["prepared_root"]) / sequence / "metadata.json").read_text())
        counts[sequence] = int(metadata["frame_count"]) - 1
    layout = stream_layout(plan, length, counts)
    if not layout["supported"]:
        raise ValueError(f"Long training input cannot supply the requested T: {layout['reason']}")
    cfg = probe_config(plan, "checkpoint_separate", length, output, device, stream_layout=layout)
    steps = plan["training"]["smoke_steps" if phase == "smoke" else "steps"]
    warmup = min(max(1, round(steps * plan["training"]["warmup_fraction"])), steps - 1)
    for key, value in dict(max_steps=steps, gradient_accumulation=arm["gradient_accumulation"],
            log_every=1, checkpoint_every=steps, long_sequence_study=condition,
            long_sequence_temporal_only_detach=True).items():
        cfg.training[key] = value
    cfg.scheduler.warmup_steps = warmup
    cfg.model.temporal.detach_state_every = arm["detach_state_every"]
    if "experiment" in cfg:
        cfg.experiment.name = condition
    frames = 2 * length * arm["gradient_accumulation"]
    if frames != plan["training"]["frames_per_update"]:
        raise ValueError("Long study does not have the fixed per-update input budget")
    # Building all loaders as joined retains the common native sampler, even
    # though the trainer executes R and S separately after runtime construction.
    return cfg, layout, OmegaConf.to_container(cfg, resolve=True)


def fixed_scaler(device, training):
    if torch.device(device).type != "cuda":
        raise ValueError("Full long-sequence training requires CUDA FP16")
    kwargs = dict(init_scale=float(training["scaler_init_scale"]),
                  growth_interval=int(training["scaler_growth_interval"]), enabled=True)
    try:
        return torch.amp.GradScaler("cuda", **kwargs)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(**kwargs)


def assert_exact_step(metrics, trainer, expected_updates, frames_per_update):
    assert_finite_forward_metrics(metrics)
    names = ("grad_norm", "grad_norm/event_encoder", "grad_norm/temporal", "grad_norm/h_projector")
    for name in names:
        value = metrics.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise FloatingPointError(f"Non-finite/zero long-training gradient {name}: {value}")
    if (metrics.get("optimizer_step_skipped") != 0
            or trainer.global_step != expected_updates
            or trainer.optimizer_attempts != expected_updates
            or metrics.get("frames_per_update") != frames_per_update
            or trainer.input_frames_seen != frames_per_update * expected_updates):
        raise RuntimeError("Long study rejects AMP skips or a changed input/update budget")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class InputRecorder:
    """Hash input bytes and clocks without keeping a growing list of batches."""
    def __init__(self, stream):
        self.stream = stream
        self.input_digest, self.schedule_digest = hashlib.sha256(), hashlib.sha256()
        self.attempt = 0
        self.batches, self.frames = 0, 0
        self.by_branch = {}

    def record(self, branch, epoch, batch):
        events, teacher = batch["events"], batch.get("teacher_features")
        if not isinstance(teacher, torch.Tensor):
            raise ValueError("Every training input needs actual cached RGB teacher features")
        shape = list(events.shape)
        identity = dict(branch=branch, events_shape=shape, event_dtype=str(events.dtype),
            teacher_shape=list(teacher.shape), teacher_dtype=str(teacher.dtype),
            events_sha256=cpu_payload_sha256(events), teacher_sha256=cpu_payload_sha256(teacher))
        clock = dict(branch=branch, epoch=epoch, sequences=list(batch["sequence_name"]),
            timestamps=batch["timestamps"].tolist(), frame_indices=batch["frame_indices"].tolist(),
            is_sequence_start=batch["is_sequence_start"].tolist())
        self.input_digest.update((_canonical(identity) + "\n").encode())
        self.schedule_digest.update((_canonical(clock) + "\n").encode())
        record = dict(attempt=self.attempt, **identity, **{k:v for k,v in clock.items() if k != "branch"})
        self.stream.write(_canonical(record) + "\n")
        self.batches += shape[0]
        self.frames += shape[0] * shape[1]
        values = self.by_branch.setdefault(branch, dict(clips=0, frames=0))
        values["clips"] += shape[0]
        values["frames"] += shape[0] * shape[1]

    def summary(self):
        return dict(input_tensors_sha256=self.input_digest.hexdigest(), schedule_sha256=self.schedule_digest.hexdigest(),
                    observed_input_clips=self.batches, observed_input_frames=self.frames,
                    input_branches=self.by_branch)


class RecordingIterator:
    def __init__(self, iterator, branch, recorder):
        self.iterator, self.branch, self.recorder = iterator, branch, recorder

    @property
    def epoch(self):
        return self.iterator.epoch

    def state_dict(self):
        return self.iterator.state_dict()

    def __next__(self):
        value = next(self.iterator)
        self.recorder.record(self.branch, self.epoch, value)
        return value


def model_state_hashes(model):
    """Copy one state tensor to CPU at a time; no persistent CUDA weight clone."""
    whole = hashlib.sha256()
    groups = {name:hashlib.sha256() for name in ("event_encoder", "temporal_model", "h_projector", "z_projector")}
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        header = _canonical(dict(name=name, shape=list(value.shape), dtype=str(value.dtype))).encode()
        raw = memoryview(value.reshape(-1).view(torch.uint8).numpy()).cast("B")
        targets = [whole]
        component = name.split(".", 1)[0]
        if component in groups:
            targets.append(groups[component])
        for target in targets:
            target.update(header + b"\n")
            for start in range(0, len(raw), 64 * 1024 * 1024):
                target.update(raw[start:start + 64 * 1024 * 1024])
    return dict(model=whole.hexdigest(), components={name:digest.hexdigest() for name,digest in groups.items()})


def assert_updated_components(initial, final):
    for name in ("event_encoder", "temporal_model", "h_projector"):
        if initial["components"][name] == final["components"][name]:
            raise RuntimeError(f"No actual long-study weight change in {name}")
