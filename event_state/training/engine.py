"""Step-based Phase 0/1 training and dense-alignment evaluation."""

from __future__ import annotations

import contextlib
import math
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from event_state.models.temporal.stages import FourStageLSTM

from .checkpoint import load_checkpoint, save_checkpoint
from .data import CyclingDataIterator
from .event_dropout import apply_temporal_event_dropout
from .logging import TrainingLogger
from .memory_supervision import memory_gate_loss
from .metrics import EventCountAnalysis, WeightedMean, frame_cosine, global_gradient_norm
from .observation_mask import apply_observation_mask
from .optim import WarmupCosineScheduler


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


class EventStateTrainer:
    """Train the event student while keeping the frozen teacher separate."""

    def __init__(
        self,
        *,
        model: nn.Module,
        teacher: nn.Module | None,
        train_loader: Any | None,
        validation_loader: Any | None,
        optimizer: torch.optim.Optimizer | None,
        scheduler: WarmupCosineScheduler | None,
        h_distillation_loss: nn.Module,
        z_distillation_loss: nn.Module,
        config: Any,
        device: torch.device,
        logger: TrainingLogger,
        checkpoint_config: Any,
        stream_loader: Any | None = None,
    ) -> None:
        self.model = model
        self.teacher = teacher
        self.train_loader = train_loader
        self.stream_loader = stream_loader
        self.validation_loader = validation_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.h_distillation_loss = h_distillation_loss
        self.z_distillation_loss = z_distillation_loss
        self.config = config
        self.training_config = _value(config, "training")
        self.loss_config = _value(config, "loss")
        self.device = device
        self.logger = logger
        self.checkpoint_config = checkpoint_config
        self.output_directory = Path(str(_value(_value(config, "output"), "directory")))
        self.checkpoint_directory = self.output_directory / "checkpoints"
        self.global_step = 0
        self.best_validation_loss = float("inf")
        self._restored_data_state: dict[str, Any] = {}
        self._stream_state_bank: dict[str, Any] = {}
        self._previous_stream_names: set[str] = set()
        self.input_frames_seen = 0
        self.optimizer_attempts = 0

        self.precision = str(_value(self.training_config, "precision", "fp16")).lower()
        if self.precision not in {"bf16", "fp16", "float16", "fp32", "float32"}:
            raise ValueError(f"Unsupported training precision: {self.precision}")
        self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.amp_enabled = self.precision in {"bf16", "fp16", "float16"} and (
            self.device.type == "cuda" or (self.device.type == "cpu" and self.precision == "bf16")
        )
        self.actual_precision = self.precision if self.amp_enabled else "fp32"
        self.effective_precision = self.actual_precision
        if self.precision in {"bf16", "fp16", "float16"} and not self.amp_enabled:
            warnings.warn(
                f"{self.precision} autocast is unavailable for device {self.device.type}; "
                "falling back to fp32",
                RuntimeWarning,
                stacklevel=2,
            )
        log_text = getattr(self.logger, "text", None)
        if callable(log_text):
            log_text(
                "run/precision",
                f"requested={self.precision}, actual={self.actual_precision}, "
                f"device={self.device.type}",
                0,
            )
        self.scaler = self._make_scaler()
        from .distributed import active, wrap
        self.distributed = active()
        self.rank = torch.distributed.get_rank() if self.distributed else 0
        self.world_size = torch.distributed.get_world_size() if self.distributed else 1
        self.ddp = None
        if self.distributed:
            temporal = _value(_value(config, "model"), "temporal")
            if _value(temporal, "detach_state_every") is not None:
                raise ValueError("DDP currently supports clip-boundary TBPTT only")
            if bool(_value(self.training_config, "validation_enabled", True)):
                raise ValueError("DDP requires train-only fixed-step selection")
            self.ddp = wrap(model,
                bool(_value(_value(self.loss_config, "h_distill"), "enabled", False)),
                str(_value(_value(self.loss_config, "z_objective"), "type", "none")) == "direct_dino",
                device)

        if self.teacher is None and not bool(
            _value(_value(config, "teacher"), "cache_features", False)
        ):
            raise ValueError("Online teacher mode requires a FrozenDinoV3Teacher instance")
        if self.teacher is not None:
            self.teacher.eval()
            trainable_teacher = [
                name
                for name, parameter in self.teacher.named_parameters()
                if parameter.requires_grad
            ]
            if trainable_teacher:
                raise ValueError(
                    "The teacher must be frozen; trainable parameters include "
                    + ", ".join(trainable_teacher[:5])
                )

    def _make_scaler(self) -> Any:
        enabled = (
            self.amp_enabled
            and self.amp_dtype == torch.float16
            and self.device.type == "cuda"
        )
        if not enabled:
            return None
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except (AttributeError, TypeError):  # Compatible with the oldest supported torch.
            return torch.cuda.amp.GradScaler(enabled=True)

    def _autocast(self):
        if not self.amp_enabled:
            return contextlib.nullcontext()
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=True,
        )

    def resume(self, path: str | Path) -> None:
        if self.optimizer is None or self.scheduler is None:
            raise RuntimeError("Resume requires training optimizer and scheduler components")
        state = load_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            device=self.device,
            restore_rng=not self.distributed,
            expected_config=self.checkpoint_config,
            compatibility_mode="resume",
        )
        self.global_step = state.global_step
        self.best_validation_loss = state.best_validation_loss
        self._restored_data_state = state.data_state
        if self.distributed:
            from .checkpoint import _restore_rng_state
            if state.data_state.get("world_size") != self.world_size:
                raise ValueError("DDP resume requires the original world size and rank stream shards")
            restored = state.data_state["ranks"][self.rank]
            _restore_rng_state(restored["rng"])
            self._restored_data_state = restored["data"]
        self.input_frames_seen = int(self._restored_data_state.get("input_frames_seen", 0))
        self.optimizer_attempts = int(self._restored_data_state.get("optimizer_attempts", 0))
        self.logger.text("run/resume", str(Path(path).expanduser()), self.global_step)

    def _move_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        non_blocking = self.device.type == "cuda"
        moved = dict(batch)
        for key in (
            "events", "images", "teacher_features", "event_counts", "timestamps", "event_activity"
        ):
            if key in moved and isinstance(moved[key], Tensor):
                moved[key] = moved[key].to(self.device, non_blocking=non_blocking)
        return moved

    def _teacher_features(self, batch: Mapping[str, Any]) -> Tensor:
        if getattr(self.teacher, "sequence_teacher", False):
            if "teacher_features" in batch:
                raise ValueError("Image teacher caches cannot supervise a video teacher run")
            self.teacher.eval()
            # Keep the history on CPU; the teacher transfers only one small
            # group of endpoint windows at a time, independently of BPTT clips.
            features = self.teacher.forward_history(
                batch["teacher_images"], batch["teacher_timestamps"], batch["timestamps"],
                indices=batch.get("teacher_indices"), image_counts=batch.get("teacher_image_count"),
                requested_timestamps=batch.get("teacher_requested_timestamps"),
                prefix_padding=batch.get("teacher_prefix_padding"),
                sequence_start_timestamps=batch.get("teacher_sequence_start_timestamp"),
            )
            if (not getattr(self, "_teacher_example_written", False)
                    and callable(getattr(getattr(self, "logger", None), "write_metrics_json", None))):
                example = {key: (value.detach().cpu().tolist() if isinstance(value, Tensor) else value)
                           for key, value in batch.items()
                           if key.startswith("teacher_") and key not in {"teacher_images", "teacher_features"}}
                example["target_timestamps"] = batch["timestamps"].detach().cpu().tolist()
                example["sequence_name"] = batch.get("sequence_name")
                example["scope"] = "First batch only; subsequent sampling is deterministic from config/timeline"
                self.logger.write_metrics_json("teacher_input_example.json", example)
                self._teacher_example_written = True
            return features
        if "teacher_features" in batch:
            features = batch["teacher_features"]
            if features.ndim != 4:
                raise ValueError(
                    "Cached teacher_features must have shape [B, T, N, D], "
                    f"got {features.shape}"
                )
            return features.detach()
        if self.teacher is None:
            raise RuntimeError("Neither cached features nor an online teacher are available")
        images = batch.get("images")
        if not isinstance(images, Tensor) or images.ndim != 5:
            raise ValueError("Online teacher mode requires images with shape [B, T, 3, H, W]")
        batch_size, sequence_length = images.shape[:2]
        flat_images = images.flatten(0, 1)
        self.teacher.eval()
        # Keep online targets bitwise-comparable in dtype policy with the
        # offline cache generator, which runs the frozen teacher in FP32.
        with torch.no_grad():
            features = self.teacher(flat_images.float())
        if not isinstance(features, Tensor) or features.ndim != 3:
            raise ValueError("FrozenDinoV3Teacher must return patch tokens [B*T, N, D]")
        return features.reshape(batch_size, sequence_length, *features.shape[1:]).detach()

    @staticmethod
    def _loss_components(
        loss_module: nn.Module,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        prediction = prediction.float()
        target = target.detach().float()
        if hasattr(loss_module, "components"):
            components = loss_module.components(prediction, target, mask=mask)
            if not isinstance(components, Mapping) or "loss" not in components:
                raise TypeError(
                    "DistillationLoss.components() must return a mapping containing loss"
                )
            return dict(components)
        if mask is not None:
            raise TypeError("Masked training requires a loss module with components()")
        return {"loss": loss_module(prediction, target)}

    def _apply_training_event_dropout(
        self, batch: Mapping[str, Any]
    ) -> tuple[dict[str, Any], Tensor | None]:
        dropout_config = _value(self.training_config, "event_dropout", {})
        if not bool(_value(dropout_config, "enabled", False)):
            return dict(batch), None
        events = batch.get("events")
        if not isinstance(events, Tensor) or events.ndim != 5:
            raise ValueError("events must have shape [B,T,C,H,W]")
        representation = _value(_value(self.config, "dataset"), "representation")
        representation_type = str(_value(representation, "type", "gep_rgb"))
        means = _value(representation, "normalize_mean", None)
        stds = _value(representation, "normalize_std", None)
        dropped_events, mask = apply_temporal_event_dropout(
            events,
            probability=float(_value(dropout_config, "probability", 0.5)),
            lengths=tuple(
                int(value) for value in _value(dropout_config, "lengths", (1,))
            ),
            min_context_frames=int(_value(dropout_config, "min_context_frames", 1)),
            min_recovery_frames=int(_value(dropout_config, "min_recovery_frames", 1)),
            representation_type=representation_type,
            normalize_mean=(
                None if means is None else tuple(float(value) for value in means)
            ),
            normalize_std=None if stds is None else tuple(float(value) for value in stds),
        )
        result = dict(batch)
        result["events"] = dropped_events
        result["event_dropout_mask"] = mask
        return result, mask

    @staticmethod
    def _detach_state(state: Any) -> Any:
        if isinstance(state, Tensor):
            return state.detach()
        if isinstance(state, tuple):
            return tuple(EventStateTrainer._detach_state(item) for item in state)
        if isinstance(state, list):
            return [EventStateTrainer._detach_state(item) for item in state]
        if isinstance(state, Mapping):
            return {key: EventStateTrainer._detach_state(value) for key, value in state.items()}
        return state

    def _move_state(self, state: Any) -> Any:
        if isinstance(state, Tensor):
            return state.to(self.device, non_blocking=self.device.type == "cuda")
        if isinstance(state, tuple):
            return tuple(self._move_state(item) for item in state)
        if isinstance(state, list):
            return [self._move_state(item) for item in state]
        if isinstance(state, Mapping):
            return {key: self._move_state(value) for key, value in state.items()}
        return state

    @staticmethod
    def _stack_stream_states(states: list[Any | None]) -> Any:
        prototype = next((state for state in states if state is not None), None)
        if prototype is None:
            return None

        def stack(items: list[Any | None], reference: Any) -> Any:
            if isinstance(reference, Tensor):
                tensors = [
                    torch.zeros_like(reference) if item is None else item
                    for item in items
                ]
                return torch.cat(tensors, dim=1)
            if isinstance(reference, tuple):
                return tuple(
                    stack(
                        [None if item is None else item[index] for item in items],
                        reference[index],
                    )
                    for index in range(len(reference))
                )
            if isinstance(reference, list):
                return [
                    stack(
                        [None if item is None else item[index] for item in items],
                        reference[index],
                    )
                    for index in range(len(reference))
                ]
            raise TypeError("Unsupported recurrent state structure")

        return stack(states, prototype)

    @staticmethod
    def _split_stream_state(state: Any, batch_size: int) -> list[Any]:
        if isinstance(state, Tensor):
            if state.shape[1] % batch_size:
                raise ValueError("Recurrent state cannot be split across stream batch")
            return list(state.chunk(batch_size, dim=1))
        if isinstance(state, (tuple, list)):
            parts = [
                EventStateTrainer._split_stream_state(item, batch_size)
                for item in state
            ]
            constructor = tuple if isinstance(state, tuple) else list
            return [constructor(part[index] for part in parts) for index in range(batch_size)]
        raise TypeError("Unsupported recurrent state structure")

    def _stream_forward(
        self,
        batch: Mapping[str, Any],
        *,
        event_dropout_mask: Tensor | None,
        random_batch: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        names_field = batch.get("sequence_name")
        starts = batch.get("is_sequence_start")
        if not isinstance(names_field, (list, tuple)):
            raise ValueError("Stream batches must contain sequence_name values")
        if not isinstance(starts, Tensor) or starts.numel() != len(names_field):
            raise ValueError("Stream batches must contain is_sequence_start flags")
        names = [str(name) for name in names_field]
        current_names = set(names)
        for completed_name in self._previous_stream_names - current_names:
            self._stream_state_bank.pop(completed_name, None)
        for name, is_start in zip(names, starts.tolist()):
            if bool(is_start):
                self._stream_state_bank.pop(name, None)
        states = [self._stream_state_bank.get(name) for name in names]
        total_batch_size = len(names)
        if random_batch is not None:
            random_size = int(random_batch['events'].shape[0])
            if random_size != len(names):
                raise ValueError('Joined Hybrid requires equal Random/Stream batch sizes')
            if batch.keys() != random_batch.keys():
                raise ValueError('Joined Hybrid requires matching batch fields')
            merged = {}
            for key in batch:
                left, right = batch[key], random_batch[key]
                if isinstance(left, Tensor) and isinstance(right, Tensor):
                    merged[key] = torch.cat((left, right), dim=0)
                elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
                    merged[key] = list(left) + list(right)
                else:
                    raise TypeError(f'Unsupported joined batch field: {key}')
            batch = merged
            states += [None] * random_size
            total_batch_size += random_size
        state = self._stack_stream_states(states)
        result = self._forward_objectives(
            batch,
            state=state,
            event_dropout_mask=event_dropout_mask,
        )
        next_state = self._detach_state(result.get("state"))
        if next_state is not None:
            for name, item in zip(
                names,
                self._split_stream_state(next_state, total_batch_size)[:len(names)],
            ):
                self._stream_state_bank[name] = item
        self._previous_stream_names = current_names
        return result

    def _forward_student(
        self,
        events: Tensor,
        state: Any = None,
    ) -> Mapping[str, Any]:
        temporal_config = _value(_value(self.config, "model"), "temporal")
        detach_every_value = _value(temporal_config, "detach_state_every", None)
        if detach_every_value is None:
            return self.model.forward_sequence(events, state=state)
        detach_every = int(detach_every_value)
        if detach_every <= 0:
            raise ValueError("model.temporal.detach_state_every must be positive or null")

        current_state = state
        chunks: dict[str, list[Tensor]] = {}
        for start in range(0, events.shape[1], detach_every):
            chunk = self.model.forward_sequence(
                events[:, start : start + detach_every], state=current_state
            )
            for name, value in chunk.items():
                if name in ("z", "h") or name.startswith("memory_"):
                    chunks.setdefault(name, []).append(value)
            current_state = self._detach_state(chunk.get("state"))
        result = {name: torch.cat(parts, dim=1) for name, parts in chunks.items()}
        if "memory_logits" in result:
            result["y"] = result["h"]
        return {**result, "state": current_state}

    def _forward_objectives(
        self,
        batch: Mapping[str, Any],
        *,
        state: Any = None,
        event_dropout_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        events = batch.get("events")
        if not isinstance(events, Tensor) or events.ndim != 5:
            raise ValueError("events must have shape [B, T, C, H, W]")
        teacher_features = self._teacher_features(batch)
        h_config = _value(self.loss_config, "h_distill")
        z_config = _value(self.loss_config, "z_objective")
        h_enabled = bool(_value(h_config, "enabled", False))
        z_type = str(_value(z_config, "type", "none")).lower()
        z_enabled = z_type == "direct_dino"
        if z_type not in {"none", "direct_dino"}:
            raise NotImplementedError(
                f"z objective {z_type!r} is reserved for a later phase; use none or direct_dino"
            )
        if not h_enabled and not z_enabled:
            raise ValueError("At least one distillation branch must be enabled")
        if event_dropout_mask is not None:
            if (
                event_dropout_mask.dtype != torch.bool
                or event_dropout_mask.device != events.device
                or tuple(event_dropout_mask.shape) != tuple(events.shape[:2])
            ):
                raise ValueError("event_dropout_mask must be bool with shape [B,T]")

        dropout_config = _value(self.training_config, "event_dropout", {})
        h_loss_mask = None
        z_loss_mask = None
        if event_dropout_mask is not None:
            dropped_weight = float(_value(dropout_config, "h_dropped_weight", 1.0))
            if dropped_weight != 1.0:
                h_loss_mask = torch.where(
                    event_dropout_mask,
                    events.new_full(event_dropout_mask.shape, dropped_weight),
                    events.new_ones(event_dropout_mask.shape),
                ).unsqueeze(-1)
            if bool(_value(dropout_config, "mask_z_loss", True)):
                z_loss_mask = (~event_dropout_mask).unsqueeze(-1)

        if bool(_value(_value(self.config, "dataset"), "activity_mask", False)):
            activity = batch.get("event_activity")
            if (not isinstance(activity, Tensor) or activity.dtype != torch.bool
                    or activity.shape != teacher_features.shape[:-1]
                    or activity.device != events.device):
                raise ValueError("ScaleEvent requires bool event_activity [B,T,N] aligned with teacher")
            # Use observed activity: a deliberately dropped frame is entirely inactive.
            if event_dropout_mask is not None:
                activity = activity & ~event_dropout_mask.unsqueeze(-1)
            # Inactive weight stays 1; alpha=0 preserves the original hard mask.
            alpha = float(_value(h_config, "activity_active_weight", 0.0))
            h_activity_weights = (~activity) if alpha == 0.0 else torch.where(
                activity, alpha, 1.0,
            )
            h_loss_mask = h_activity_weights if h_loss_mask is None else h_activity_weights * h_loss_mask
            z_loss_mask = activity if z_loss_mask is None else activity * z_loss_mask

        observation_mask = None
        observation_mask_metrics = {}
        observation_config = _value(self.training_config, "observation_mask", {})
        if self.model.training and bool(_value(observation_config, "enabled", False)):
            if event_dropout_mask is not None or bool(
                _value(_value(self.config, "dataset"), "activity_mask", False)
            ):
                raise ValueError("Observation mask cannot be combined with event dropout or activity masks")
            representation = _value(_value(self.config, "dataset"), "representation")
            # _stream_forward has already joined Random and Stream clips here.
            # Keep the source batch and RGB teacher unchanged, including all
            # target tokens and their original equal loss weights.
            events, observation_mask, observation_mask_metrics = apply_observation_mask(
                events, config=observation_config,
                normalize_mean=_value(representation, "normalize_mean"),
                normalize_std=_value(representation, "normalize_std"),
            )

        with self._autocast():
            # Every randomly sampled clip starts from an empty state. Since every sample in
            # DSECSequenceDataset belongs to exactly one sequence, state cannot cross a boundary.
            outputs = (self.ddp(events, state=state) if self.ddp is not None
                       else self._forward_student(events, state=state))
            if not isinstance(outputs, Mapping) or "z" not in outputs or "h" not in outputs:
                raise TypeError("EventStateModel.forward_sequence() must return z and h tensors")
            z = outputs["z"]
            h = outputs["h"]
            z_prediction = (outputs["z_prediction"] if self.ddp is not None
                            else self.model.project_z(z) if z_enabled else None)
            h_prediction = (outputs["h_prediction"] if self.ddp is not None
                            else self.model.project_h(h) if h_enabled else None)

        # Disabled objectives remain visible as diagnostics, but their
        # projectors must not receive zero gradients (AdamW would otherwise
        # decay parameters belonging to an intentionally inactive branch).
        with torch.no_grad(), self._autocast():
            if z_prediction is None:
                z_prediction = self.model.project_z(z.detach())
            if h_prediction is None:
                h_prediction = self.model.project_h(h.detach())
        for name, tensor in (
            ("z", z),
            ("h", h),
            ("z_prediction", z_prediction),
            ("h_prediction", h_prediction),
        ):
            if not isinstance(tensor, Tensor) or tensor.ndim != 4:
                raise ValueError(f"{name} must have shape [B, T, N, D]")
        if z_prediction.shape != teacher_features.shape:
            raise ValueError(
                f"z projection {z_prediction.shape} does not match teacher {teacher_features.shape}"
            )
        if h_prediction.shape != teacher_features.shape:
            raise ValueError(
                f"h projection {h_prediction.shape} does not match teacher {teacher_features.shape}"
            )

        if h_enabled:
            h_components = self._loss_components(
                self.h_distillation_loss,
                h_prediction,
                teacher_features,
                mask=h_loss_mask,
            )
        else:
            with torch.no_grad():
                h_components = self._loss_components(
                    self.h_distillation_loss, h_prediction, teacher_features
                )
        if z_enabled:
            z_components = self._loss_components(
                self.z_distillation_loss,
                z_prediction,
                teacher_features,
                mask=z_loss_mask,
            )
        else:
            with torch.no_grad():
                z_components = self._loss_components(
                    self.z_distillation_loss, z_prediction, teacher_features
                )

        active_losses: list[Tensor] = []
        if h_enabled:
            active_losses.append(h_components["loss"])
        if z_enabled:
            active_losses.append(
                float(_value(z_config, "weight", 1.0)) * z_components["loss"]
            )
        memory_metrics = {}
        memory_config = _value(self.loss_config, "memory")
        if memory_config is not None or "memory_logits" in outputs:
            if memory_config is None or "memory_logits" not in outputs or not h_enabled:
                raise ValueError("Selective memory requires gate outputs, loss.memory and y distillation")
            gate_loss, memory_metrics = memory_gate_loss(
                outputs, teacher_features, self.model.project_h, **memory_config
            )
            active_losses.append(gate_loss)
        total_loss = torch.stack(active_losses).sum()

        z_diagnostic = z if z.shape == teacher_features.shape else z_prediction
        h_diagnostic = h if h.shape == teacher_features.shape else h_prediction
        with torch.no_grad():
            z_frame_cosine = frame_cosine(z_diagnostic.detach(), teacher_features)
            h_frame_cosine = frame_cosine(h_diagnostic.detach(), teacher_features)
            z_projected_frame_cosine = frame_cosine(
                z_prediction.detach(), teacher_features
            )
            h_projected_frame_cosine = frame_cosine(
                h_prediction.detach(), teacher_features
            )
            if memory_metrics:
                # The existing h interface exposes the final student readout y.
                memory_metrics["y_distill_loss"] = h_components["loss"].detach()
                memory_metrics["y_projected_cosine"] = h_projected_frame_cosine.mean()
            if getattr(self.teacher, "sequence_teacher", False):
                # 384-d student and 768-d teacher have no raw cosine metric.
                # Do not mislabel an untrained z projector as raw z similarity.
                z_frame_cosine = torch.full_like(z_projected_frame_cosine, float("nan"))
                h_frame_cosine = torch.full_like(h_projected_frame_cosine, float("nan"))
        return {
            "loss": total_loss,
            "teacher_history_metrics": getattr(self.teacher, "history_metrics", {}),
            "activity_fraction": (
                activity.float().mean()
                if bool(_value(_value(self.config, "dataset"), "activity_mask", False))
                else None
            ),
            "z": z,
            "h": h,
            "z_prediction": z_prediction,
            "h_prediction": h_prediction,
            "teacher": teacher_features,
            "state": outputs.get("state"),
            "z_components": z_components,
            "h_components": h_components,
            "z_frame_cosine": z_frame_cosine,
            "h_frame_cosine": h_frame_cosine,
            "z_projected_frame_cosine": z_projected_frame_cosine,
            "h_projected_frame_cosine": h_projected_frame_cosine,
            "event_dropout_mask": event_dropout_mask,
            "observation_mask": observation_mask,
            "observation_mask_metrics": observation_mask_metrics,
            "memory_metrics": memory_metrics,
        }

    def _component_gradient_norms(self) -> dict[str, float]:
        values: dict[str, float] = {}
        for attribute, label in (
            ("event_encoder", "event_encoder"),
            ("temporal_model", "temporal"),
            ("selective_memory", "selective_memory"),
            ("h_projector", "h_projector"),
            ("z_projector", "z_projector"),
        ):
            module = getattr(self.model, attribute, None)
            if isinstance(module, nn.Module):
                values[label] = global_gradient_norm(module.parameters())
        # With a zero-initialized residual gain, the temporal norm on update 1
        # can come entirely from alpha. Track the LSTM weights separately.
        temporal = getattr(self.model, "temporal_model", None)
        if isinstance(temporal, FourStageLSTM) and temporal.skip_scale is not None:
            values["lstm"] = global_gradient_norm(
                p for stage in temporal.stages for p in stage.lstm.parameters()
            )
        return values

    def train_optimizer_step(
        self,
        iterator: CyclingDataIterator | None,
        stream_iterator: CyclingDataIterator | None = None,
    ) -> dict[str, float]:
        if self.optimizer is None or self.scheduler is None:
            raise RuntimeError("Training requires optimizer and scheduler components")
        self.model.train()
        if self.teacher is not None:
            self.teacher.eval()
        accumulation = int(_value(self.training_config, "gradient_accumulation", 1))
        if accumulation <= 0:
            raise ValueError("training.gradient_accumulation must be positive")
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start_time = time.perf_counter()
        meters: dict[str, WeightedMean] = {}
        samples = 0
        frames = 0

        sampling = _value(self.training_config, "sampling", {})
        random_weight = float(_value(sampling, "random_weight", 1.0))
        stream_weight = float(_value(sampling, "stream_weight", 1.0))
        sources = [
            ("random", iterator, random_weight),
            ("stream", stream_iterator, stream_weight),
        ]
        sources = [
            source for source in sources
            if source[1] is not None and source[2] > 0
        ]
        total_source_weight = sum(source[2] for source in sources)
        if not sources or total_source_weight <= 0:
            raise ValueError("At least one training source must have positive weight")

        joined = str(_value(sampling, 'batching', 'separate')) == 'joined'
        if joined:
            if iterator is None or stream_iterator is None or random_weight != stream_weight or random_weight <= 0:
                raise ValueError('Joined Hybrid requires both branches with equal positive weights')
            sources = [('joined', stream_iterator, total_source_weight)]

        for source_name, source_iterator, source_weight in sources * accumulation:
            assert source_iterator is not None
            previous_epoch = source_iterator.epoch
            batch = self._move_batch(next(source_iterator))
            if source_name in ("stream", "joined") and source_iterator.epoch != previous_epoch:
                self._stream_state_bank.clear()
                self._previous_stream_names.clear()
            if joined:
                if bool(_value(_value(self.training_config, 'event_dropout', {}), 'enabled', False)):
                    raise ValueError('Joined Hybrid event dropout is not implemented')
                random_batch = self._move_batch(next(iterator))
                event_dropout_mask = None
                result = self._stream_forward(batch, event_dropout_mask=None, random_batch=random_batch)
                # Accounting uses the actual merged shape; keep source fields for event counts.
                batch = dict(batch, events=torch.cat((batch['events'], random_batch['events']), dim=0))
                if 'event_counts' in batch:
                    batch['event_counts'] = torch.cat((batch['event_counts'], random_batch['event_counts']), dim=0)
            else:
                batch, event_dropout_mask = self._apply_training_event_dropout(batch)
                result = (
                    self._stream_forward(batch, event_dropout_mask=event_dropout_mask)
                    if source_name == "stream"
                    else self._forward_objectives(batch, event_dropout_mask=event_dropout_mask)
                )
            normalized_weight = source_weight / total_source_weight
            scaled_loss = result["loss"] * normalized_weight / accumulation
            if self.distributed:
                # A shard can have a short final stream batch. Weight gradients
                # by actual clips, rather than giving a small rank equal weight.
                count = torch.tensor(float(batch["events"].shape[0]), device=self.device)
                torch.distributed.all_reduce(count)
                scaled_loss = scaled_loss * (batch["events"].shape[0] * self.world_size / count)
            if self.scaler is None:
                scaled_loss.backward()
            else:
                self.scaler.scale(scaled_loss).backward()

            batch_size, sequence_length = batch["events"].shape[:2]
            samples += batch_size
            frames += batch_size * sequence_length
            batch_metrics = {
                "loss": result["loss"],
                "h_distill_loss": result["h_components"]["loss"],
                "z_distill_loss": result["z_components"]["loss"],
                "h_cosine": result["h_frame_cosine"].mean(),
                "z_cosine": result["z_frame_cosine"].mean(),
                "h_projected_cosine": result["h_projected_frame_cosine"].mean(),
                "z_projected_cosine": result["z_projected_frame_cosine"].mean(),
            }
            batch_metrics.update(result.get("teacher_history_metrics", {}))
            batch_metrics.update(result.get("observation_mask_metrics", {}))
            batch_metrics.update(result.get("memory_metrics", {}))
            if event_dropout_mask is not None:
                batch_metrics["event_dropout_fraction"] = (
                    event_dropout_mask.float().mean()
                )
                if bool(event_dropout_mask.any()):
                    batch_metrics["h_projected_cosine_dropped"] = result[
                        "h_projected_frame_cosine"
                    ][event_dropout_mask].mean()
                observed_mask = ~event_dropout_mask
                if bool(observed_mask.any()):
                    batch_metrics["h_projected_cosine_observed"] = result[
                        "h_projected_frame_cosine"
                    ][observed_mask].mean()
            if result.get("activity_fraction") is not None:
                batch_metrics["active_patch_fraction"] = result["activity_fraction"]
            for branch in ("h", "z"):
                for name, value in result[f"{branch}_components"].items():
                    if name != "loss":
                        batch_metrics[f"{branch}_{name}_loss"] = value
            if "event_counts" in batch:
                valid_counts = batch["event_counts"][batch["event_counts"] >= 0]
                if valid_counts.numel():
                    batch_metrics["event_count"] = valid_counts.float().mean()
            for name, value in batch_metrics.items():
                meters.setdefault(name, WeightedMean()).update(value, normalized_weight)
                meters.setdefault(
                    f"{source_name}/{name}", WeightedMean()
                ).update(value, batch_size)

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        gradient_norms = self._component_gradient_norms()
        total_gradient_norm = global_gradient_norm(self.model.parameters())
        clip_value = float(_value(self.training_config, "gradient_clip", 0.0))
        if clip_value > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_value)
        learning_rates = [float(group["lr"]) for group in self.optimizer.param_groups]
        optimizer_updated = True
        if self.scaler is None:
            self.optimizer.step()
        else:
            scale_before = float(self.scaler.get_scale())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            optimizer_updated = float(self.scaler.get_scale()) >= scale_before
        if optimizer_updated:
            self.scheduler.step()
            self.global_step += 1

        elapsed = max(time.perf_counter() - start_time, 1e-9)
        metrics = {name: meter.mean for name, meter in meters.items()}
        metrics.update(
            {
                "grad_norm": total_gradient_norm,
                "optimizer_step_skipped": float(not optimizer_updated),
                "samples_per_second": samples / elapsed,
                "frames_per_second": frames / elapsed,
                "clips_per_update": samples,
                "frames_per_update": frames,
            }
        )
        if joined:
            metrics['joined_batch_size_per_gpu'] = int(batch['events'].shape[0])
        skip_scale = getattr(getattr(self.model, "temporal_model", None), "skip_scale", None)
        if isinstance(skip_scale, Tensor) and skip_scale.numel() == 1:
            metrics["skip_alpha"] = float(skip_scale.detach())
        for name, norm in gradient_norms.items():
            metrics[f"grad_norm/{name}"] = norm
        for index, (group, learning_rate) in enumerate(
            zip(self.optimizer.param_groups, learning_rates)
        ):
            group_name = str(group.get("group_name", index))
            metrics[f"learning_rate/{group_name}"] = learning_rate
        if self.device.type == "cuda":
            metrics["gpu_memory_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        if self.distributed:
            # Loss diagnostics are rank means; throughput uses total work / slowest rank.
            if self.device.type == "cuda":
                peak = torch.tensor(metrics["gpu_memory_mb"], device=self.device)
                torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)
                metrics["gpu_memory_max_mb"] = float(peak)
            names = sorted(metrics)
            packed = torch.tensor([metrics[n] for n in names], device=self.device, dtype=torch.float64)
            torch.distributed.all_reduce(packed)
            metrics = {n: float(v / self.world_size) for n, v in zip(names, packed.tolist())}
            timing = torch.tensor(elapsed, device=self.device, dtype=torch.float64)
            torch.distributed.all_reduce(timing, op=torch.distributed.ReduceOp.MAX)
            for name in ("clips_per_update", "frames_per_update"):
                metrics[name] *= self.world_size
            metrics["samples_per_second"] = metrics["clips_per_update"] / float(timing)
            metrics["frames_per_second"] = metrics["frames_per_update"] / float(timing)
            metrics["world_size"] = self.world_size
        self.input_frames_seen += int(metrics["frames_per_update"])
        self.optimizer_attempts += 1
        metrics["input_frames_seen"] = self.input_frames_seen
        metrics["optimizer_attempts"] = self.optimizer_attempts
        return metrics

    @torch.inference_mode()
    def validate(self, *, max_batches: int | None = None) -> dict[str, float]:
        if self.validation_loader is None:
            raise RuntimeError("Validation is disabled for this train-only run")
        self.model.eval()
        if self.teacher is not None:
            self.teacher.eval()
        meters: dict[str, WeightedMean] = {}
        event_analysis = EventCountAnalysis()
        seen_batches = 0
        temporal_state = None
        active_sequence: str | None = None
        for batch in self.validation_loader:
            if max_batches is not None and seen_batches >= max_batches:
                break
            batch = self._move_batch(batch)
            batch_size = int(batch["events"].shape[0])
            frame_weight = batch_size * int(batch["events"].shape[1])
            if batch_size != 1:
                raise ValueError(
                    "Streaming validation requires validation batch_size=1"
                )
            sequence_field = batch.get("sequence_name")
            if not isinstance(sequence_field, (list, tuple)) or len(sequence_field) != 1:
                raise ValueError("Validation batches must contain one sequence_name")
            sequence_name = str(sequence_field[0])
            start_field = batch.get("is_sequence_start")
            end_field = batch.get("is_sequence_end")
            if not isinstance(start_field, Tensor) or not isinstance(end_field, Tensor):
                raise ValueError("Validation batches must contain sequence boundary flags")
            is_sequence_start = bool(start_field.item())
            is_sequence_end = bool(end_field.item())
            if active_sequence != sequence_name:
                if not is_sequence_start:
                    raise ValueError(
                        f"Sequence {sequence_name!r} did not begin at its first validation clip"
                    )
                temporal_state = None
                active_sequence = sequence_name
            elif is_sequence_start:
                raise ValueError(f"Sequence {sequence_name!r} restarted without a boundary")

            result = self._forward_objectives(batch, state=temporal_state)
            temporal_state = result["state"]
            values = {
                "loss": result["loss"],
                "h_distill_loss": result["h_components"]["loss"],
                "z_distill_loss": result["z_components"]["loss"],
                "h_cosine": result["h_frame_cosine"].mean(),
                "z_cosine": result["z_frame_cosine"].mean(),
                "h_projected_cosine": result["h_projected_frame_cosine"].mean(),
                "z_projected_cosine": result["z_projected_frame_cosine"].mean(),
            }
            values.update(result.get("memory_metrics", {}))
            if result.get("activity_fraction") is not None:
                values["active_patch_fraction"] = result["activity_fraction"]
            for branch in ("h", "z"):
                for name, value in result[f"{branch}_components"].items():
                    if name != "loss":
                        values[f"{branch}_{name}_loss"] = value
            for name, value in values.items():
                meters.setdefault(name, WeightedMean()).update(value, frame_weight)
            if "event_counts" in batch:
                event_analysis.update(
                    batch["event_counts"],
                    result["z_frame_cosine"],
                    result["h_frame_cosine"],
                    result["z_projected_frame_cosine"],
                    result["h_projected_frame_cosine"],
                )
            if is_sequence_end:
                temporal_state = None
                active_sequence = None
            seen_batches += 1
        if seen_batches == 0:
            raise RuntimeError("Validation dataloader produced no batches")

        metrics = {f"val/{name}": meter.mean for name, meter in meters.items()}
        threshold_config = _value(_value(self.config, "evaluation", {}), "event_count_thresholds")
        thresholds = None
        if threshold_config is not None:
            if len(threshold_config) != 2:
                raise ValueError("evaluation.event_count_thresholds must contain two values")
            thresholds = (float(threshold_config[0]), float(threshold_config[1]))
        metrics.update(
            {f"val/{name}": value for name, value in event_analysis.compute(thresholds).items()}
        )
        return metrics

    def _save(self, path: Path, data_state: Mapping[str, Any]) -> Path:
        if self.optimizer is None or self.scheduler is None:
            raise RuntimeError("Checkpoint saving requires optimizer and scheduler components")
        if self.distributed:
            from .checkpoint import _rng_state
            ranks = [None] * self.world_size
            torch.distributed.all_gather_object(ranks, dict(data=dict(data_state), rng=_rng_state()))
            data_state = dict(world_size=self.world_size, ranks=ranks)
        if self.rank != 0:
            torch.distributed.barrier()
            return path
        result = save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            global_step=self.global_step,
            best_validation_loss=self.best_validation_loss,
            data_state=data_state,
            config=self.checkpoint_config,
        )
        if self.distributed:
            torch.distributed.barrier()
        return result

    def _training_data_state(
        self,
        random_iterator: CyclingDataIterator | None,
        stream_iterator: CyclingDataIterator | None,
    ) -> dict[str, Any]:
        def cpu_state(value: Any) -> Any:
            if isinstance(value, Tensor):
                return value.detach().cpu()
            if isinstance(value, tuple):
                return tuple(cpu_state(item) for item in value)
            if isinstance(value, list):
                return [cpu_state(item) for item in value]
            if isinstance(value, Mapping):
                return {key: cpu_state(item) for key, item in value.items()}
            return value

        return {
            "input_frames_seen": self.input_frames_seen,
            "optimizer_attempts": self.optimizer_attempts,
            "random": (
                None if random_iterator is None else random_iterator.state_dict()
            ),
            "stream": (
                None if stream_iterator is None else stream_iterator.state_dict()
            ),
            "stream_state_bank": cpu_state(self._stream_state_bank),
        }

    def fit(self) -> None:
        if self.train_loader is None and self.stream_loader is None:
            raise RuntimeError("Training requires at least one train dataloader")
        if self.optimizer is None or self.scheduler is None:
            raise RuntimeError("Training requires optimizer and scheduler components")
        max_steps = int(_value(self.training_config, "max_steps"))
        if self.global_step >= max_steps:
            print(
                f"Checkpoint is already at step {self.global_step}, "
                f"max_steps={max_steps}; nothing to do.",
                flush=True,
            )
            return
        restored = self._restored_data_state
        random_state = restored.get("random", restored) if restored else None
        stream_state = restored.get("stream") if restored else None
        iterator = (
            CyclingDataIterator(
                self.train_loader,
                seed=int(_value(self.config, "seed", 0)),
                state=random_state,
            )
            if self.train_loader is not None
            else None
        )
        stream_iterator = (
            CyclingDataIterator(
                self.stream_loader,
                seed=int(_value(self.config, "seed", 0)) + 10_000,
                state=stream_state,
            )
            if self.stream_loader is not None
            else None
        )
        restored_bank = restored.get("stream_state_bank", {}) if restored else {}
        if isinstance(restored_bank, Mapping):
            self._stream_state_bank = {
                str(name): self._move_state(state)
                for name, state in restored_bank.items()
            }
            self._previous_stream_names = set(self._stream_state_bank)
        log_every = int(_value(self.training_config, "log_every", 20))
        validation_enabled = bool(
            _value(self.training_config, "validation_enabled", True)
        )
        if validation_enabled and self.validation_loader is None:
            raise RuntimeError("training.validation_enabled=true requires a validation loader")
        validate_every = int(_value(self.training_config, "validate_every", 1000))
        checkpoint_every = int(_value(self.training_config, "checkpoint_every", 1000))
        validation_batches_value = _value(self.training_config, "validation_batches", None)
        validation_batches = (
            None if validation_batches_value is None else int(validation_batches_value)
        )
        last_validation_step = -1
        last_checkpoint_step = -1

        while self.global_step < max_steps:
            metrics = self.train_optimizer_step(iterator, stream_iterator)
            if metrics.get("optimizer_step_skipped", 0.0):
                overflow = {
                    "train/optimizer_step_skipped": metrics["optimizer_step_skipped"],
                }
                self.logger.scalars(overflow, self.global_step)
                self.logger.console("train_overflow", self.global_step, overflow)
                self.logger.flush()
                continue
            if self.global_step % log_every == 0 or self.global_step in (1, max_steps):
                logged = {f"train/{name}": value for name, value in metrics.items()}
                self.logger.scalars(logged, self.global_step)
                self.logger.console("train", self.global_step, metrics)
            if validation_enabled and (
                self.global_step % validate_every == 0 or self.global_step == max_steps
            ):
                validation = self.validate(max_batches=validation_batches)
                self.logger.scalars(validation, self.global_step)
                self.logger.console("validation", self.global_step, validation)
                validation_loss = validation["val/loss"]
                if math.isfinite(validation_loss) and validation_loss < self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    self._save(
                        self.checkpoint_directory / "best.pt",
                        self._training_data_state(iterator, stream_iterator),
                    )
                last_validation_step = self.global_step
            if self.global_step % checkpoint_every == 0 or self.global_step == max_steps:
                self._save(
                    self.checkpoint_directory / f"step_{self.global_step:08d}.pt",
                    self._training_data_state(iterator, stream_iterator),
                )
                last_checkpoint_step = self.global_step
            self.logger.flush()

        if validation_enabled and last_validation_step != self.global_step:
            validation = self.validate(max_batches=validation_batches)
            self.logger.scalars(validation, self.global_step)
        if last_checkpoint_step != self.global_step:
            self._save(
                self.checkpoint_directory / f"step_{self.global_step:08d}.pt",
                self._training_data_state(iterator, stream_iterator),
            )
        self.logger.write_metrics_json("training_summary.json", dict(
            successful_updates=self.global_step, optimizer_attempts=self.optimizer_attempts,
            input_frames_seen=self.input_frames_seen, world_size=self.world_size,
            optimizer_skips=self.optimizer_attempts - self.global_step))
