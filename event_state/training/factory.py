"""Hydra-configured factories for the Phase 0/1 runtime."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .data import DataLoaders, build_dataloaders, build_validation_dataloader
from .observation_mask import validate_observation_mask_config
from .optim import WarmupCosineScheduler, build_optimizer
from .warm_start import initialize_student


def _value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def resolve_device(requested: str | None) -> torch.device:
    requested = "auto" if requested is None else str(requested)
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_selective_memory(config: Any) -> None:
    model = _value(config, "model")
    dataset = _value(config, "dataset")
    loss = _value(config, "loss")
    enabled = _value(_value(model, "selective_memory"), "enabled", False)
    gates = _value(loss, "memory")
    if type(enabled) is not bool or enabled != (gates is not None):
        raise ValueError("Use experiment=selective_memory to enable both model and memory loss")
    if not enabled:
        return
    temporal_type = _value(_value(model, "temporal"), "type")
    if temporal_type not in {"identity", "lstm", "patchwise_lstm", "four_stage_lstm"}:
        raise ValueError("Selective memory requires an identity or patchwise LSTM backbone")
    if (not _value(_value(loss, "h_distill"), "enabled")
            or _value(_value(loss, "z_objective"), "type") != "none"
            or _value(loss, "kind", "dense") != "dense" or _value(dataset, "activity_mask", False)):
        raise ValueError("Selective memory requires dense y distillation via h_distill only")
    if _value(_value(config, "teacher"), "type") != "dinov3_vits16":
        raise ValueError("Selective memory requires the DINOv3 image teacher")
    if int(_value(dataset, "sequence_length")) < 2:
        raise ValueError("Selective memory gate supervision requires at least two windows per clip")
    representation = _value(dataset, "representation")
    mean = _value(representation, "normalize_mean")
    std = _value(representation, "normalize_std")
    if (_value(representation, "type") != "gep_rgb"
            or mean is None or std is None or len(mean) != 3 or len(std) != 3
            or any(not math.isfinite(float(x)) for x in (*mean, *std))
            or any(float(x) <= 0 for x in std)):
        raise ValueError("Selective memory requires gep_rgb with finite mean and positive std")
    for key, low, high in (
        ("read_weight", 0, math.inf), ("write_weight", 0, math.inf),
        ("margin", 0, 2), ("min_cosine", -1, 1), ("stability", -1, 1),
    ):
        value = _value(gates, key)
        if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"loss.memory.{key} must be finite and in [{low}, {high}]")


def validate_config(config: Any) -> None:
    dataset = _value(config, "dataset")
    model = _value(config, "model")
    teacher = _value(config, "teacher")
    loss = _value(config, "loss")
    training = _value(config, "training")
    scheduler = _value(config, "scheduler")
    representation = _value(dataset, "representation")
    event_encoder = _value(model, "event_encoder")
    temporal = _value(model, "temporal")
    projector = _value(model, "projector")

    representation_type = str(_value(representation, "type", "gep_rgb"))
    _validate_selective_memory(config)
    loss_kind = str(_value(loss, "kind", "dense"))
    if loss_kind not in {"dense", "scale_event", "cosine_relation"}:
        raise ValueError("loss.kind must be dense, scale_event or cosine_relation")
    activity_enabled = bool(_value(dataset, "activity_mask", False))
    if loss_kind == "cosine_relation":
        from event_state.losses.cosine_relation import CosineRelationDistillationLoss

        if activity_enabled:
            raise ValueError("cosine_relation requires dataset.activity_mask=false")
        CosineRelationDistillationLoss(
            cosine_weight=float(_value(_value(loss, "h_distill"), "cosine_weight", 1.0)),
            mse_weight=float(_value(_value(loss, "h_distill"), "mse_weight", 0.0)),
            intra_weight=float(_value(loss, "intra_weight", 0.0)),
            cross_weight=float(_value(loss, "cross_weight", 0.0)),
            row_chunk_size=_value(loss, "gram_row_chunk_size", 128),
            gradient_diagnostics=_value(loss, "relation_gradient_diagnostics", False),
        )
    h_activity_alpha = float(_value(_value(loss, "h_distill"), "activity_active_weight", 0.0))
    if not math.isfinite(h_activity_alpha) or not 0 <= h_activity_alpha <= 1:
        raise ValueError("h_distill.activity_active_weight must be finite and in [0, 1]")
    if h_activity_alpha != 0 and (not activity_enabled or loss_kind != "dense"):
        raise ValueError("Nonzero h activity weight requires activity_mask and dense loss")
    if loss_kind == "scale_event" and not activity_enabled:
        raise ValueError("ScaleEvent loss requires dataset.activity_mask")
    if activity_enabled:
        if str(_value(dataset, "name", "dsec")) not in {"dsec", "m3ed"} or representation_type != "gep_rgb":
            raise ValueError("ScaleEvent activity requires DSEC or M3ED with gep_rgb")
        if int(_value(teacher, "patch_size", 16)) != 16:
            raise ValueError("ScaleEvent activity requires patch size 16")
        if any(int(_value(dataset, key)) % 16 for key in ("input_height", "input_width")):
            raise ValueError("ScaleEvent input dimensions must be multiples of 16")
    dense_protocol = _value(dataset, "dense_evaluation_protocol")
    if _value(dataset, "common_stage1", False):
        from omegaconf import OmegaConf
        from event_state.dense.protocol import pretraining_audit_config
        from event_state.dense.common_protocol import audit_common
        audit_common(pretraining_audit_config(config, to_plain=lambda value:
            OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value))
    if dense_protocol:
        from omegaconf import OmegaConf
        from event_state.dense.protocol import (
            audit_pretraining, load_protocol, pretraining_audit_config,
        )

        plain = pretraining_audit_config(
            config,
            to_plain=lambda value: (
                OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
            ),
        )
        protocol = load_protocol(str(dense_protocol))
        if set(plain["dataset"].get("train_sequences") or []) != set(protocol["splits"]["train"]):
            raise ValueError("Dense-probe pretraining requires exactly the published training sequences")
        provenance = plain["dataset"].get("normalization_provenance", {})
        for key in ("normalize_mean", "normalize_std"):
            if provenance.get(key) != plain["dataset"]["representation"].get(key):
                raise ValueError("Dense-probe normalization provenance/coefficients differ")
        audit_pretraining(plain, protocol, statistics_sequences=provenance.get("sequences"))
    strict_joint = str(_value(dataset, "pretraining_protocol", "")) == "dsec_joint_clean"
    if not dense_protocol and (
        (activity_enabled and str(_value(dataset, "name", "dsec")) == "dsec") or strict_joint
    ):
        import yaml

        from event_state.data.split_guard import (
            validate_joint_dsec_split, validate_official_dsec_pretraining,
        )

        manifests = Path(__file__).resolve().parents[2] / "tools" / "manifests"
        with (manifests / "dsec_det_official_split.yaml").open() as handle:
            detection_split = yaml.safe_load(handle)
        with (manifests / "dsec_semantic_split.yaml").open() as handle:
            semantic_split = yaml.safe_load(handle)
        if strict_joint:
            validate_joint_dsec_split(
                _value(dataset, "train_sequences"), _value(dataset, "val_sequences"),
                detection_split, semantic_split,
            )
        else:
            validate_official_dsec_pretraining(
                _value(dataset, "train_sequences"), _value(dataset, "val_sequences"),
                detection_split, semantic_split,
                validation_enabled=bool(_value(training, "validation_enabled", True)),
            )
    if not dense_protocol and str(_value(dataset, "name", "dsec")) == "m3ed" and (
        activity_enabled or str(_value(dataset, "pretraining_protocol", "")) == "m3ed_activity"
    ):
        import yaml

        manifest = Path(__file__).resolve().parents[2] / "tools/manifests/m3ed_downstream_split.yaml"
        split = yaml.safe_load(manifest.read_text())["semantic"]
        for key, role in (("train_sequences", "train"), ("val_sequences", "validation")):
            actual = list(_value(dataset, key) or [])
            if len(actual) != len(set(actual)) or set(actual) != set(split[role]):
                raise ValueError(f"M3ED activity requires the established {role} sequence split")
    if representation_type == "gep_rgb":
        expected_channels = 3
    elif representation_type == "voxel_grid":
        if not bool(_value(representation, "polarity_split", True)):
            raise ValueError("Phase 0/1 voxel_grid requires polarity_split=true")
        expected_channels = 2 * int(_value(representation, "event_bins", 10))
    else:
        raise ValueError("dataset.representation.type must be gep_rgb or voxel_grid")
    declared_channels = int(_value(representation, "channels", expected_channels))
    if declared_channels != expected_channels:
        raise ValueError(
            f"dataset.representation.channels={declared_channels} but "
            f"{representation_type} produces {expected_channels} channels"
        )
    encoder_channels = int(_value(event_encoder, "in_channels"))
    if encoder_channels != expected_channels:
        raise ValueError(
            f"model.event_encoder.in_channels={encoder_channels} but "
            f"{representation_type} produces {expected_channels} channels"
        )
    patch_init = str(_value(event_encoder, "patch_init", "pretrained"))
    if encoder_channels != 3 and patch_init == "pretrained":
        raise ValueError(
            "A non-RGB event encoder cannot copy the 3-channel patch embedding; "
            "set model.event_encoder.patch_init=random or rgb_mean"
        )

    height = int(_value(dataset, "input_height"))
    width = int(_value(dataset, "input_width"))
    histogram = _value(representation, "temporal_interpolation", "linear") == "none"
    if histogram:
        if (_value(dataset, "event_cache_dir") or bool(_value(teacher, "cache_features", False))
                or bool(_value(_value(dataset, "augmentation", {}), "enabled", False))
                or _value(dataset, "event_resize_mode") != "sum_pool"):
            raise ValueError("Histogram training requires online events/teacher, sum_pool and no augmentation")
    content_h = int(_value(dataset, "content_height", height))
    content_w = int(_value(dataset, "content_width", width))
    if not (0 < content_h <= height and 0 < content_w <= width):
        raise ValueError("Content dimensions must fit within model input dimensions")
    if (content_h, content_w) != (height, width):
        if bool(_value(teacher, "cache_features", False)) or bool(_value(dataset, "activity_mask", False)):
            raise ValueError("Padded content requires online teacher and no activity mask")
    patch_size = int(_value(teacher, "patch_size", 16))
    if height % patch_size or width % patch_size:
        raise ValueError("Input height and width must be divisible by the teacher patch size")
    teacher_dim = int(_value(teacher, "embedding_dim", 384))
    if int(_value(projector, "output_dim")) != teacher_dim:
        raise ValueError("model.projector.output_dim must match teacher.embedding_dim")
    if int(_value(temporal, "output_dim")) != int(_value(projector, "input_dim")):
        raise ValueError("temporal.output_dim must match projector.input_dim")
    if not bool(_value(teacher, "frozen", True)):
        raise ValueError("Phase 0/1 requires teacher.frozen=true")
    if not bool(_value(teacher, "pretrained", True)):
        raise ValueError("A randomly initialized RGB teacher is not a valid distillation target")
    video_teacher = _value(teacher, "type") == "vjepa2_1_vit_base_384"
    if video_teacher:
        from event_state.causal_rgb import validate_context
        input_mode = _value(teacher, "input_mode", "video")
        validate_context(input_mode, int(_value(teacher, "context_frames", 8)), _value(teacher, "sample_fps"))
        if bool(_value(teacher, "cache_features", False)):
            raise ValueError("V-JEPA targets cannot use DINO feature caches")
        feature = "image_last_layer" if input_mode == "image" else "trailing_last_tubelet"
        if _value(teacher, "feature") != feature or teacher_dim != 768 or patch_size != 16:
            raise ValueError(f"V-JEPA ViT-B requires {feature}, 768 channels and patch16")
        if bool(_value(_value(dataset, "augmentation"), "enabled", False)):
            raise ValueError("Initial causal video teacher supports no augmentation")
        if (_value(_value(loss, "z_objective"), "type", "none") != "none"
                or loss_kind != "dense" or activity_enabled
                or not bool(_value(_value(loss, "h_distill"), "enabled", False))):
            raise ValueError("Initial V-JEPA experiment requires dense h-only distillation")
        if bool(_value(_value(training, "event_dropout"), "enabled", False)):
            raise ValueError("Initial V-JEPA experiment requires event dropout disabled")
        if int(_value(teacher, "micro_batch_size", 1)) < 1:
            raise ValueError("teacher.micro_batch_size must be positive")
        for key in ("checkpoint", "repository", "revision", "checkpoint_sha256"):
            if not _value(teacher, key):
                raise ValueError(f"V-JEPA requires explicit teacher.{key}")
        for key in ("checkpoint", "backend", "repository", "source"):
            if not _value(event_encoder, key):
                raise ValueError(f"Student DINO initialization must specify model.event_encoder.{key}")
    elif str(_value(teacher, "feature", "x_norm_patchtokens")) != "x_norm_patchtokens":
        raise ValueError("Phase 0/1 alignment requires DINOv3 x_norm_patchtokens")
    if str(_value(dataset, "event_window", "rgb_interval")) != "rgb_interval":
        raise ValueError("Phase 0/1 requires event_window=rgb_interval")
    event_window_fraction = float(_value(dataset, "event_window_fraction", 1.0))
    if not math.isfinite(event_window_fraction) or not 0.0 < event_window_fraction <= 1.0:
        raise ValueError("dataset.event_window_fraction must be finite and in (0,1]")
    if not bool(_value(dataset, "rectify_events", True)):
        raise ValueError("Phase 0/1 requires rectified events for RGB patch alignment")
    if str(_value(dataset, "image_directory", "aligned_event")) == "rectified":
        raise ValueError(
            "DSEC's native rectified RGB camera is not in event-camera coordinates; "
            "run tools/prepare_dsec.py and use image_directory=aligned_event"
        )
    image_mean = tuple(_value(teacher, "image_mean"))
    image_std = tuple(_value(teacher, "image_std"))
    if len(image_mean) != 3 or len(image_std) != 3 or any(float(item) <= 0 for item in image_std):
        raise ValueError("teacher image_mean/image_std must contain three values and positive std")

    augmentation = _value(dataset, "augmentation")
    cache_features = bool(_value(teacher, "cache_features", True))
    if cache_features and _value(teacher, "cache_dir") in (None, ""):
        raise ValueError(
            "teacher.cache_dir must be set when teacher.cache_features=true"
        )
    if cache_features and bool(_value(augmentation, "enabled", False)):
        raise ValueError(
            "Cached DINO features are incompatible with stochastic spatial augmentation"
        )

    h_config = _value(loss, "h_distill")
    z_config = _value(loss, "z_objective")
    h_enabled = bool(_value(h_config, "enabled", False))
    z_type = str(_value(z_config, "type", "none")).lower()
    validate_observation_mask_config(config)
    if loss_kind == "cosine_relation" and (not h_enabled or z_type != "none"):
        raise ValueError("cosine_relation comparison requires h distillation and z_objective.type=none")
    if z_type not in {"none", "direct_dino"}:
        raise NotImplementedError(
            "Phase 0/1 supports z_objective.type=none or direct_dino"
        )
    if not h_enabled and z_type == "none":
        raise ValueError("At least one of h distillation or direct z distillation must be enabled")
    h_weights = (
        float(_value(h_config, "cosine_weight", 0.0)),
        float(_value(h_config, "mse_weight", 0.0)),
    )
    z_weights = (
        float(_value(z_config, "cosine_weight", 0.0)),
        float(_value(z_config, "mse_weight", 0.0)),
    )
    z_scale = float(_value(z_config, "weight", 1.0))
    if any(weight < 0 for weight in (*h_weights, *z_weights, z_scale)):
        raise ValueError("Distillation weights must be non-negative")
    if loss_kind in {"dense", "cosine_relation"} and h_enabled and not any(h_weights):
        raise ValueError("Enabled h distillation requires a positive cosine or MSE weight")
    if z_type == "direct_dino" and ((loss_kind == "dense" and not any(z_weights)) or z_scale == 0):
        raise ValueError("Direct z distillation requires positive loss and objective weights")

    positive_fields = {
        "training.max_steps": int(_value(training, "max_steps")),
        "training.batch_size": int(_value(training, "batch_size")),
        "training.gradient_accumulation": int(
            _value(training, "gradient_accumulation", 1)
        ),
        "training.log_every": int(_value(training, "log_every", 1)),
        "training.validate_every": int(_value(training, "validate_every", 1)),
        "training.checkpoint_every": int(_value(training, "checkpoint_every", 1)),
        "dataset.sequence_length": int(_value(dataset, "sequence_length")),
    }
    invalid = [name for name, value in positive_fields.items() if value <= 0]
    if invalid:
        raise ValueError("These values must be positive: " + ", ".join(invalid))
    warmup_steps = int(_value(scheduler, "warmup_steps", 0))
    if warmup_steps < 0 or warmup_steps >= positive_fields["training.max_steps"]:
        raise ValueError("scheduler.warmup_steps must be in [0, training.max_steps)")
    if float(_value(training, "gradient_clip", 0.0)) < 0:
        raise ValueError("training.gradient_clip must be non-negative")
    sampling = _value(training, "sampling", {})
    sampling_mode = str(_value(sampling, "mode", "random")).lower()
    batching = str(_value(sampling, 'batching', 'separate'))
    if batching not in {'separate', 'joined'}:
        raise ValueError('Unknown Hybrid batching strategy')
    if batching == 'joined':
        if sampling_mode != 'mixed':
            raise ValueError('Joined batching requires mixed sampling')
        if (_value(sampling, 'random_batch_size') != _value(sampling, 'stream_batch_size') or
            float(_value(sampling, 'random_weight', 1)) != float(_value(sampling, 'stream_weight', 1))):
            raise ValueError('Joined batching requires equal branch sizes and weights')
        if activity_enabled or bool(_value(_value(training, 'event_dropout', {}), 'enabled', False)):
            raise ValueError('Joined batching does not support activity masks or temporal event dropout')
        if not bool(_value(teacher, 'cache_features', False)):
            raise ValueError('Joined batching currently requires cached image teacher features')
    if sampling_mode not in {"random", "stream", "mixed"}:
        raise ValueError("training.sampling.mode must be random, stream, or mixed")
    for name in ("random_batch_size", "stream_batch_size"):
        value = _value(sampling, name, None)
        if value is not None and int(value) <= 0:
            raise ValueError(f"training.sampling.{name} must be positive or null")
    active_weights = []
    if sampling_mode in {"random", "mixed"}:
        active_weights.append(float(_value(sampling, "random_weight", 1.0)))
    if sampling_mode in {"stream", "mixed"}:
        active_weights.append(float(_value(sampling, "stream_weight", 1.0)))
    if any(weight < 0 for weight in active_weights) or not any(active_weights):
        raise ValueError("Active training.sampling weights must be non-negative and nonzero")
    validation_batches = _value(training, "validation_batches", None)
    if validation_batches is not None and int(validation_batches) <= 0:
        raise ValueError("training.validation_batches must be positive or null")
    event_dropout = _value(training, "event_dropout", {})
    if bool(_value(event_dropout, "enabled", False)):
        probability = float(_value(event_dropout, "probability", 0.5))
        if not 0.0 < probability <= 1.0:
            raise ValueError("training.event_dropout.probability must be in (0,1]")
        lengths = tuple(
            int(value) for value in _value(event_dropout, "lengths", ())
        )
        if not lengths or any(value <= 0 for value in lengths):
            raise ValueError("training.event_dropout.lengths must contain positive integers")
        min_context = int(_value(event_dropout, "min_context_frames", 1))
        min_recovery = int(_value(event_dropout, "min_recovery_frames", 1))
        if min_context < 1:
            raise ValueError("training.event_dropout.min_context_frames must be positive")
        if min_recovery < 1:
            raise ValueError("training.event_dropout.min_recovery_frames must be positive")
        if max(lengths) + min_context + min_recovery > positive_fields[
            "dataset.sequence_length"
        ]:
            raise ValueError(
                "training.event_dropout block, context, and recovery do not fit "
                "dataset.sequence_length"
            )
        if float(_value(event_dropout, "h_dropped_weight", 1.0)) <= 0:
            raise ValueError("training.event_dropout.h_dropped_weight must be positive")
    evaluation = _value(config, "evaluation", {})
    evaluation_batches = _value(evaluation, "max_batches", None)
    if evaluation_batches is not None and int(evaluation_batches) <= 0:
        raise ValueError("evaluation.max_batches must be positive or null")
    thresholds = _value(evaluation, "event_count_thresholds", None)
    if thresholds is not None:
        if len(thresholds) != 2 or float(thresholds[0]) > float(thresholds[1]):
            raise ValueError(
                "evaluation.event_count_thresholds must be [low_max, high_min] in order"
            )


@dataclass(frozen=True)
class RuntimeComponents:
    model: nn.Module
    teacher: nn.Module | None
    dataloaders: DataLoaders
    optimizer: torch.optim.Optimizer
    scheduler: WarmupCosineScheduler
    h_distillation_loss: nn.Module
    z_distillation_loss: nn.Module
    device: torch.device


@dataclass(frozen=True)
class EvaluationComponents:
    model: nn.Module
    teacher: nn.Module | None
    validation_loader: Any
    h_distillation_loss: nn.Module
    z_distillation_loss: nn.Module
    device: torch.device


def _build_model(config: Any) -> nn.Module:
    from event_state.models import (
        EventStateModel,
        TeacherProjection,
        build_event_encoder,
        build_temporal_backbone,
    )

    model = _value(config, "model")
    event_encoder_config = _value(model, "event_encoder")
    temporal_config = _value(model, "temporal")
    projector_config = _value(model, "projector")
    teacher_config = _value(config, "teacher")
    event_encoder = build_event_encoder(
        in_channels=int(_value(event_encoder_config, "in_channels")),
        patch_init=str(_value(event_encoder_config, "patch_init", "pretrained")),
        pretrained=bool(_value(event_encoder_config, "pretrained_init", True)),
        checkpoint=_value(
            event_encoder_config,
            "checkpoint",
            _value(teacher_config, "checkpoint", None),
        ),
        source=str(_value(event_encoder_config, "backend", _value(teacher_config, "backend"))),
        repository=str(
            _value(event_encoder_config, "repository", _value(teacher_config, "repository"))
        ),
        hub_source=str(_value(event_encoder_config, "source", _value(teacher_config, "source"))),
        backbone=str(_value(event_encoder_config, "architecture", "dinov3_vits16")),
    )
    grid_size = None
    if _value(temporal_config, "type") == "convlstm":
        from event_state.models.tokens import patch_grid

        dataset = _value(config, "dataset")
        size = (int(_value(dataset, "input_height")), int(_value(dataset, "input_width")))
        grid_size = patch_grid(size, event_encoder.patch_size, require_divisible=True)
    temporal_model = build_temporal_backbone(
        grid_size=grid_size,
        first_stage=_value(temporal_config, "first_stage", 1),
        after_blocks=_value(temporal_config, "after_blocks", None),
        residual_skip=_value(temporal_config, "residual_skip", False),
        kind=str(_value(temporal_config, "type")),
        input_dim=int(_value(temporal_config, "input_dim")),
        hidden_dim=int(_value(temporal_config, "hidden_dim", _value(temporal_config, "input_dim"))),
        output_dim=int(_value(temporal_config, "output_dim")),
        num_layers=int(_value(temporal_config, "num_layers", 1)),
        dropout=float(_value(temporal_config, "dropout", 0.0)),
    )
    projector_kwargs = {
        "input_dim": int(_value(projector_config, "input_dim")),
        "hidden_dim": int(_value(projector_config, "hidden_dim")),
        "output_dim": int(_value(projector_config, "output_dim")),
    }
    h_projector = TeacherProjection(**projector_kwargs)
    z_projector = TeacherProjection(**projector_kwargs)
    memory = None
    if _value(_value(model, "selective_memory"), "enabled", False):
        from event_state.models.stage1_memory import Stage1Memory

        representation = _value(_value(config, "dataset"), "representation")
        # M1's active y projector starts from E0's active z draw. M2 keeps
        # E1's h draw. The inactive projector is always a distinct module.
        if _value(temporal_config, "type") == "identity":
            h_projector, z_projector = z_projector, h_projector
        # Both memory arms start with the same controller regardless of how
        # many random draws the LSTM used. Leave the training RNG untouched.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(_value(config, "seed", 0)) + 1)
            memory = Stage1Memory(
                dim=projector_kwargs["input_dim"],
                patch_size=event_encoder.patch_size,
                normalize_mean=tuple(_value(representation, "normalize_mean")),
                normalize_std=tuple(_value(representation, "normalize_std")),
            )
    return EventStateModel(
        event_encoder=event_encoder,
        temporal_model=temporal_model,
        h_projector=h_projector,
        z_projector=z_projector,
        teacher_dim=int(_value(teacher_config, "embedding_dim", 384)),
        selective_memory=memory,
    )


def build_model(config: Any, *, device: torch.device | str = "cpu") -> nn.Module:
    """Build only EventState, without constructing data loaders or a teacher."""

    return _build_model(config).to(torch.device(device))


def _build_teacher(config: Any) -> nn.Module | None:
    teacher_config = _value(config, "teacher")
    if _value(teacher_config, "type") == "vjepa2_1_vit_base_384":
        from event_state.models.teacher.vjepa21 import FrozenVJEPA21Teacher
        if bool(_value(teacher_config, "cache_features", False)):
            raise ValueError("V-JEPA requires online targets")
        return FrozenVJEPA21Teacher(**{
            key: _value(teacher_config, key) for key in (
                "repository", "revision", "checkpoint", "checkpoint_sha256",
                "context_frames", "micro_batch_size", "image_mean", "image_std",
            )
        }, input_mode=_value(teacher_config, "input_mode", "video"),
            sample_fps=_value(teacher_config, "sample_fps", None))
    if bool(_value(teacher_config, "cache_features", True)):
        return None
    from event_state.models import build_dinov3_teacher

    return build_dinov3_teacher(
        checkpoint=_value(teacher_config, "checkpoint", None),
        pretrained=bool(_value(teacher_config, "pretrained", True)),
        source=str(_value(teacher_config, "backend", "torch_hub")),
        repository=str(_value(teacher_config, "repository", "facebookresearch/dinov3")),
        hub_source=str(_value(teacher_config, "source", "github")),
        backbone=str(_value(teacher_config, "type", "dinov3_vits16")),
        image_mean=tuple(float(item) for item in _value(teacher_config, "image_mean")),
        image_std=tuple(float(item) for item in _value(teacher_config, "image_std")),
    )


def _build_losses(config: Any) -> tuple[nn.Module, nn.Module]:
    from event_state.models import DistillationLoss

    if str(_value(_value(config, "loss"), "kind", "dense")) == "scale_event":
        from event_state.losses.scale_event import ScaleEventLoss

        chunk_size = int(_value(_value(config, "loss"), "gram_row_chunk_size", 128))
        return ScaleEventLoss(chunk_size), ScaleEventLoss(chunk_size)

    if str(_value(_value(config, "loss"), "kind", "dense")) == "cosine_relation":
        from event_state.losses.cosine_relation import CosineRelationDistillationLoss

        loss = _value(config, "loss")
        h_config = _value(loss, "h_distill")
        z_config = _value(loss, "z_objective")
        return (
            CosineRelationDistillationLoss(
                cosine_weight=float(_value(h_config, "cosine_weight", 1.0)),
                mse_weight=float(_value(h_config, "mse_weight", 0.0)),
                intra_weight=float(_value(loss, "intra_weight", 0.0)),
                cross_weight=float(_value(loss, "cross_weight", 0.0)),
                row_chunk_size=_value(loss, "gram_row_chunk_size", 128),
                gradient_diagnostics=_value(loss, "relation_gradient_diagnostics", False),
            ),
            # The disabled z branch keeps the inexpensive historical alignment diagnostic.
            DistillationLoss(
                cosine_weight=float(_value(z_config, "cosine_weight", 1.0)),
                mse_weight=float(_value(z_config, "mse_weight", 0.0)),
            ),
        )

    if bool(_value(_value(config, "dataset"), "activity_mask", False)):
        from event_state.losses.activity import ActivityDistillationLoss

        loss_config = _value(config, "loss")
        return tuple(
            ActivityDistillationLoss(
                cosine_weight=float(_value(_value(loss_config, branch), "cosine_weight", 1.0)),
                mse_weight=float(_value(_value(loss_config, branch), "mse_weight", 0.0)),
            ) for branch in ("h_distill", "z_objective")
        )
    h_config = _value(_value(config, "loss"), "h_distill")
    z_config = _value(_value(config, "loss"), "z_objective")
    return (
        DistillationLoss(
            cosine_weight=float(_value(h_config, "cosine_weight", 1.0)),
            mse_weight=float(_value(h_config, "mse_weight", 0.0)),
        ),
        DistillationLoss(
            cosine_weight=float(_value(z_config, "cosine_weight", 1.0)),
            mse_weight=float(_value(z_config, "mse_weight", 0.0)),
        ),
    )


def build_runtime(config: Any) -> RuntimeComponents:
    validate_config(config)
    seed = int(_value(config, "seed", 0))
    seed_everything(seed)
    device = resolve_device(_value(config, "device", "auto"))
    dataloaders = build_dataloaders(config)
    model = _build_model(config).to(device)
    initialize_student(model, config)
    teacher = _build_teacher(config)
    if teacher is not None:
        teacher = teacher.to(device)
        teacher.eval()
    optimizer = build_optimizer(model, _value(config, "optimizer"))
    training = _value(config, "training")
    scheduler_config = _value(config, "scheduler")
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=int(_value(scheduler_config, "warmup_steps", 0)),
        total_steps=int(_value(training, "max_steps")),
        min_lr_ratio=float(_value(scheduler_config, "min_lr_ratio", 0.0)),
    )
    h_distillation_loss, z_distillation_loss = _build_losses(config)
    return RuntimeComponents(
        model=model,
        teacher=teacher,
        dataloaders=dataloaders,
        optimizer=optimizer,
        scheduler=scheduler,
        h_distillation_loss=h_distillation_loss,
        z_distillation_loss=z_distillation_loss,
        device=device,
    )


def build_evaluation_runtime(config: Any) -> EvaluationComponents:
    """Build a validation-only runtime without touching the training split."""

    validate_config(config)
    seed_everything(int(_value(config, "seed", 0)))
    device = resolve_device(_value(config, "device", "auto"))
    validation_loader = build_validation_dataloader(config)
    model = _build_model(config).to(device)
    teacher = _build_teacher(config)
    if teacher is not None:
        teacher = teacher.to(device)
        teacher.eval()
    h_distillation_loss, z_distillation_loss = _build_losses(config)
    return EvaluationComponents(
        model=model,
        teacher=teacher,
        validation_loader=validation_loader,
        h_distillation_loss=h_distillation_loss,
        z_distillation_loss=z_distillation_loss,
        device=device,
    )
