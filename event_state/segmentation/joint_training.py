"""M3ED task adaptation with an audited, identical Random + Stream schedule.

This is a Semantic task fine-tune, not a frozen-feature probe or RGB distillation.
No GradScaler is used: a non-finite update aborts instead of consuming new inputs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def detach_state(value, *, cpu=False):
    if isinstance(value, torch.Tensor):
        value = value.detach()
        return value.cpu() if cpu else value
    if isinstance(value, (list, tuple)):
        return type(value)(detach_state(x, cpu=cpu) for x in value)
    if isinstance(value, dict):
        return {k: detach_state(v, cpu=cpu) for k, v in value.items()}
    return value


def build_joint_model(source_config, *, device="cpu"):
    """Construct architecture only; strict full-state loading follows this call.

    Explicitly disable the RGB initialization read. The complete EventState state
    already includes the encoder, so neither a teacher forward nor its weights
    are necessary. Retain the unmodified source config in saved checkpoints.
    """
    from omegaconf import OmegaConf
    from event_state.training import build_model

    config = copy.deepcopy(source_config)
    config["model"]["event_encoder"]["pretrained_init"] = False
    config["model"]["event_encoder"]["checkpoint"] = None
    return build_model(OmegaConf.create(config), device=device)


def make_head(config, *, device="cpu"):
    from event_state.segmentation.head import EventStateSegmentationHead

    if (config.get("head_type", "linear") != "linear"
            or int(config.get("in_channels", 384)) != 384
            or int(config.get("num_classes", 11)) != 11):
        raise ValueError("Joint study requires the source 384-channel / 11-class linear h head")
    size = tuple(config.get("label_size", config.get("output_size", (352, 640))))
    if size != (352, 640):
        raise ValueError("Joint head must retain native M3ED 352 x 640 targets")
    return EventStateSegmentationHead(in_channels=384, num_classes=11,
                                     width=int(config.get("head_width", 192)),
                                     output_size=size, head_type="linear").to(device)


def configure_joint_training_mode(model, head):
    """Disable stochastic layers while retaining cuDNN LSTM backward support.

    cuDNN requires the actual nn.LSTM to execute in training mode to allocate
    backward reserve space. Its dropout must be zero, so enabling that leaf
    changes no stochastic behavior. All other modules remain in eval mode;
    trainable_groups separately enables encoder/temporal/head gradients.
    """
    model.eval()
    head.eval()
    recurrent = [(name, module) for name, module in model.named_modules()
                 if isinstance(module, torch.nn.LSTM)]
    if not recurrent:
        raise ValueError("Joint native model must contain an nn.LSTM")
    for name, module in recurrent:
        if module.dropout != 0 or module.num_layers < 1:
            raise ValueError(f"Joint LSTM must have zero dropout and positive layer count: {name}")
    for _, module in recurrent:
        module.train(True)
    if any(module.training and not isinstance(module, torch.nn.LSTM)
           for module in model.modules()) or any(module.training for module in head.modules()):
        raise RuntimeError("Only zero-dropout nn.LSTM leaves may use training mode")
    return {"module_mode": "eval_except_zero_dropout_lstm_train_with_gradients",
            "lstm_modules": [{"name": name, "num_layers": module.num_layers,
                              "dropout": float(module.dropout), "training": module.training}
                             for name, module in recurrent],
            "non_lstm_training_modules": 0, "head_training": False}


def load_initialization(plan, *, device="cpu"):
    from event_state.training import load_checkpoint_config_metadata

    source = plan["source"]
    config = copy.deepcopy(load_checkpoint_config_metadata(source["checkpoint"]).config)
    from event_state.dense.common_protocol import audit_common
    audit_common(config)
    temporal = config["model"]["temporal"]
    if (config["dataset"]["name"] != "m3ed"
            or temporal.get("type") != "four_stage_lstm"
            or temporal.get("after_blocks") != [12]
            or temporal.get("residual_skip") is not True
            or int(config["dataset"]["sequence_length"]) != 32):
        raise ValueError("Joint study must start from the audited final-skip T32 model")
    head_config = json.loads(Path(source["head_config"]).read_text())
    if head_config.get("feature") != "h":
        raise ValueError("Source Semantic head must read h")
    model = build_joint_model(config, device=device)
    payload = torch.load(source["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    head = make_head(head_config, device=device)
    head_payload = torch.load(source["head"], map_location="cpu", weights_only=True)
    for key in ("feature", "in_channels", "num_classes", "head_type", "head_width", "label_size"):
        if key in head_payload.get("config", {}) and head_payload["config"][key] != head_config.get(key):
            raise ValueError(f"Source head payload/config disagree: {key}")
    head.load_state_dict(head_payload["model"], strict=True)
    return model, head, config, head_config


class NativeM3EDTransform:
    """Explicit native crop: no resizing, augmentation or label deformation."""
    height, width = 352, 640
    stochastic = sequence_consistent = False

    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        if (not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all()
                or not (self.std > 0).all()):
            raise ValueError("Invalid source normalization")

    def __call__(self, events, images, **kwargs):
        if images is not None or events.ndim != 4 or events.shape[1:] != (3, 360, 640):
            raise ValueError("Expected raw native M3ED GEP clip; RGB is not a training input")
        if not torch.isfinite(events).all() or ((events < 0) | (events > 1)).any():
            raise ValueError("Raw GEP values must be finite and in [0, 1]")
        return ((events[:, :, 4:356, :] - self.mean) / self.std).contiguous(), None


def build_training_data(plan, config):
    """Read common train3 only, validating prepared events and Semantic targets."""
    import h5py
    from omegaconf import OmegaConf
    from event_state.data.m3ed import M3EDSequenceDataset
    from event_state.training.data import build_event_representation
    from event_state.dense.common_protocol import load_common

    split = plan["split"]
    expected = load_common("m3ed")["splits"]
    if split["train"] != expected["train"] or split["validation"] != expected["val"]:
        raise ValueError("Joint training must use exactly common train3 / held-out val2")
    if set(split["train"]) & set(split["validation"]):
        raise ValueError("Train/validation overlap")
    ds_cfg = copy.deepcopy(config["dataset"])
    ds_cfg["prepared_root"] = plan["paths"]["prepared_root"]
    transform = NativeM3EDTransform(ds_cfg["representation"]["normalize_mean"],
                                    ds_cfg["representation"]["normalize_std"])
    data = M3EDSequenceDataset(
        root=plan["data_root"], split="train", sequence_length=32,
        event_representation=build_event_representation(OmegaConf.create(ds_cfg)),
        transform=transform, sequences=split["train"], clip_stride=1,
        include_incomplete_clips=False, prepared_root=plan["paths"]["prepared_root"],
        target_cache_dir=plan["paths"]["target_root"], target_tasks=["semantics"],
        load_events=True, load_images=False, feature_cache_dir=None,
    )
    valid = {}
    identity = {}
    for name in split["train"]:
        # The dataset already checks _SUCCESS, full native timeline and metadata.
        with h5py.File(Path(plan["paths"]["target_root"]) / name / "targets.h5", "r") as h:
            valid[name] = [bool(x) for x in h["semantics_frame_valid"][:]]
            identity[name] = {
                "timestamps_sha256": canonical_hash([int(x) for x in h["timestamps"][:]]),
                "frame_valid_sha256": canonical_hash(valid[name]),
                "labeled_frames": sum(valid[name]),
                "input_frames": len(valid[name]) - 1,
                "stream_tail_frames_dropped_per_epoch": (len(valid[name]) - 1) % 32,
            }
    random_candidates, stream_groups = [], {name: [] for name in split["train"]}
    # Prefix counts avoid scanning 32 labels for each of ~100k overlapping clips.
    prefix = {}
    for name, flags in valid.items():
        prefix[name] = [0]
        for flag in flags:
            prefix[name].append(prefix[name][-1] + flag)
    for index, (name, start, length) in enumerate(data.clip_records):
        if prefix[name][start + length] > prefix[name][start]:
            random_candidates.append(index)
        if (start - 1) % 32 == 0:
            stream_groups[name].append(index)
    if not random_candidates or not all(stream_groups.values()):
        raise ValueError("Missing labeled Random clips or complete Stream clips in train3")
    return data, random_candidates, stream_groups, identity


class JointSchedule:
    """Pure schedule independent of policy, optimizer outcomes, and Torch RNG."""
    def __init__(self, random_candidates, stream_groups, *, seed):
        self.random_candidates = list(random_candidates)
        self.stream_groups = {k: list(v) for k, v in stream_groups.items()}
        if not self.random_candidates or not self.stream_groups or not all(self.stream_groups.values()):
            raise ValueError("Schedule requires labeled Random candidates and nonempty Stream sequences")
        self.random_rng = random.Random(seed)
        self.stream_seed = seed + 10_000
        self.random_epoch = self.stream_epoch = -1
        self.random_queue, self.stream_queue = [], []

    def next(self):
        if not self.random_queue:
            self.random_epoch += 1
            self.random_queue = list(self.random_candidates)
            self.random_rng.shuffle(self.random_queue)
        if not self.stream_queue:
            self.stream_epoch += 1
            names = list(self.stream_groups)
            random.Random(self.stream_seed + self.stream_epoch).shuffle(names)
            self.stream_queue = [(index, self.stream_epoch, position == 0)
                                 for name in names
                                 for position, index in enumerate(self.stream_groups[name])]
        random_index = self.random_queue.pop()
        # Preserve sequence chronology (unlike the arbitrary Random branch order).
        stream_index, epoch, reset = self.stream_queue.pop(0)
        return {"random_index": random_index, "random_epoch": self.random_epoch,
                "stream_index": stream_index, "stream_epoch": epoch,
                "stream_reset": reset}


def supervision(sample):
    """Missing labels remain input windows; only their target is ignored."""
    labels = sample["semantics_11"].to(dtype=torch.long).clone()
    valid_frames = sample["semantics_frame_valid"].bool()
    labels[~valid_frames] = 255
    if labels.ndim != 3 or ((labels != 255) & ((labels < 0) | (labels >= 11))).any():
        raise ValueError("Invalid Semantic labels")
    return labels, int((labels != 255).sum())


def forward_clip(model, events, *, policy, state=None):
    """Keep BPTT within the clip; reset arm has no state across any windows."""
    if events.ndim != 5 or events.shape[0] != 1:
        raise ValueError("Joint worker expects one [1,T,C,H,W] clip per branch")
    if policy == "keep":
        return model(events, state=state)
    if policy != "reset":
        raise ValueError("policy must be keep/reset")
    outputs = [model(events[:, i:i + 1], state=None) for i in range(events.shape[1])]
    return {"h": torch.cat([x["h"] for x in outputs], dim=1),
            "z": torch.cat([x["z"] for x in outputs], dim=1), "state": None}


def _semantic_class_weights(class_weights, *, device):
    weights = (torch.ones(11, dtype=torch.float32, device=device) if class_weights is None
               else torch.as_tensor(class_weights, dtype=torch.float32, device=device).detach())
    if weights.shape != (11,) or not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
        raise ValueError("Expected 11 finite positive Semantic class weights")
    return weights


def weighted_label_support(labels, class_weights=None):
    """Effective support before R/S forward; ignore pixels never enter the sum."""
    weights = _semantic_class_weights(class_weights, device=labels.device)
    valid = labels != 255
    if bool(((labels[valid] < 0) | (labels[valid] >= 11)).any()):
        raise ValueError("Invalid Semantic labels for class weighting")
    counts = torch.bincount(labels[valid].long(), minlength=11)
    return float((counts.to(dtype=weights.dtype) * weights).sum())


def semantic_loss(head, h, labels, *, denominator, grid=(22, 40),
                  class_weights=None, diagnostics=None):
    from event_state.models.tokens import tokens_to_map

    if not math.isfinite(float(denominator)) or denominator <= 0:
        raise ValueError("Semantic update denominator must be finite and positive")
    weights = _semantic_class_weights(class_weights, device=labels.device)
    if diagnostics is not None:
        diagnostics.update(class_valid_pixels=[0] * 11, class_ce_sum_unweighted=[0.] * 11,
                           class_ce_sum_weighted=[0.] * 11, ce_sum_unweighted=0.,
                           ce_sum_weighted=0., weight_sum=0.)
    selected = (labels != 255).flatten(1).any(dim=1)
    if not bool(selected.any()):
        return None
    features = tokens_to_map(h[0, selected], grid)
    logits = head(features)
    targets = labels[selected]
    per_pixel = F.cross_entropy(logits.float(), targets, ignore_index=255, reduction="none")
    valid = targets != 255
    class_ids = targets[valid]
    pixel_weights = weights[class_ids]
    weighted_sum = (per_pixel[valid] * pixel_weights).sum()
    if diagnostics is not None:
        with torch.no_grad():
            counts = torch.bincount(class_ids, minlength=11)
            sums = torch.zeros(11, dtype=torch.float64, device=logits.device)
            sums.scatter_add_(0, class_ids, per_pixel.detach()[valid].double())
            weighted_sums = sums * weights.double()
            diagnostics.update(class_valid_pixels=counts.tolist(),
                               class_ce_sum_unweighted=sums.tolist(),
                               class_ce_sum_weighted=weighted_sums.tolist(),
                               ce_sum_unweighted=float(sums.sum()),
                               ce_sum_weighted=float(weighted_sums.sum()),
                               weight_sum=float((counts * weights).sum()))
    return weighted_sum / denominator


def trainable_groups(model, head, settings):
    model.requires_grad_(False)
    model.event_encoder.requires_grad_(True)
    model.temporal_model.requires_grad_(True)
    head.requires_grad_(True)
    return [
        {"name": "encoder", "params": list(model.event_encoder.parameters()),
         "lr": float(settings["encoder_lr"])},
        {"name": "temporal", "params": list(model.temporal_model.parameters()),
         "lr": float(settings["encoder_lr"])},
        {"name": "head", "params": list(head.parameters()),
         "lr": float(settings["head_lr"])},
    ]


def gradient_norms(groups):
    norms = {}
    for group in groups:
        values = [p.grad.detach().float().norm().square()
                  for p in group["params"] if p.grad is not None]
        norms[group["name"]] = float(torch.stack(values).sum().sqrt()) if values else 0.0
    return norms


def assert_finite_gradients(groups):
    for group in groups:
        if not any(p.grad is not None for p in group["params"]):
            raise RuntimeError(f"No gradient reached {group['name']}")
        for parameter in group["params"]:
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Non-finite {group['name']} gradient; no optimizer step")


def branch_backward(model, head, sample, labels, *, policy, state, denominator,
                    device, precision, class_weights=None, diagnostics=None):
    events = sample["events"].to(device=device)[None]
    targets = labels.to(device=device)
    supervised = bool((targets != 255).any())
    with torch.set_grad_enabled(supervised), torch.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16,
            enabled=precision == "bf16"):
        output = forward_clip(model, events, policy=policy, state=state)
        loss = semantic_loss(head, output["h"], targets, denominator=denominator,
                             class_weights=class_weights, diagnostics=diagnostics)
    state = detach_state(output["state"])
    if loss is None:
        return 0.0, state
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite CE; input schedule is not advanced")
    loss.backward()
    return float(loss.detach()), state


def tensor_sha256(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def sample_identity(sample, labels):
    return {"sequence": sample["sequence_name"],
            "frame_indices": sample["frame_indices"].tolist(),
            "timestamps": sample["timestamps"].tolist(),
            "events_sha256": tensor_sha256(sample["events"]),
            "targets_sha256": tensor_sha256(labels.to(dtype=torch.uint8)),
            "valid_pixels": int((labels != 255).sum())}
