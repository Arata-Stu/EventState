"""Validated model-only initialization for the short memory-ablation study.

The validation functions deliberately use only the standard library. Loading
weights is confined to ``initialize_student`` on the training server.
"""
from collections.abc import Mapping, Sequence
import hashlib
from pathlib import Path
import re

from event_state.dense.common_protocol import audit_common


def plain(value):
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [plain(v) for v in value]
    return value


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_source_config(config, global_step, dataset, seed=0):
    """Accept only the completed, unmasked final-layer residual E1 backbone."""
    c = plain(config)
    if dataset not in ("dsec", "m3ed") or seed != 0:
        raise ValueError("Memory ablation requires dsec/m3ed and seed 0")
    ds, tr, model, loss = c["dataset"], c["training"], c["model"], c["loss"]
    temporal, encoder = model["temporal"], model["event_encoder"]
    h, z, sampling = loss["h_distill"], loss["z_objective"], tr["sampling"]
    branch = 4 if dataset == "dsec" else 2
    clip = 8 if dataset == "dsec" else 16
    if (ds["name"] != dataset or c.get("seed") != seed or type(global_step) is not int
            or global_step != 99999 or tr.get("max_steps") != 99999
            or ds.get("sequence_length") != clip or not ds.get("common_stage1")
            or temporal.get("type") != "four_stage_lstm"
            or temporal.get("after_blocks") != [12] or temporal.get("residual_skip") is not True
            or any(temporal.get(k) != 384 for k in ("input_dim", "hidden_dim", "output_dim"))
            or temporal.get("num_layers", 1) != 1 or temporal.get("dropout", 0) != 0
            or temporal.get("detach_state_every") is not None
            or encoder.get("architecture") != "dinov3_vits16"
            or encoder.get("in_channels") != 3 or encoder.get("pretrained_init") is not True
            or h.get("enabled") is not True or h.get("cosine_weight") != 1 or h.get("mse_weight") != 1
            or z.get("type") != "none" or z.get("weight") != 0
            or loss.get("kind", "cosine") not in ("cosine", "cosine_mse", "distillation")
            or ds.get("activity_mask", False) or ds.get("augmentation", {}).get("enabled", False)
            or tr.get("event_dropout", {}).get("enabled", False)
            or tr.get("observation_mask", {}).get("enabled", False)
            or tr.get("precision") != "fp16" or tr.get("gradient_accumulation") != 1
            or tr.get("batch_size") != 2 * branch or tr.get("gradient_clip") != 1
            or sampling.get("mode") != "mixed" or sampling.get("batching") != "joined"
            or sampling.get("random_batch_size") != branch or sampling.get("stream_batch_size") != branch
            or sampling.get("random_weight") != 1 or sampling.get("stream_weight") != 1
            or sampling.get("shuffle_sequences") is not True
            or sampling.get("stream_segments_per_sequence") != (1 if dataset == "dsec" else 2)):
        raise ValueError("Initialization is not the seed-0, step-99999 common E1_b12_skip recipe")
    audit_common(c)
    return c


def validate_initialization_config(config, source_config, source_step):
    """Keep the source model, teacher, input representation and optimizer recipe."""
    current = plain(config)
    training = current["training"]
    if training.get("resume"):
        raise ValueError("training.initialize_from and training.resume cannot be combined")
    source = validate_source_config(source_config, source_step, current["dataset"]["name"], current["seed"])
    audit_common(current)
    study = training.get("sequence_length_study")
    if study is not None:
        # This marker authorizes only the named M3ED clip/batch/detach recipe.
        # The ordinary memory-study path below retains its exact-match policy.
        from tools.sequence_length_conditions import ARMS, mask_recipe, loss_recipe
        if not isinstance(study, str) or study not in ARMS or current["dataset"]["name"] != "m3ed":
            raise ValueError("Unknown sequence-length study initialization policy")
        arm = ARMS[study]
        sampling = training.get("sampling", {})
        temporal = current["model"]["temporal"]
        if (current["dataset"].get("sequence_length") != arm["sequence_length"]
                or temporal.get("detach_state_every") != arm["detach_state_every"]
                or training.get("batch_size") != 2 * arm["branch_batch_size"]
                or sampling.get("random_batch_size") != arm["branch_batch_size"]
                or sampling.get("stream_batch_size") != arm["branch_batch_size"]
                or training.get("observation_mask") != mask_recipe(study)
                or any(current["loss"].get(k) != loss_recipe(study)[k]
                       for k in ("kind", "intra_weight", "cross_weight", "gram_row_chunk_size"))
                or current["loss"].get("h_distill") != source["loss"].get("h_distill")
                or current["loss"].get("z_objective") != source["loss"].get("z_objective")):
            raise ValueError("Sequence-length study changed an undeclared initialization recipe")
        current["dataset"]["sequence_length"] = source["dataset"]["sequence_length"]
        if "detach_state_every" in source["model"]["temporal"]:
            temporal["detach_state_every"] = source["model"]["temporal"]["detach_state_every"]
        else:
            temporal.pop("detach_state_every", None)
        training["batch_size"] = source["training"]["batch_size"]
        sampling.update(random_batch_size=source["training"]["sampling"]["random_batch_size"],
                        stream_batch_size=source["training"]["sampling"]["stream_batch_size"])
    for section in ("model", "optimizer"):
        if source[section] != current[section]:
            raise ValueError(f"Warm-start {section} must match the source recipe")
    for section, omitted in (("teacher", {"cache_dir"}),
                             ("dataset", {"root", "prepared_root", "event_cache_dir"})):
        left = {k: v for k, v in source[section].items() if k not in omitted}
        right = {k: v for k, v in current[section].items() if k not in omitted}
        if left != right:
            raise ValueError(f"Warm-start {section} differs from the completed source")
    for field in ("batch_size", "gradient_accumulation", "precision", "gradient_clip", "sampling", "event_dropout"):
        if source["training"].get(field) != training.get(field):
            raise ValueError(f"Warm-start training.{field} differs from the source")
    return source


def initialization_signatures_match(saved, current_signature, config):
    """Ignore only a declared training-only detach boundary in model signatures."""
    saved, current = plain(saved), plain(current_signature)
    if not isinstance(saved, Mapping) or not isinstance(current, Mapping):
        return False
    study = plain(config)["training"].get("sequence_length_study")
    if study is not None:
        from tools.sequence_length_conditions import ARMS
        if not isinstance(study, str) or study not in ARMS:
            return False
        left = saved.get("model", {}).get("temporal", {})
        right = current.get("model", {}).get("temporal", {})
        if left.get("detach_state_every") is not None or right.get("detach_state_every") != ARMS[study]["detach_state_every"]:
            return False
        if "detach_state_every" in left:
            right["detach_state_every"] = left["detach_state_every"]
        else:
            right.pop("detach_state_every", None)
    return all(saved.get(k) == current.get(k) for k in ("model", "teacher"))


def initialize_student(model, config):
    """Load only student weights; never restore optimizer, schedule, RNG or state."""
    current = plain(config)
    training = current["training"]
    path_value = training.get("initialize_from")
    expected = training.get("initialize_sha256")
    if not path_value:
        if expected:
            raise ValueError("initialize_sha256 requires training.initialize_from")
        return None
    if training.get("resume"):
        raise ValueError("training.initialize_from and training.resume cannot be combined")
    if not isinstance(expected, str) or re.fullmatch("[0-9a-f]{64}", expected) is None:
        raise ValueError("Model-only initialization requires an explicit SHA256 digest")
    path = Path(path_value).expanduser().resolve(strict=True)
    if checkpoint_sha256(path) != expected:
        raise ValueError("Initialization checkpoint SHA256 mismatch")
    from .checkpoint import _load_checkpoint_payload, critical_config
    payload = _load_checkpoint_payload(path)
    validate_initialization_config(current, payload["config"], payload.get("global_step"))
    signatures = payload.get("config_signatures", {})
    saved = signatures.get("evaluation", {})
    canonical = critical_config(current, mode="evaluation")
    if signatures.get("format_version") != 1 or not initialization_signatures_match(saved, canonical, current):
        raise ValueError("Source model/teacher signature differs from the current pretrained assets")
    if checkpoint_sha256(path) != expected:
        raise ValueError("Initialization checkpoint changed while loading")
    model.load_state_dict(payload["model"], strict=True)
    result = dict(source_checkpoint=str(path), source_sha256=expected, source_global_step=99999,
                  weights_only=True, optimizer_reset=True, scheduler_reset=True, state_reset=True)
    print(f"[initialize] model-only {path} sha256={expected}; fresh optimizer/scheduler/stream state", flush=True)
    return result
