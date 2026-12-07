"""Shared, dependency-free protocol for the observation-mask x Cross study."""

import math
from pathlib import Path
import re

STAMP = "20261207"
DATASETS = ("m3ed", "dsec")
DEFAULT_DATASETS = ("m3ed",)
DEFAULT_STEPS = 10000
DEFAULT_SMOKE_STEPS = 99
CONDITIONS = (
    "E1_b12_skip_mem_base",
    "E1_b12_skip_mem_mask",
    "E1_b12_skip_mem_cross",
    "E1_b12_skip_mem_mask_cross",
)
ARMS = {
    CONDITIONS[0]: {"mask": False, "cross": False, "short": "通常対照"},
    CONDITIONS[1]: {"mask": True, "cross": False, "short": "観測後maskのみ"},
    CONDITIONS[2]: {"mask": False, "cross": True, "short": "Crossのみ"},
    CONDITIONS[3]: {"mask": True, "cross": True, "short": "観測後mask＋Cross"},
}
DEFAULT_SOURCE_ROOT = Path("outputs/stage1_final_skip_full_20261128")
DEFAULT_SMOKE_ROOT = Path(f"outputs/stage1_memory_ablation_smoke_{STAMP}")
DEFAULT_STAGE1_ROOT = Path(f"outputs/stage1_memory_ablation_full_{STAMP}")
DEFAULT_SEMANTIC_ROOT = Path(f"outputs/stage2_memory_ablation_semantic_{STAMP}")


def label(condition):
    return ("E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（12層後スキップ、"
            + ARMS[condition]["short"] + "）")


def mask_recipe(condition, *, probability=0.5, patch_fraction=0.25,
                suffix_windows=4, recovery_windows=1, min_prefix_windows=2,
                min_active_pixels=1, min_active_frames=1):
    for name, value in (("probability", probability), ("patch_fraction", patch_fraction)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be finite and in (0, 1]")
    values = dict(suffix_windows=suffix_windows, recovery_windows=recovery_windows,
                  min_prefix_windows=min_prefix_windows, min_active_pixels=min_active_pixels,
                  min_active_frames=min_active_frames)
    if any(type(value) is not int or value < 1 for value in values.values()):
        raise ValueError("Observation-mask window and evidence counts must be positive integers")
    if min_prefix_windows < 2 or min_active_pixels > 256:
        raise ValueError("Observation mask needs at least two prefix windows and at most 256 active pixels per patch")
    return dict(enabled=ARMS[condition]["mask"], probability=float(probability),
                patch_fraction=float(patch_fraction), **values)


def loss_recipe(condition, cross_weight=4.0, stage="full"):
    if type(cross_weight) not in (int, float) or not math.isfinite(cross_weight) or cross_weight <= 0:
        raise ValueError("Cross coefficient must be finite and positive")
    if stage not in ("smoke", "full"):
        raise ValueError("Expected smoke or full stage")
    return dict(kind="cosine_relation", cosine_weight=1.0, mse_weight=1.0,
                intra_weight=0.0, cross_weight=float(cross_weight) if ARMS[condition]["cross"] else 0.0,
                gram_row_chunk_size=128, relation_gradient_diagnostics=stage == "smoke",
                activity_mask=False)


def stage1_checkpoint(root, dataset, condition, steps=DEFAULT_STEPS):
    if dataset not in DATASETS or type(steps) is not int or steps <= 0:
        raise ValueError("Invalid memory-study dataset or additional step count")
    if condition not in ARMS:
        raise ValueError("Unknown memory-study condition")
    return Path(root) / f"{dataset}_{condition}_w1/checkpoints/step_{steps:08d}.pt"


def validate_checkpoint(config, dataset, condition, global_step, *, steps=DEFAULT_STEPS,
                        stage="full", cross_weight=4.0, mask=None,
                        initial_checkpoint_sha256=None):
    """Bind a new checkpoint to the exact study arm, initialization and train pool."""
    from event_state.dense.common_protocol import audit_common

    if dataset not in DATASETS or condition not in ARMS or stage not in ("smoke", "full"):
        raise ValueError("Unknown memory-study dataset, condition or stage")
    if type(steps) is not int or steps < 1 or type(global_step) is not int or global_step != steps:
        raise ValueError("Memory-study checkpoint has a different completed update count")
    temporal = config.get("model", {}).get("temporal", {})
    training, loss = config.get("training", {}), config.get("loss", {})
    h = loss.get("h_distill", {})
    z = loss.get("z_objective", {})
    if (config.get("seed") != 0 or config.get("dataset", {}).get("name") != dataset
            or temporal.get("type") != "four_stage_lstm" or temporal.get("after_blocks") != [12]
            or temporal.get("residual_skip") is not True
            or any(temporal.get(k) != 384 for k in ("input_dim", "hidden_dim", "output_dim"))
            or temporal.get("detach_state_every") is not None
            or training.get("max_steps") != steps
            or not h.get("enabled") or h.get("cosine_weight") != 1 or h.get("mse_weight") != 1
            or z.get("type") != "none" or z.get("weight") != 0
            or config.get("dataset", {}).get("activity_mask", False)
            or training.get("event_dropout", {}).get("enabled", False)):
        raise ValueError(f"Different memory-study backbone or objective: {dataset} {condition}")
    recipe = loss_recipe(condition, cross_weight, stage)
    for key in ("kind", "intra_weight", "cross_weight", "gram_row_chunk_size", "relation_gradient_diagnostics"):
        if loss.get(key) != recipe[key]:
            raise ValueError(f"Different memory-study loss setting: {key}")
    expected_mask = mask_recipe(condition) if mask is None else dict(mask)
    if expected_mask.get("enabled") is not ARMS[condition]["mask"]:
        raise ValueError("Observation mask does not match requested study arm")
    rebuilt = mask_recipe(condition, **{k: v for k, v in expected_mask.items() if k != "enabled"})
    if rebuilt != expected_mask or training.get("observation_mask") != expected_mask:
        raise ValueError("Different memory-study observation-mask recipe")
    clip = config.get("dataset", {}).get("sequence_length")
    prefix = clip - expected_mask["suffix_windows"] - expected_mask["recovery_windows"] if type(clip) is int else -1
    if (prefix < expected_mask["min_prefix_windows"]
            or expected_mask["min_active_frames"] > prefix
            or expected_mask["min_active_pixels"] > 256):
        raise ValueError("Observation prefix, suffix or evidence count does not fit the clip")
    source, source_sha = training.get("initialize_from"), training.get("initialize_sha256")
    if (not isinstance(source, str) or not source
            or Path(source).name != "step_00099999.pt"
            or not isinstance(source_sha, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha) is None
            or initial_checkpoint_sha256 is not None and source_sha != initial_checkpoint_sha256):
        raise ValueError("Missing or different memory-study initialization checkpoint")
    sampling = training.get("sampling", {})
    batch = 4 if dataset == "dsec" else 2
    if (sampling.get("mode") != "mixed" or sampling.get("batching") != "joined"
            or sampling.get("random_batch_size") != batch or sampling.get("stream_batch_size") != batch
            or sampling.get("random_weight") != 1 or sampling.get("stream_weight") != 1
            or training.get("gradient_accumulation") != 1
            or training.get("distributed_world_size", 1) != 1
            or clip != (8 if dataset == "dsec" else 16)):
        raise ValueError("Different memory-study sampling or training budget")
    audit_common(config)
