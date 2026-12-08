"""Portable contract for matched M3ED sequence length and gradient-horizon runs."""
import json
from pathlib import Path

from tools import memory_ablation_conditions as memory

STAMP = "20261208"
DATASETS = DEFAULT_DATASETS = ("m3ed",)
DEFAULT_STEPS = 10000
DEFAULT_SMOKE_STEPS = 99
CONDITIONS = ("E1_b12_skip_seq16", "E1_b12_skip_seq32_d16", "E1_b12_skip_seq32")
ARMS = {
    CONDITIONS[0]: dict(sequence_length=16, branch_batch_size=2, detach_state_every=None,
                        frames_per_update=64, mask=False, cross=False),
    CONDITIONS[1]: dict(sequence_length=32, branch_batch_size=1, detach_state_every=16,
                        frames_per_update=64, mask=False, cross=False),
    CONDITIONS[2]: dict(sequence_length=32, branch_batch_size=1, detach_state_every=None,
                        frames_per_update=64, mask=False, cross=False),
}
DEFAULT_SOURCE_ROOT = memory.DEFAULT_SOURCE_ROOT
DEFAULT_BASELINE_SMOKE_ROOT = memory.DEFAULT_SMOKE_ROOT
DEFAULT_BASELINE_STAGE1_ROOT = memory.DEFAULT_STAGE1_ROOT
DEFAULT_BASELINE_SEMANTIC_ROOT = memory.DEFAULT_SEMANTIC_ROOT
DEFAULT_SMOKE_ROOT = Path(f"outputs/stage1_sequence_length_smoke_{STAMP}")
DEFAULT_STAGE1_ROOT = Path(f"outputs/stage1_sequence_length_full_{STAMP}")
DEFAULT_SEMANTIC_ROOT = Path(f"outputs/stage2_sequence_length_semantic_{STAMP}")


def label(condition, feature=None):
    arm = ARMS[condition]
    text = ("E1 Encoder＋LSTM（h蒸留）・12層後スキップ（"
            f"T{arm['sequence_length']}、R{arm['branch_batch_size']}＋S{arm['branch_batch_size']}、"
            + ("16窓ごとdetach" if arm["detach_state_every"] else "clip境界detach") + "）")
    return text if feature is None else text + ("・読み出しh（履歴保持）" if feature == "h"
                                               else "・推論はencoderのみ（z）")


def sequence_recipe(condition):
    return {k: v for k, v in ARMS[condition].items() if k not in ("mask", "cross")}


def loss_recipe(condition, cross_weight=4.0, stage="full"):
    if condition not in ARMS:
        raise ValueError("Unknown sequence-length condition")
    return memory.loss_recipe(memory.CONDITIONS[0], cross_weight, stage)


def mask_recipe(condition, **kwargs):
    if condition not in ARMS:
        raise ValueError("Unknown sequence-length condition")
    return memory.mask_recipe(memory.CONDITIONS[0], **kwargs)


def stage1_checkpoint(root, dataset, condition, steps=DEFAULT_STEPS):
    if dataset not in DATASETS or condition not in ARMS or type(steps) is not int or steps < 1:
        raise ValueError("Invalid sequence-length dataset, condition, or step count")
    root = Path(root)
    plan = root / "plan.json"
    if plan.is_file():
        rows = json.loads(plan.read_text())
        matches = [r for r in rows if r["name"] == f"{dataset}_{condition}_w1"]
        if len(matches) != 1 or matches[0]["steps"] != steps:
            raise ValueError("Sequence-length checkpoint plan differs from the requested model")
        return Path(matches[0]["checkpoint"])
    return root / f"{dataset}_{condition}_w1/checkpoints/step_{steps:08d}.pt"


def verify_reuse_proof(job):
    """Check the immutable alias proof; the external checkpoint is never copied."""
    from event_state.dense.protocol import sha256_file
    proof = job.get("reused_from")
    if not isinstance(proof, dict):
        raise ValueError("Missing sequence baseline reuse proof")
    receipt_path, plan_path = Path(proof["receipt"]), Path(proof["plan"])
    if (proof.get("source_condition") != memory.CONDITIONS[0]
            or proof.get("path") != job.get("checkpoint")
            or not (plan_path.parent / "_SUCCESS").is_file()
            or sha256_file(receipt_path) != proof.get("receipt_sha256")
            or sha256_file(plan_path) != proof.get("plan_sha256")):
        raise ValueError("Sequence baseline reuse proof changed")
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("condition") != memory.CONDITIONS[0] or receipt.get("dataset") != "m3ed"
            or receipt.get("checkpoint") != job["checkpoint"]
            or receipt.get("checkpoint_sha256") != sha256_file(job["checkpoint"])
            or receipt.get("global_step") != job["steps"]
            or receipt.get("initial_checkpoint_sha256") != job["initial_checkpoint_sha256"]):
        raise ValueError("Reused baseline receipt or weights differ")
    rows = json.loads(plan_path.read_text())
    matches = [r for r in rows if r.get("name") == proof.get("job_name")]
    if len(matches) != 1 or matches[0].get("checkpoint") != job["checkpoint"]:
        raise ValueError("Reused baseline no longer belongs to its original plan")
    return receipt


def validate_checkpoint(config, dataset, condition, global_step, *, steps=DEFAULT_STEPS,
                        stage="full", initial_checkpoint_sha256=None, source_plan=None,
                        cross_weight=4.0, mask=None):
    """Permit exactly the declared clip/batch/detach changes, or a verified T16 alias."""
    if dataset not in DATASETS or condition not in ARMS:
        raise ValueError("Sequence-length study supports the three M3ED arms only")
    arm = ARMS[condition]
    training, temporal = config["training"], config["model"]["temporal"]
    reused = bool(source_plan and source_plan.get("reused_from"))
    if reused:
        if condition != CONDITIONS[0] or training.get("sequence_length_study") is not None:
            raise ValueError("Only the unmodified legacy T16 baseline may be reused")
        verify_reuse_proof(source_plan)
    elif training.get("sequence_length_study") != condition:
        raise ValueError("Missing or different explicit sequence-length study marker")
    sampling = training.get("sampling", {})
    if (config["dataset"].get("sequence_length") != arm["sequence_length"]
            or temporal.get("detach_state_every") != arm["detach_state_every"]
            or training.get("batch_size") != 2 * arm["branch_batch_size"]
            or sampling.get("random_batch_size") != arm["branch_batch_size"]
            or sampling.get("stream_batch_size") != arm["branch_batch_size"]):
        raise ValueError("Sequence-length arm changed clip length, batch size, or gradient horizon")
    if source_plan:
        expected = sequence_recipe(condition)
        if (any(source_plan.get(k) != v for k,v in expected.items())
                or source_plan.get("planned_frames") != steps * 64
                or source_plan.get("steps") != steps):
            raise ValueError("Sequence-length plan does not preserve the 64-frame update budget")
    # Reuse the existing full objective/pool/seed validator after normalizing only
    # the three declared runtime differences to its original T16 baseline.
    from copy import deepcopy
    normalized = deepcopy(config)
    normalized["dataset"]["sequence_length"] = 16
    normalized["model"]["temporal"]["detach_state_every"] = None
    normalized["training"]["batch_size"] = 4
    normalized["training"]["sampling"].update(random_batch_size=2, stream_batch_size=2)
    memory.validate_checkpoint(normalized, dataset, memory.CONDITIONS[0], global_step,
        steps=steps, stage=stage, cross_weight=cross_weight,
        mask=mask_recipe(condition) if mask is None else mask,
        initial_checkpoint_sha256=initial_checkpoint_sha256)
