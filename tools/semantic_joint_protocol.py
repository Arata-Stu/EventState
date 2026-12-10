"""Portable contract for matched Semantic joint fine-tuning (no ML imports)."""
from __future__ import annotations

import json
import math
from pathlib import Path

from event_state.dense.protocol import sha256_file
from event_state.evaluation.sequence_retention_metrics import CLASS_NAMES

STUDY = "semantic_joint"
STAMP = "20261209"
DEFAULT_PRECISION = "fp32"  # sig-gpu5: Tesla V100, no native BF16 support.
SOURCE = "E1_b12_skip_seq32"
POLICIES = ("keep", "reset")
CLASS_WEIGHT_STUDY = "semantic_joint_class_weight"
CLASS_WEIGHT_STAMP = "20261210"
CLASS_WEIGHT_ARMS = ("ce_keep", "ce_reset", "weighted_keep", "weighted_reset")
WORKER_CONDITIONS = POLICIES + CLASS_WEIGHT_ARMS
GROUPS = ("all", "p00_20", "p20_40", "p40_60", "p60_80", "p80_100")
TRAIN = ("car_urban_day_penno_big_loop", "car_urban_day_penno_small_loop", "car_urban_day_city_hall")
VALIDATION = ("car_urban_day_rittenhouse", "car_urban_day_ucity_small_loop")


def label(policy):
    if policy not in POLICIES:
        raise ValueError("Expected keep or reset")
    return ("E1 Encoder＋LSTM（h蒸留）・12層後スキップ・Semantic共同微調整（"
            + ("履歴保持" if policy == "keep" else "毎窓リセット") + "）")


def make_arms(class_weight_study=False):
    if not class_weight_study:
        return {p: dict(condition_id="E1_b12_skip_semft_" + p, label=label(p)) for p in POLICIES}
    arms = {}
    for key in CLASS_WEIGHT_ARMS:
        policy = key.rsplit("_", 1)[1]
        weighted = key.startswith("weighted_")
        weights = [0.5 if weighted and i in (0, 5) else 1.0 for i in range(len(CLASS_NAMES))]
        name = "重み付きCE（road/background 0.5、他1.0）" if weighted else "通常CE（全クラス1.0）"
        arms[key] = dict(condition_id="E1_b12_skip_semft_" + key, label=label(policy) + "・" + name,
                         policy=policy, class_weights=weights,
                         loss_name="weighted_ce" if weighted else "ce",
                         normalization="sum_target_weights_R1S1")
    return arms


def plan_arm_keys(plan):
    return CLASS_WEIGHT_ARMS if plan.get("study") == CLASS_WEIGHT_STUDY else POLICIES


def arm_policy(plan, key):
    policy = plan["arms"][key].get("policy", key)
    if policy not in POLICIES:
        raise ValueError("Unknown Semantic state policy")
    return policy


def arm_class_weights(plan, key):
    weights = plan["arms"][key].get("class_weights")
    if weights is None:
        return None
    if (not isinstance(weights, (list, tuple)) or len(weights) != len(CLASS_NAMES)
            or any(type(w) not in (int, float) or not math.isfinite(w) or w <= 0 for w in weights)):
        raise ValueError("Expected 11 finite positive Semantic class weights")
    return tuple(float(w) for w in weights)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_plan(plan):
    if (plan.get("study") not in (STUDY, CLASS_WEIGHT_STUDY) or plan.get("version") != 1
            or plan.get("source", {}).get("condition") != SOURCE
            or plan.get("split") != {"train": list(TRAIN), "validation": list(VALIDATION)}
            or plan.get("arms") != make_arms(plan.get("study") == CLASS_WEIGHT_STUDY)):
        raise ValueError("Expected the fixed matched-arm M3ED common Semantic study; arm identity changed")
    training = plan["training"]
    for key in ("steps", "smoke_steps"):
        if type(training.get(key)) is not int or training[key] < 1:
            raise ValueError("Expected a positive fixed update budget")
    fixed = dict(sequence_length=32, random_batch_size=1, stream_batch_size=1,
                 frames_per_update=64, seed=0)
    if any(training.get(key) != value for key, value in fixed.items()):
        raise ValueError("Matched T32 R1+S1/64-window seed-0 budget changed")
    if training.get("precision") not in ("bf16", "fp32"):
        raise ValueError("Use bf16 or fp32 with no skipped optimizer steps")
    for key in ("encoder_lr", "head_lr", "weight_decay", "gradient_clip"):
        value = training.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key != "weight_decay" and value == 0):
            raise ValueError("Expected finite positive learning rates/clip and nonnegative decay")
    for key in ("checkpoint", "head", "head_config"):
        if not Path(plan["source"][key]).is_absolute():
            raise ValueError("Source paths must be absolute")
    if any(not Path(value).is_absolute() for value in plan["paths"].values()):
        raise ValueError("Data paths must be absolute")
    return plan


def activity_manifest_file_sha256(source, snapshots):
    """Keep the validated content identity separate from the original file SHA.

    ActivityIndex identities hash canonical JSON, whereas Semantic data snapshots
    hash the original bytes (including formatting). Neither check substitutes for
    the other; bind this run to both already verified source identities.
    """
    from event_state.activity_quantiles import ActivityIndex

    path = Path(source["activity_manifest"]).resolve()
    matches = [value for filename, value in snapshots.items() if Path(filename).resolve() == path]
    if len(matches) != 1:
        raise ValueError("Activity manifest must have one original Semantic data snapshot")
    if ActivityIndex.load(path).identity["manifest_sha256"] != source["activity_manifest_sha256"]:
        raise ValueError("Activity manifest content identity differs from the completed review")
    actual = sha256_file(path)
    if actual != matches[0]["sha256"]:
        raise ValueError("Activity manifest file differs from the original Semantic data snapshot")
    return actual


def verify_plan_files(plan):
    validate_plan(plan)
    for filename, expected in plan.get("assets", {}).items():
        if sha256_file(filename) != expected:
            raise ValueError(f"Joint fine-tuning source changed: {filename}")
    if "activity_manifest_identity_sha256" in plan:
        from event_state.activity_quantiles import ActivityIndex
        if (ActivityIndex.load(plan["paths"]["activity_manifest"]).identity["manifest_sha256"]
                != plan["activity_manifest_identity_sha256"]):
            raise ValueError("Joint activity manifest content identity changed")
    # The completed Semantic source already hashed targets. Recheck the recorded
    # size and mtime instead of rereading tens of GB before every worker.
    for filename, expected in plan.get("data_snapshots", {}).items():
        stat = Path(filename).stat()
        if stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            raise ValueError(f"Prepared data/targets changed since the verified source: {filename}")


def checked_artifact(output, plan_path, phase, policy):
    """Only completed, hash-bound outputs can be reused; partials are preserved."""
    output, plan_path = Path(output), Path(plan_path)
    if not (output / "_SUCCESS").is_file():
        raise ValueError(f"Incomplete joint fine-tuning artifact: {output}")
    manifest = read(output / "manifest.json")
    plan = read(plan_path)
    if (policy not in plan["arms"] or manifest.get("study") != plan["study"] or manifest.get("version") != 1
            or manifest.get("phase") != phase or manifest.get("condition") != policy
            or manifest.get("plan_sha256") != sha256_file(plan_path)
            or not isinstance(manifest.get("files"), dict) or not manifest["files"]):
        raise ValueError(f"Different joint fine-tuning artifact: {output}")
    required = {"report.json", "frames.csv"} if phase == "evaluation" else {"checkpoint.pt", "training_summary.json", "train.jsonl"}
    if not required <= set(manifest["files"]):
        raise ValueError("Joint artifact lacks required results")
    for name, expected in manifest["files"].items():
        path = output / name
        if Path(name).is_absolute() or ".." in Path(name).parts or sha256_file(path) != expected:
            raise ValueError(f"Joint artifact changed: {path}")
    return manifest


def compare_training(left, right, *, steps):
    """Reject input, label, initialization or optimizer-budget drift between arms."""
    keys = ("successful_updates", "optimizer_attempts", "input_frames_seen", "schedule_sha256", "input_tensors_sha256",
            "label_support_sha256", "initial_checkpoint_sha256", "initial_head_sha256")
    if any(key not in left or key not in right or left[key] != right[key] for key in keys):
        raise ValueError("Keep/reset training inputs, label support, initialization, or budgets differ")
    if (left["successful_updates"] != steps or left["optimizer_attempts"] != steps
            or left["input_frames_seen"] != steps * 64):
        raise ValueError("Training did not complete the exact no-skip input/update budget")
    return {key: left[key] for key in keys}
