"""Portable matched-budget long-sequence RGB-distillation study contract."""
from __future__ import annotations

import json
from pathlib import Path

from event_state.dense.protocol import sha256_file
from tools.sequence_memory_protocol import PROFILES, SOURCE, STREAM_POLICY, TRAIN, VALIDATION

STUDY = "long_sequence"
STAMP = "20261209"
ARMS = {
    "E1_b12_skip_long32_a16": dict(sequence_length=32, gradient_accumulation=16, detach_state_every=None),
    "E1_b12_skip_long512_d32": dict(sequence_length=512, gradient_accumulation=1, detach_state_every=32),
    "E1_b12_skip_long512": dict(sequence_length=512, gradient_accumulation=1, detach_state_every=None),
}
LONG_PAIR = ("E1_b12_skip_long512_d32", "E1_b12_skip_long512")


def label(condition, feature=None):
    arm = ARMS[condition]
    cut = "32窓ごと時間勾配切断" if arm["detach_state_every"] else "clip内全区間勾配"
    text = ("E1 Encoder＋LSTM（h蒸留）・12層後スキップ（"
            f"T{arm['sequence_length']}、蓄積{arm['gradient_accumulation']}、{cut}）")
    if feature is None:
        return text
    if feature not in ("z", "h"):
        raise ValueError("Expected z or h readout")
    return text + ("・encoder特徴z" if feature == "z" else "・読み出しh（履歴保持）")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def validate_plan(plan):
    if (plan.get("study") != STUDY or plan.get("version") != 1
            or plan.get("source", {}).get("condition") != SOURCE
            or plan.get("source", {}).get("global_step") != 10000
            or plan.get("split") != dict(train=list(TRAIN), validation=list(VALIDATION))
            or plan.get("arms") != ARMS or plan.get("profiles") != PROFILES
            or plan.get("stream_policy") != STREAM_POLICY):
        raise ValueError("Expected the fixed three-arm common M3ED long-sequence study")
    training = plan["training"]
    fixed = dict(frames_per_update=1024, seed=0, precision="fp16", scaler_init_scale=128.0,
                 scaler_growth_interval=1000000000, warmup_fraction=.01,
                 encoder_execution="whole clip; detach only in temporal module",
                 batching="separate", activation_checkpointing=True)
    if any(training.get(key) != value for key, value in fixed.items()):
        raise ValueError("Matched optimizer/input/precision/detach execution recipe changed")
    if plan.get("measurement") != dict(seed=0, precision="fp16"):
        raise ValueError("Runtime seed/precision differs")
    for key in ("steps", "smoke_steps"):
        if type(training.get(key)) is not int or training[key] < 2:
            raise ValueError("Require at least two fixed successful updates per phase")
    for arm in ARMS.values():
        if arm["sequence_length"] * 2 * arm["gradient_accumulation"] != 1024:
            raise ValueError("Condition frame budget differs")
    if not Path(plan["source"]["checkpoint"]).is_absolute():
        raise ValueError("Expected an absolute source checkpoint")
    if any(not Path(path).is_absolute() for path in plan["paths"].values()):
        raise ValueError("Expected absolute data/cache paths")
    if not plan.get("assets") or not plan.get("data_snapshots"):
        raise ValueError("Missing source/data identities")
    return plan


def verify_plan_files(plan):
    validate_plan(plan)
    for filename, digest in plan["assets"].items():
        if sha256_file(filename) != digest:
            raise ValueError(f"Long-sequence source changed: {filename}")
    for filename, expected in plan["data_snapshots"].items():
        stat = Path(filename).stat()
        if stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            raise ValueError(f"Long-sequence training/cache metadata changed: {filename}")


def checked_artifact(output, plan_path, phase, condition):
    if phase not in ("smoke", "full") or condition not in ARMS:
        raise ValueError("Unknown training phase or condition")
    output, plan_path = Path(output), Path(plan_path)
    if not (output / "_SUCCESS").is_file():
        raise ValueError(f"Incomplete long-sequence artifact: {output}")
    manifest = read(output / "manifest.json")
    if (manifest.get("study") != STUDY or manifest.get("version") != 1
            or manifest.get("phase") != phase or manifest.get("condition") != condition
            or manifest.get("plan_sha256") != sha256_file(plan_path)
            or not {"checkpoint.pt", "training_summary.json", "train.jsonl"} <= set(manifest.get("files", {}))):
        raise ValueError("Different long-sequence artifact identity")
    for filename, digest in manifest["files"].items():
        path = Path(filename)
        if path.is_absolute() or ".." in path.parts or sha256_file(output / path) != digest:
            raise ValueError(f"Changed long-sequence artifact: {output / path}")
    return manifest


def compare_training(reports, plan, phase):
    if set(reports) != set(ARMS):
        raise ValueError("Missing comparison condition")
    steps = plan["training"]["smoke_steps" if phase == "smoke" else "steps"]
    budgets = ("successful_updates", "optimizer_attempts", "optimizer_skips", "input_frames_seen", "frames_per_update",
               "source_checkpoint_sha256")
    for condition, arm in ARMS.items():
        report = reports[condition]
        expected = dict(successful_updates=steps, optimizer_attempts=steps, optimizer_skips=0,
                        input_frames_seen=steps*1024, frames_per_update=1024,
                        source_checkpoint_sha256=plan["source"]["checkpoint_sha256"], **arm)
        if any(report.get(key) != value for key,value in expected.items()):
            raise ValueError(f"Condition did not complete the exact no-skip input/update budget: {condition}")
    initial = [report.get("initial_model_sha256") for report in reports.values()]
    if (any(not isinstance(value,str) or len(value)!=64 for value in initial) or len(set(initial)) != 1):
        raise ValueError("Training arms did not start from identical model tensors")
    left, right = (reports[condition] for condition in LONG_PAIR)
    for key in (*budgets, "input_tensors_sha256", "schedule_sha256"):
        if key not in left or left[key] != right.get(key):
            raise ValueError(f"T512 detach/full comparison differs in {key}")
    return dict(successful_updates_per_arm=steps, input_frames_per_arm=steps*1024,
                frames_per_update=1024, optimizer_skips_per_arm=0,
                initial_model_sha256=initial[0],
                matched_long_input_tensors_sha256=left["input_tensors_sha256"],
                matched_long_schedule_sha256=left["schedule_sha256"],
                short_control_scope="same input/update budget; different clip sampling and random-state initialization")
