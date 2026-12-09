"""Portable, immutable contract and adaptive search for the Stage 1 VRAM probe."""
from __future__ import annotations

import json
from pathlib import Path

from event_state.dense.protocol import sha256_file

STUDY = "sequence_memory_probe"
STAMP = "20261209"
SOURCE = "E1_b12_skip_seq32"
STREAM_POLICY = "native_segments_adaptive_v1"
TRAIN = ("car_urban_day_penno_big_loop", "car_urban_day_penno_small_loop", "car_urban_day_city_hall")
VALIDATION = ("car_urban_day_rittenhouse", "car_urban_day_ucity_small_loop")
PROFILES = {
    "joined": dict(batching="joined", checkpoint=False,
                   label="E1 Encoder＋LSTM（h蒸留）・12層後スキップ・R/S同時計算"),
    "separate": dict(batching="separate", checkpoint=False,
                     label="E1 Encoder＋LSTM（h蒸留）・12層後スキップ・R/S逐次計算"),
    "checkpoint_separate": dict(batching="separate", checkpoint=True,
                     label="E1 Encoder＋LSTM（h蒸留）・12層後スキップ・R/S逐次＋ViT再計算"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_plan(plan):
    if (plan.get("study") != STUDY or plan.get("version") != 1
            or plan.get("source", {}).get("condition") != SOURCE
            or plan.get("source", {}).get("global_step") != 10000
            or plan.get("profiles") != PROFILES
            or plan.get("split") != dict(train=list(TRAIN), validation=list(VALIDATION))):
        raise ValueError("Expected the fixed three-profile M3ED Stage 1 memory probe")
    sampling = dict(sequence_lengths_base=32, random_batch_size=1, stream_batch_size=1,
                    gradient_accumulation=1, detach_state_every=None)
    if plan.get("sampling") != sampling:
        raise ValueError("Expected R1+S1 full in-clip BPTT, detached between optimizer updates")
    if plan.get("stream_policy") not in (None, STREAM_POLICY):
        raise ValueError("Unknown Stream segmentation policy")
    measure = plan["measurement"]
    if (measure.get("precision") != "fp16" or measure.get("seed") != 0
            or type(measure.get("successful_steps")) is not int or measure["successful_steps"] < 2
            or type(measure.get("max_attempts")) is not int
            or measure["max_attempts"] < measure["successful_steps"]):
        raise ValueError("Require FP16 seed0 and at least two actual successful AdamW updates")
    search = plan["search"]
    lower, upper, resolution = (search[k] for k in ("min_length", "max_length", "resolution"))
    if (any(type(v) is not int for v in (lower, upper, resolution)) or resolution != 16
            or lower < 32 or upper < lower or lower % resolution or upper % resolution
            or type(search.get("refine")) is not bool):
        raise ValueError("Use lengths >=32 in multiples of16 and a finite tested cap")
    if not Path(plan["source"]["checkpoint"]).is_absolute():
        raise ValueError("Checkpoint path must be absolute")
    if any(not Path(path).is_absolute() for path in plan["paths"].values()):
        raise ValueError("Data paths must be absolute")
    for key in ("assets", "data_snapshots"):
        if not isinstance(plan.get(key), dict) or not plan[key]:
            raise ValueError("Expected immutable source/implementation and data identities")
    return plan


def stream_layout(plan, length, counts):
    """Choose native full-clip segmentation before allocating CUDA/model data.

    Retain the source's segments when full clips and a state-carry path exist.
    Fall back uniformly to one segment for all profiles at long T. This is a
    resource-probe policy; it does not change existing Stage 1 training runners.
    """
    if (type(length) is not int or length < 1 or set(counts) != set(plan["split"]["train"])
            or any(type(value) is not int or value < 0 for value in counts.values())):
        raise ValueError("Invalid common-train window counts or sequence length")
    configured = plan["source"]["config"]["training"]["sampling"].get("stream_segments_per_sequence", 1)
    if type(configured) is not int or configured < 1:
        raise ValueError("Invalid source Stream segment count")
    clips = {name: value // length for name, value in counts.items()}
    parts = configured
    if plan.get("stream_policy") == STREAM_POLICY:
        parts = min(configured, min(clips.values()))
        # Two available clips split into two one-clip lanes cannot carry any
        # recurrent state. A single lane retains that real adjacent-clip path.
        if parts > 1 and max(clips.values()) <= parts:
            parts = 1
    reason = None
    if min(clips.values()) < 1:
        reason = "At least one common train sequence cannot supply one full clip"
    elif parts < 1 or min(clips.values()) < parts:
        reason = "Fixed source Stream segmentation cannot be supplied at this T"
    elif max(clips.values()) <= parts:
        reason = "No native Stream segment supplies two consecutive full clips for state-carry measurement"
    return dict(configured_segments_per_sequence=configured,
                segments_per_sequence=parts, full_clips_by_sequence=clips,
                supported=reason is None, reason=reason,
                policy=plan.get("stream_policy", "source_fixed"))


def verify_plan_files(plan):
    validate_plan(plan)
    for filename, digest in plan["assets"].items():
        if sha256_file(filename) != digest:
            raise ValueError(f"Sequence-memory probe source changed: {filename}")
    # Large prepared/cache payloads are size/mtime-bound; metadata and source
    # checkpoint are byte-hashed. Actual consumed tensor bytes are hashed too.
    for filename, expected in plan["data_snapshots"].items():
        stat = Path(filename).stat()
        if stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            raise ValueError(f"Prepared training/cache file changed: {filename}")


def checked_trial(output, plan_path, profile, length):
    output = Path(output)
    if not (output / "_SUCCESS").is_file():
        raise ValueError(f"Incomplete memory measurement: {output}")
    manifest = read(output / "manifest.json")
    if (manifest.get("study") != STUDY or manifest.get("version") != 1
            or manifest.get("plan_sha256") != sha256_file(plan_path)
            or manifest.get("profile") != profile or manifest.get("sequence_length") != length
            or "result.json" not in manifest.get("files", {})):
        raise ValueError("Different memory measurement identity")
    for name, digest in manifest["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or sha256_file(output / path) != digest:
            raise ValueError(f"Changed measurement artifact: {output / path}")
    result = read(output / "result.json")
    plan = read(plan_path)
    if (result.get("status") not in ("ok", "oom", "unsupported_length")
            or result.get("plan_sha256") != manifest["plan_sha256"]
            or result.get("source_checkpoint_sha256") != plan["source"]["checkpoint_sha256"]
            or result.get("profile") != profile or result.get("sequence_length") != length):
        raise ValueError("Result is not a recorded capacity measurement")
    if result["status"] == "ok":
        if (result.get("successful_updates") != plan["measurement"]["successful_steps"]
                or result.get("optimizer_attempts", 0) > plan["measurement"]["max_attempts"]
                or result.get("optimizer_skips") != result["optimizer_attempts"] - result["successful_updates"]
                or result.get("input_frames_seen") != 2 * length * result["optimizer_attempts"]
                or result.get("frames_per_update") != 2 * length):
            raise ValueError("Fit claim lacks the actual optimizer/input budget")
    return result


def search_state(results, search):
    """Return the next isolated trial; only explicit CUDA OOM provides a bound."""
    lower, cap, resolution = (search[k] for k in ("min_length", "max_length", "resolution"))
    by_length = {r["sequence_length"]: r for r in results}
    if len(by_length) != len(results):
        raise ValueError("Ambiguous duplicate memory measurements")
    for length, result in by_length.items():
        if (type(length) is not int or length < lower or length > cap or length % resolution
                or result["status"] not in ("ok", "oom", "unsupported_length")):
            raise ValueError("Invalid memory search observation")
    hardware = {(r.get("gpu_name"), r.get("device_total_bytes")) for r in results}
    if len(hardware) > 1:
        raise ValueError("A profile moved across different GPU models/capacities; use homogeneous GPUs")
    successful = [t for t, r in by_length.items() if r["status"] == "ok"]
    failures = [t for t, r in by_length.items() if r["status"] == "oom"]
    best, first_oom = max(successful, default=None), min(failures, default=None)
    if best is not None and first_oom is not None and best >= first_oom:
        raise ValueError("Contradictory fit/OOM bracket")
    state = dict(largest_tested_successful_length=best, smallest_observed_oom_length=first_oom,
                 next_length=None, termination=None)
    if any(r["status"] == "unsupported_length" for r in results):
        state["termination"] = "training_input_length_bound"
    elif not results:
        state["next_length"] = lower
    elif first_oom is None:
        if best == cap:
            state["termination"] = "tested_cap_passed"
        else:
            state["next_length"] = min(best * 2, cap)
    elif best is None:
        state["termination"] = "below_tested_minimum"
    elif not search["refine"] or first_oom - best <= resolution:
        state["termination"] = "observed_oom_bracket"
    else:
        state["next_length"] = ((best + first_oom) // (2 * resolution)) * resolution
    if state["next_length"] in by_length:
        raise ValueError("Adaptive search would repeat a measurement")
    return state


def compare_input_prefixes(results):
    """Execution profiles use the same native joined samplers at every fixed T."""
    by_length = {}
    for r in results:
        by_length.setdefault(r["sequence_length"], []).append(r)
    compared = 0
    for length, trials in by_length.items():
        for index in range(max((len(r.get("steps", [])) for r in trials), default=0)):
            shared = []
            for trial in trials:
                if len(trial.get("steps", [])) <= index:
                    continue
                records = trial["steps"][index]["inputs"]
                shared.append(sorted(records, key=lambda v: v["branch"]))
            if len(shared) > 1:
                if any(v != shared[0] for v in shared[1:]):
                    raise ValueError(f"Input tensors/schedule differ across profiles at T{length}, attempt {index+1}")
                compared += 1
    return dict(compared_attempts=compared, policy="compare matching observed attempt prefixes at each common T")
