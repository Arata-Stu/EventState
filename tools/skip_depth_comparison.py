"""Verify and compare frozen Depth probes at matching LSTM placements."""

import json
import math
from pathlib import Path

from event_state.dense.depth_frame_metrics import F3_FRAME_PROTOCOL
from event_state.dense.protocol import digest, load_protocol, sha256_file
from tools.placement_conditions import FINAL_SKIP_SUITE, SKIP_CONTROLS
from tools.placement_depth_comparison import HASHES, SUPPORT


RECIPE = dict(task="depth", feature="stages", decoder="dav2_vkitti_small", epochs=50,
              batch_size=4, seed=0, learning_rate=2e-4, selection="validation_mae", loss="log_l1",
              minimum=0.1, maximum=80, scale_alignment="none", width=128, in_channels=1536,
              geometry="DSEC full rectified 480x640; M3ED half-scale rectified crop rows4:356")
PARTITION = "whole_frame_by_scene_event_rate"


def _read(path):
    return json.loads(path.read_text())


def _require_fields(path, payload, expected):
    for key, value in expected.items():
        actual = payload.get(key)
        if actual != value or isinstance(actual, bool) and not isinstance(value, bool):
            raise ValueError(f"{path}: unexpected Depth provenance or recipe ({key})")


def _is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _read_head(head, checkpoint, protocol, weights_sha256):
    if not (head / "_SUCCESS").is_file():
        raise FileNotFoundError(f"{head}: missing Depth head completion marker")
    path = head / "config.json"
    cfg = _read(path)
    lineages = dict(backbone_sha256=sha256_file(checkpoint), protocol_sha256=digest(protocol))
    _require_fields(path, cfg, {**RECIPE, **lineages})
    # The archived run receipt binds the initializer if a legacy config omits it.
    if cfg.get("decoder_initialization_sha256", weights_sha256) != weights_sha256:
        raise ValueError(f"{path}: different DPT initializer")
    if cfg.get("protocol", protocol) != protocol:
        raise ValueError(f"{path}: different published Depth split")
    recipe = dict(RECIPE, decoder_initialization_sha256=weights_sha256,
                  protocol_sha256=lineages["protocol_sha256"],
                  normalization_audit=cfg["normalization_audit"],
                  low_activity_metric=cfg["low_activity_metric"],
                  low_activity_threshold=cfg["low_activity_threshold"])
    best = head / "best.pt"
    identity = dict(**lineages, head_sha256=sha256_file(best), task="depth", feature="stages",
                    role="val", state_policy="continuous")
    source = dict(checkpoint=str(checkpoint), head=str(best), head_config=str(path),
                  head_config_sha256=sha256_file(path), **identity)
    return recipe, source, identity


def _read_activity(path, payload, *, identity, protocol, label, manifest, recipe):
    _require_fields(path, payload, {**identity, "protocol": protocol, "units": "meters",
        "metric_aggregation": "valid-pixel pooled; lower errors are better",
        **{key: recipe[key] for key in ("minimum", "maximum", "scale_alignment", "selection", "geometry",
                                        "normalization_audit", "low_activity_metric", "low_activity_threshold")}})
    activity = payload["activity_evaluation"]
    _require_fields(path, activity, dict(condition_label=label, activity_manifest=manifest, partition=PARTITION))
    return activity


def _complete_activity(path, payload, activity, expected_groups):
    for record in (payload, activity):
        if ("depth_frame_metric_protocol" in record
                and record["depth_frame_metric_protocol"] != F3_FRAME_PROTOCOL):
            raise ValueError(f"{path}: unexpected F3 frame metric protocol")
    return (payload.get("depth_frame_metric_protocol") == F3_FRAME_PROTOCOL
            and activity.get("depth_frame_metric_protocol") == F3_FRAME_PROTOCOL
            and activity["groups"].keys() == expected_groups
            and "all" in payload.get("metrics_frame_mean_f3", {})
            and all("metrics_frame_mean_f3" in group for group in activity["groups"].values()))


def _support_hashes(path, payload, activity):
    hashes = {key: activity.get(key) for key in HASHES}
    hashes["manifest_sha256"] = activity["activity_manifest"].get("manifest_sha256")
    for key, value in hashes.items():
        if not _is_sha256(value) or (key in ("samples_targets_sha256", "validity_sha256")
                                     and payload.get(key) != value):
            raise ValueError(f"{path}: absent or inconsistent Depth support digest ({key})")
    return hashes


def _mae(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Depth MAEs must be finite, nonnegative numbers")
    return value


def _validate_groups(path, payload, activity):
    groups = activity["groups"]
    for name, group in groups.items():
        if any(key not in group for key in SUPPORT):
            raise ValueError(f"{path}: incomplete Depth support ({name})")
        mae = group["metrics"]["mae"]
        frame_mae = group["metrics_frame_mean_f3"]["mae"]
        if group["status"] == "ok":
            _mae(mae)
            _mae(frame_mae)
        elif (name == "all" or group["status"] not in ("empty", "no_valid_ground_truth")
              or group["valid_frames"] != 0 or group["valid_pixels"] != 0
              or mae is not None or frame_mae is not None):
            raise ValueError(f"{path}: invalid Depth support or MAE ({name})")
    for field in ("metrics", "metrics_frame_mean_f3"):
        if groups["all"][field] != payload[field]["all"]:
            raise ValueError(f"{path}: all-frame Depth scores differ within activity report ({field})")


def _read_disparity(head, identity, protocol):
    path = head / "disparity_val.json"
    payload = _read(path)
    _require_fields(path, payload["model"], identity)
    if payload.get("role") != "public_val" or "window_ms" not in payload or payload["window_ms"] is not None:
        raise ValueError(f"{path}: expected the DSEC public validation RGB interval")
    sequences = payload["sequences"]
    if sequences.keys() != set(protocol["splits"]["val"]):
        raise ValueError(f"{path}: unexpected DSEC disparity validation sequences")
    support, values = {}, []
    for name, row in sequences.items():
        support[name] = {key: row[key] for key in ("frames", "valid_pixels")}
        if any(type(value) is not int or value <= 0 for value in support[name].values()):
            raise ValueError(f"{path}: missing disparity support for {name}")
        values.append(_mae(row["mae_px"]))
    mae = _mae(payload["mean_sequence_mae_px"])
    if not math.isclose(mae, sum(values) / len(values), rel_tol=1e-12):
        raise ValueError(f"{path}: inconsistent mean sequence disparity MAE")
    return mae, support, dict(disparity_report=str(path), disparity_report_sha256=sha256_file(path))


def load_control(*, dataset, condition, baseline_root, checkpoint, weights_sha256, activity_index, label):
    """Load an original no-skip receipt without mutating the old run or loading torch."""
    if dataset not in ("dsec", "m3ed") or condition not in {SKIP_CONTROLS[key] for key in FINAL_SKIP_SUITE}:
        raise ValueError("Expected a matched no-skip Depth condition on DSEC or M3ED")
    if not _is_sha256(weights_sha256):
        raise ValueError("Expected the SHA-256 of the common Depth initializer")
    baseline_root, checkpoint = Path(baseline_root), Path(checkpoint)
    run_path = baseline_root / "run.json"
    name = f"{dataset}_{condition}"
    protocol = load_protocol(dataset + "_f3")
    run = _read(run_path)
    _require_fields(run_path, run, dict(weights=weights_sha256))
    head = baseline_root / "heads" / name / "stages"
    recipe, source, identity = _read_head(head, checkpoint, protocol, weights_sha256)
    _require_fields(run_path, run["conditions"], {name: identity["backbone_sha256"]})
    source.update(run_receipt=str(run_path), run_receipt_sha256=sha256_file(run_path))

    expected_groups = {"all", *activity_index.groups}
    activity_args = dict(identity=identity, protocol=protocol, label=label,
                         manifest=activity_index.identity, recipe=recipe)
    for filename in ("activity_continuous.json", "activity_continuous_frame_mean.json"):
        path = head / filename
        if not path.is_file():
            continue
        payload = _read(path)
        activity = _read_activity(path, payload, **activity_args)
        if _complete_activity(path, payload, activity, expected_groups):
            break
    else:
        raise FileNotFoundError(f"{head}: missing a complete Depth activity report with F3 frame metrics")
    _support_hashes(path, payload, activity)
    _validate_groups(path, payload, activity)
    source.update(activity_report=str(path), activity_report_sha256=sha256_file(path))
    control = dict(dataset=dataset, condition=condition, label=label, activity=activity,
                   provenance=source, recipe=recipe)
    if dataset == "dsec":
        control["mae_px"], control["disparity_support"], provenance = _read_disparity(head, identity, protocol)
        source.update(provenance)
    return control


def _mae_pair(control, skip, unit):
    delta = None if control is None and skip is None else _mae(skip) - _mae(control)
    return {"no_skip": control, "skip": skip, "delta_" + unit: delta}


def attach_skip_comparison(job, result):
    """Attach paired deltas after verifying the published validation support and recipe."""
    dataset = job["dataset"]
    skip = job["name"].removeprefix(dataset + "_")
    control = job["skip_control"]
    if (dataset not in ("dsec", "m3ed") or skip not in FINAL_SKIP_SUITE
            or job["name"] != f"{dataset}_{skip}" or dataset != control["dataset"]
            or SKIP_CONTROLS[skip] != control["condition"] or result["condition"] != job["label"]):
        raise ValueError(f"Wrong no-skip Depth control for {job['name']}")
    protocol = load_protocol(dataset + "_f3")
    head, checkpoint = Path(job["head"]), Path(job["backbone"])
    weights = control["recipe"]["decoder_initialization_sha256"]
    recipe, source, identity = _read_head(head, checkpoint, protocol, weights)
    if recipe != control["recipe"]:
        raise ValueError(f"{head}: head recipe differs from the paired no-skip control")
    path = Path(job["activity_report"])
    payload = _read(path)
    baseline = control["activity"]
    activity = _read_activity(path, payload, identity=identity, protocol=protocol, label=job["label"],
                              manifest=baseline["activity_manifest"], recipe=recipe)
    if (not _complete_activity(path, payload, activity, baseline["groups"].keys())
            or activity["groups"] != result["activity_groups"]):
        raise ValueError(f"{path}: incomplete or inconsistent activity metrics")
    _validate_groups(path, payload, activity)
    hashes = _support_hashes(path, payload, activity)
    reference_hashes = {key: baseline[key] for key in HASHES}
    reference_hashes["manifest_sha256"] = baseline["activity_manifest"]["manifest_sha256"]
    _require_fields(path, hashes, reference_hashes)
    source.update(activity_report=str(path), activity_report_sha256=sha256_file(path))

    groups = {}
    for name, prior in baseline["groups"].items():
        current = activity["groups"][name]
        if any(prior[key] != current[key] for key in SUPPORT):
            raise ValueError(f"{path}: different evaluation support for {name}")
        groups[name] = dict(status=current["status"],
            pooled_mae_m=_mae_pair(prior["metrics"]["mae"], current["metrics"]["mae"], "m"),
            frame_mean_mae_m=_mae_pair(prior["metrics_frame_mean_f3"]["mae"],
                                       current["metrics_frame_mean_f3"]["mae"], "m"))
    comparison = dict(
        conditions=dict(no_skip=control["condition"], skip=skip),
        condition_labels=dict(no_skip=control["label"], skip=job["label"]),
        provenance=dict(no_skip=control["provenance"], skip=source), recipe=recipe,
        matched_hashes=hashes, groups=groups,
    )
    if dataset == "dsec":
        mae, support, provenance = _read_disparity(head, identity, protocol)
        if support != control["disparity_support"] or mae != result["mae_px"]:
            raise ValueError(f"{head}: disparity support or score differs from the paired result")
        source.update(provenance)
        comparison["disparity_mae_px"] = _mae_pair(control["mae_px"], mae, "px")
    return dict(result, comparison_to_no_skip=comparison)
