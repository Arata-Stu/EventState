#!/usr/bin/env python3
"""Fit z-only Semantic heads from four existing, final-stage recurrent checkpoints."""
import argparse
from copy import copy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.common_protocol import audit_common, load_common
from event_state.dense.protocol import sha256_file
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.run_temporal_downstream import idle_gpus
from tools.temporal_downstream_semantic import build_semantic_job, run_semantic_job, _split

DATASETS = ("dsec", "m3ed")
CONDITIONS = ("E1", "E1_convlstm", "E2", "E1_b12_skip")
GROUPS = ("all", "p00_20", "p20_40", "p40_60", "p60_80", "p80_100")
LABELS = {
    "E0": "E0 Encoder（z蒸留）",
    "E1": "E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM",
    "E1_convlstm": "E1 Encoder＋LSTM（h蒸留）・ConvLSTM",
    "E2": "E2 Encoder＋LSTM（z+h蒸留）・Patchwise LSTM",
    "E1_b12_skip": "E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ",
}
HASHES = ("samples_sha256", "samples_targets_sha256", "activity_assignments_sha256", "validity_support_sha256")
REFERENCE = ROOT / "docs/evaluation_records/20261115_semantic_depth_activity_metrics.json"
PATH_ARGS = ("data", "output", "scratch", "stage1_root", "convlstm_root", "skip_root", "activity_root",
             "baseline_semantic_config", "m3ed_target_root", "statistics")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def label(condition):
    return LABELS[condition] + "・推論はencoderのみ（z）"


def requested_jobs(a):
    return [(ds, condition) for condition in a.conditions for ds in a.datasets]


def checkpoint_path(a, dataset, condition):
    root = a.convlstm_root if condition == "E1_convlstm" else a.skip_root if condition == "E1_b12_skip" else a.stage1_root
    return root / f"{dataset}_{condition}_w1/checkpoints/step_00099999.pt"


def validate_checkpoint(config, dataset, condition, global_step):
    """Reject old pools, other temporal placements and differently trained objectives."""
    if dataset not in DATASETS or condition not in CONDITIONS:
        raise ValueError("Unsupported encoder-only Semantic condition")
    temporal, loss, training = config["model"]["temporal"], config["loss"], config["training"]
    expected_type = "convlstm" if condition == "E1_convlstm" else "four_stage_lstm" if condition == "E1_b12_skip" else "lstm"
    if (config["dataset"]["name"] != dataset or config.get("seed") != 0
            or global_step != 99999 or training.get("max_steps") != 99999
            or temporal.get("type") != expected_type
            or any(temporal.get(k) != 384 for k in ("input_dim", "hidden_dim", "output_dim"))
            or not loss.get("h_distill", {}).get("enabled")
            or loss["h_distill"].get("cosine_weight") != 1 or loss["h_distill"].get("mse_weight") != 1
            or config["dataset"].get("activity_mask", False)
            or training.get("event_dropout", {}).get("enabled", False)):
        raise ValueError(f"Different Stage 1 recipe: {dataset} {condition}")
    z = loss.get("z_objective", {})
    if z.get("type") != ("direct_dino" if condition == "E2" else "none") or z.get("weight") != (1 if condition == "E2" else 0):
        raise ValueError(f"Different z objective: {dataset} {condition}")
    if loss.get("kind", "cosine") not in ("cosine", "cosine_mse", "distillation"):
        raise ValueError(f"Different distillation loss: {dataset} {condition}")
    if condition == "E1_b12_skip":
        if temporal.get("after_blocks") != [12] or temporal.get("residual_skip") is not True:
            raise ValueError("Only a final-stage residual LSTM can be compared as this z readout")
    elif temporal.get("num_layers", 1) != 1:
        raise ValueError("Expected the single final-stage recurrent layer")
    audit_common(config)


def checked_checkpoints(a):
    # Loading checkpoints is confined to explicit server preflight/execution.
    from event_state.training import load_checkpoint_config_metadata
    result = {}
    for ds, condition in requested_jobs(a):
        path = checkpoint_path(a, ds, condition)
        metadata = load_checkpoint_config_metadata(path)
        validate_checkpoint(metadata.config, ds, condition, metadata.global_step)
        result[f"{ds}_{condition}"] = dict(checkpoint=str(path), backbone_sha256=sha256_file(path),
                                           seed=0, global_step=metadata.global_step)
    return result


def project_path(value):
    """Relocate archived server paths only when they belong to this project."""
    value = Path(value)
    server = Path("/home/iASL/Arata_repo/EventState")
    if value.is_relative_to(server):
        return ROOT / value.relative_to(server)
    return value if value.is_absolute() else ROOT / value


def reference_rows():
    return {(r["condition"].split("_", 1)[0], r["condition"].split("_", 1)[1]): r
            for r in read(REFERENCE)["results"] if r["task"] == "semantic"}


def support_checked(activity, reference):
    if (activity.get("activity_manifest", {}).get("manifest_sha256") != reference["manifest_sha256"]
            or any(activity.get(k) != reference[k] for k in HASHES)
            or set(activity.get("groups", {})) != set(GROUPS)):
        raise ValueError("Semantic samples, targets, activity assignments or validity differ")
    scores = {}
    for group in GROUPS:
        actual, expected = activity["groups"][group], reference["groups"][group]
        if (actual.get("frames") != expected["frames"] or actual.get("valid_pixels") != expected["valid_pixels"]
                or actual.get("metrics", {}).get("class_support") != expected["metrics"]["class_support"]):
            raise ValueError(f"Semantic support differs in {group}")
        score = actual["metrics"]["mIoU"]
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid Semantic mIoU in {group}")
        scores[group] = score
    return scores


def head_recipe(dataset, feature, head):
    """Verify current head protocol without requiring deleted feature payloads."""
    config = read(Path(head).parent / "config.json")
    manifest = ROOT / "tools/manifests" / ("dsec_semantic_split.yaml" if dataset == "dsec" else "m3ed_semantic_common_v1.yaml")
    if sha256_file(project_path(config["split_manifest"])) != sha256_file(manifest):
        raise ValueError("Head uses a different Semantic split")
    expected = dict(seed=0, feature=feature, num_classes=11, in_channels=384, head_type="linear", loss="ce",
                    precision="fp16", batch_size=8, learning_rate=2e-4, weight_decay=.05,
                    horizontal_flip_probability=.5, ignore_index=255,
                    label_size=[440 if dataset == "dsec" else 352, 640])
    if dataset == "dsec":
        split = _split(manifest)
        expected.update(protocol="official-final", training_sequences=split["train"] + split["val"],
                        activity_active_weight=1., activity_inactive_weight=1.)
        epoch = config.get("selected_development_epoch")
        if type(epoch) is not int or not 0 <= epoch < 50 or config.get("epochs") != epoch + 1:
            raise ValueError("DSEC final head did not refit the development-selected duration")
    else:
        split = load_common("m3ed")["splits"]
        expected.update(epochs=50, validate_every=5, evaluation_role="validation",
                        training_sequences=split["train"], validation_sequences=split["val"])
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Different current Semantic head recipe: {head}")
    return {k: v for k, v in expected.items() if k not in ("feature",)}, config


def control_paths(dataset, condition):
    if condition == "E1_b12_skip":
        directory = ROOT / "outputs/stage2_final_skip_semantic_20261128" / f"{dataset}_{condition}"
        receipt = read(directory / "verified.json")
        return project_path(receipt["report"]), project_path(receipt["head"]), receipt
    if condition == "E1_convlstm":
        directory = ROOT / "outputs" / ("stage2_temporal_remaining_20261117/dsec_semantic" if dataset == "dsec"
                                         else "stage2_m3ed_semantic_convlstm_20261117")
        return directory / ("activity_test.json" if dataset == "dsec" else "h/activity_groups.json"), \
            directory / ("final/last.pt" if dataset == "dsec" else "h/best.pt"), \
            (read(directory / "result.json") if (directory / "result.json").is_file() else {})
    directory = ROOT / "outputs" / ("stage2_dsec_semantic_linear_20261109" if dataset == "dsec"
                                     else "stage2_m3ed_semantic_linear_20261109") / condition
    feature = "z" if condition == "E0" else "h"
    return project_path(reference_rows()[dataset, condition]["report"]), \
        directory / ("final/last.pt" if dataset == "dsec" else f"{feature}/best.pt"), {}


def load_control(dataset, condition, checkpoint=None):
    reference = reference_rows()[dataset, "E1"]
    report_path, head, receipt = control_paths(dataset, condition)
    report = read(report_path)
    feature = "z" if condition == "E0" else "h"
    role = "test" if dataset == "dsec" else "validation"
    head_sha = sha256_file(head)
    activity = report["activity_evaluation"]
    if (report.get("role") != role or report.get("feature") != feature
            or activity.get("head_sha256") != head_sha
            or activity.get("state_policy_by_sequence") != reference["state_policy_by_sequence"]):
        raise ValueError(f"Different existing Semantic control: {dataset} {condition}")
    scores = support_checked(activity, reference)
    if receipt and (receipt.get("head_sha256") not in (None, head_sha)
                    or receipt.get("mIoU") not in (None, scores)):
        raise ValueError("Existing Semantic receipt differs from its current head/report")
    if condition in ("E0", "E1", "E2"):
        archive = reference_rows()[dataset, condition]
        if head_sha != archive["head_sha256"] or scores != {g: archive["groups"][g]["metrics"]["mIoU"] for g in GROUPS}:
            raise ValueError("Existing head or scores differ from the current archived control")
    recipe, config = head_recipe(dataset, feature, head)
    expected_sha = checkpoint["backbone_sha256"] if checkpoint else None
    candidates = [receipt.get("backbone_sha256"), report.get("backbone_sha256"), config.get("backbone_sha256")]
    provenance = "archived_head_only"
    recorded_sha = next((v for v in candidates if v), None)
    if expected_sha and any(v and v != expected_sha for v in candidates):
        raise ValueError("Existing h control references another Stage 1 checkpoint")
    cache = config.get("feature_cache_dir")
    if expected_sha and not recorded_sha and cache:
        sequences = [*recipe["training_sequences"], *reference["state_policy_by_sequence"]]
        paths = [project_path(cache) / sequence / "metadata.json" for sequence in dict.fromkeys(sequences)]
        if paths and all(path.is_file() for path in paths):
            if any(read(path).get("checkpoint_sha256") != expected_sha for path in paths):
                raise ValueError("Existing h cache was produced by another Stage 1 checkpoint")
            recorded_sha = expected_sha
    if recorded_sha:
        provenance = "backbone_and_head_verified" if expected_sha else "archived_head_with_backbone_digest"
    if condition == "E1_b12_skip" and (receipt.get("seed") != 0 or receipt.get("global_step") != 99999
                                       or receipt.get("condition") != condition or receipt.get("dataset") != dataset):
        raise ValueError("Different final-skip Semantic receipt")
    return dict(dataset=dataset, condition=condition, label=LABELS[condition], feature=feature, role=role,
                head=str(head), head_sha256=head_sha, report=str(report_path), report_sha256=sha256_file(report_path),
                backbone_sha256=recorded_sha, backbone_match_verified=bool(expected_sha and recorded_sha == expected_sha),
                provenance=provenance, mIoU=scores, head_recipe=recipe)


def load_controls(a, checkpoints):
    baseline = {ds: load_control(ds, "E0") for ds in a.datasets}
    retained = {f"{ds}_{condition}": load_control(ds, condition, checkpoints[f"{ds}_{condition}"])
                for ds, condition in requested_jobs(a)}
    for key, row in retained.items():
        if row["head_recipe"] != baseline[row["dataset"]]["head_recipe"]:
            raise ValueError(f"Existing z and h controls have different recipes: {key}")
    return baseline, retained


def verify_worker_inputs(a, dataset, condition, checkpoint):
    """Recheck the assigned checkpoint and control snapshots before using the GPU."""
    saved = read(a.output / "inputs.json")
    key = f"{dataset}_{condition}"
    paths = {k: str(getattr(a, k)) for k in PATH_ARGS if k not in ("output", "scratch")}
    if (saved.get("study") != "encoder_only_semantic" or saved.get("readout") != "encoder_only_z"
            or saved.get("paths") != paths or saved.get("checkpoints", {}).get(key) != checkpoint
            or saved.get("controls", {}).get("E0", {}).get(dataset) != load_control(dataset, "E0")
            or saved.get("controls", {}).get("h", {}).get(key) != load_control(dataset, condition, checkpoint)):
        raise ValueError("Worker inputs or control heads changed since parent validation")


def estimate_bytes(a, dataset, checkpoint):
    if dataset == "dsec":
        return build_semantic_job(a, checkpoint=checkpoint, name="estimate-" + uuid4().hex,
                                  label="encoder-only z estimate", feature="z", encoder_only=True)["cache_bytes"]
    import h5py
    import hdf5plugin  # noqa: F401 - register the target compression filters
    import numpy as np
    split = load_common("m3ed")["splits"]
    frames = 0
    for sequence in (*split["train"], *split["val"]):
        with h5py.File(a.m3ed_target_root / sequence / "targets.h5") as target:
            frames += int(np.count_nonzero(target["semantics_frame_valid"][1:]))
    return frames * (384 * 22 * 40 * 2 + 4096)


def m3ed_command(a, checkpoint, cache, output, condition):
    return [sys.executable, "-u", str(ROOT / "tools/run_common_m3ed_semantic.py"), "--checkpoint", str(checkpoint),
            "--prepared-root", str(a.data / "m3ed_cache/half_dagr"), "--target-root", str(a.m3ed_target_root),
            "--statistics", str(a.statistics), "--cache", str(cache), "--output", str(output),
            "--features", "z", "--encoder-only", "--activity-manifest", str(a.activity_root / "m3ed.json"),
            "--condition-label", label(condition)]


def verified_result(a, dataset, condition, checkpoint, reference, attempt):
    directory = a.output / f"{dataset}_{condition}" / attempt
    if Path(attempt).name != attempt or not attempt.startswith("run-") or not (directory / "_SUCCESS").is_file():
        raise ValueError("Incomplete or unsafe Semantic attempt")
    head = directory / ("final/last.pt" if dataset == "dsec" else "z/best.pt")
    report_path = directory / ("activity_test.json" if dataset == "dsec" else "z/activity_groups.json")
    report = read(report_path)
    config_recipe, config = head_recipe(dataset, "z", head)
    expected = dict(encoder_only=True, readout="encoder_only_z", backbone_sha256=checkpoint["backbone_sha256"])
    if any(report.get(k) != v or config.get(k) != v for k, v in expected.items()):
        raise ValueError("Head/report do not prove the requested encoder-only readout")
    activity = report["activity_evaluation"]
    role = "test" if dataset == "dsec" else "validation"
    if (report.get("feature") != "z" or report.get("role") != role
            or activity.get("condition_label") != label(condition)
            or activity.get("head_sha256") != sha256_file(head)):
        raise ValueError("Different encoder-only Semantic report/head")
    scores = support_checked(activity, reference)
    if type(report.get("mIoU")) not in (int, float) or not math.isclose(report["mIoU"], scores["all"], abs_tol=1e-12):
        raise ValueError("Overall Semantic score differs from the activity report")
    # The extractor keeps the existing continuous-timeline contract but executes no temporal model.
    if activity.get("state_policy_by_sequence") != reference["state_policy_by_sequence"]:
        raise ValueError("Encoder-only test timeline differs from the comparison support")
    if dataset == "dsec":
        records = [json.loads(line) for line in (directory / "development/metrics.jsonl").read_text().splitlines()]
        if (not records or any(r.get("epoch") != i or type(r.get("val/mIoU")) not in (int, float)
                              or not math.isfinite(r["val/mIoU"]) or not 0 <= r["val/mIoU"] <= 1
                              for i, r in enumerate(records))
                or config["selected_development_epoch"] != max(records, key=lambda r: r["val/mIoU"])["epoch"]):
            raise ValueError("DSEC refit is not selected by development mIoU")
    return dict(dataset=dataset, condition=condition, label=label(condition), feature="z", **expected,
                role=role, seed=0, global_step=99999, checkpoint=checkpoint["checkpoint"], attempt=attempt,
                head=str(head), head_sha256=sha256_file(head), report=str(report_path),
                report_sha256=sha256_file(report_path), head_recipe=config_recipe, mIoU=scores,
                comparison_hashes={k: activity[k] for k in HASHES})


def verify_saved(a, dataset, condition, checkpoint, reference):
    path = a.output / f"{dataset}_{condition}/verified.json"
    saved = read(path)
    actual = verified_result(a, dataset, condition, checkpoint, reference, saved["attempt"])
    if any(saved.get(k) != v for k, v in actual.items()):
        raise ValueError(f"Saved encoder-only results changed: {path}")
    return saved


def run_probe(a, dataset, condition, checkpoint, reference, lock_fd):
    started = time.time()
    base_status = dict(started_at=started, pid=os.getpid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    def status(value):
        if a.worker_status:
            save(a.worker_status, dict(base_status, **value))
    key = f"{dataset}_{condition}"
    directory = a.output / key
    attempt = "run-" + uuid4().hex[:12]
    output, cache = directory / attempt, a.scratch / key / attempt
    if cache.exists() or output.exists():
        raise FileExistsError("Preserving an existing Semantic attempt")
    status(dict(phase="validating encoder-only job", remaining_cache_bytes=a.worker_cache_bytes))
    cache.parent.mkdir(parents=True, exist_ok=True)
    owner_path = cache.parent / (attempt + ".owner.json")
    if owner_path.exists():
        raise FileExistsError(f"Preserving an existing cache owner: {owner_path}")
    owner = dict(cache=str(cache), output=str(output), backbone_sha256=checkpoint["backbone_sha256"], readout="encoder_only_z")
    save(owner_path, owner)
    if dataset == "dsec":
        settings = copy(a)
        settings.output, settings.scratch, settings.parent_lock_fd = directory, cache.parent, lock_fd
        job = build_semantic_job(settings, checkpoint=Path(checkpoint["checkpoint"]), name=attempt,
                                  label=label(condition), feature="z", encoder_only=True)
        job["name"] = key
        run_semantic_job(settings, job, status_callback=status)
    else:
        command = m3ed_command(a, checkpoint["checkpoint"], cache, output, condition)
        command += ["--parent-lock-fd", str(lock_fd)]
        if a.worker_status:
            command += ["--worker-status", str(a.worker_status)]
        subprocess.run(command, cwd=ROOT, check=True, pass_fds=(lock_fd,))
    result = verified_result(a, dataset, condition, checkpoint, reference, attempt)
    result.update(cache=str(cache), started_at=started, finished_at=time.time())
    result["wall_seconds"] = result["finished_at"] - started
    save(directory / "verified.json", result)
    if cache.exists():
        if (cache.is_symlink() or not cache.resolve().is_relative_to(a.scratch.resolve())
                or read(owner_path) != owner):
            raise ValueError(f"Cache ownership differs; preserving cache: {cache}")
        shutil.rmtree(cache)
    owner_path.unlink(missing_ok=True)
    status(dict(phase="completed", remaining_cache_bytes=0))
    print(f"[{key}] {label(condition)} | mIoU={100 * result['mIoU']['all']:.3f}%", flush=True)
    return result


def write_summary(a, baseline, retained, fitted, *, workers_finished=False):
    comparisons = {}
    for key, result in fitted.items():
        old = retained[key]
        e0 = baseline[result["dataset"]]
        if result["head_recipe"] != e0["head_recipe"]:
            raise ValueError("New z and existing controls used different head recipes")
        comparisons[key] = dict(
            delta_from_E0_z_pp={g: 100 * (result["mIoU"][g] - e0["mIoU"][g]) for g in GROUPS},
            delta_from_own_h_pp={g: 100 * (result["mIoU"][g] - old["mIoU"][g]) for g in GROUPS},
            own_h_backbone_match_verified=old["backbone_match_verified"], control_provenance=old["provenance"])
    save(a.output / "summary.json", dict(study="encoder_only_semantic", mIoU_unit="fraction",
        effect_unit="percentage points", readout="encoder_only_z", baseline=baseline,
        retained_h=retained, encoder_only_z=fitted, comparisons=comparisons,
        requested_jobs=[f"{ds}_{c}" for ds, c in requested_jobs(a)]))
    marker = a.output / "_SUCCESS"
    if workers_finished and len(fitted) == len(requested_jobs(a)):
        marker.write_text("All requested encoder-only Semantic workers and comparisons verified.\n")
    else:
        marker.unlink(missing_ok=True)


def worker_command(a, job, status, result, lock_fd):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute", "--worker", job["dataset"],
               job["condition"], "--worker-status", str(status), "--worker-result", str(result),
               "--parent-lock-fd", str(lock_fd), "--worker-cache-bytes", str(job["remaining_cache_bytes"])]
    for name in PATH_ARGS:
        command += ["--" + name.replace("_", "-"), str(getattr(a, name))]
    return command


def dispatch(a, gpus, checkpoints, baseline, retained, lock):
    (a.output / "_SUCCESS").unlink(missing_ok=True)
    references = reference_rows()
    fitted, pending, sizes = {}, [], {}
    for ds, condition in requested_jobs(a):
        key = f"{ds}_{condition}"
        if (a.output / key / "verified.json").is_file():
            fitted[key] = verify_saved(a, ds, condition, checkpoints[key], references[ds, "E1"])
        else:
            if ds not in sizes:
                sizes[ds] = estimate_bytes(a, ds, Path(checkpoints[key]["checkpoint"]))
            pending.append(dict(name=key, dataset=ds, condition=condition, label=label(condition), kind="semantic",
                                checkpoint=checkpoints[key]["checkpoint"], remaining_cache_bytes=sizes[ds]))
    plan = dict(study="encoder_only_semantic", readout="encoder_only_z", jobs=[
        dict(name=f"{ds}_{condition}", dataset=ds, condition=condition, label=label(condition),
             checkpoint=checkpoints[f"{ds}_{condition}"]["checkpoint"])
        for ds, condition in requested_jobs(a)], gpus=list(gpus))
    save(a.output / "plan.json", plan)
    write_summary(a, baseline, retained, fitted)
    def completed(key, worker_result):
        ds, condition = worker_result["dataset"], worker_result["condition"]
        if key != f"{ds}_{condition}" or (ds, condition) not in requested_jobs(a):
            raise ValueError("Worker returned another Semantic condition")
        fitted[key] = verify_saved(a, ds, condition, checkpoints[key], references[ds, "E1"])
        if load_controls(a, checkpoints) != (baseline, retained):
            raise ValueError("Control heads changed while encoder-only workers were running")
        write_summary(a, baseline, retained, fitted)
    if pending:
        a.scratch.mkdir(parents=True, exist_ok=True)
        print(f"GPU pool {','.join(gpus)} | {len(pending)} pending jobs | temporary cache need "
              f"{sum(j['remaining_cache_bytes'] for j in pending) / 2**30:.1f} GiB total; "
              f"free {shutil.disk_usage(a.scratch).free / 2**30:.1f} GiB", flush=True)
        run_parallel(pending, gpus, scratch=a.scratch, state_dir=a.output / "logs" / ("dispatch-" + uuid4().hex),
                     lock_fd=lock.fileno(), idle_devices=idle_placement_gpus,
                     worker_command=lambda job, sp, rp: worker_command(a, job, sp, rp, lock.fileno()),
                     on_complete=completed)
    if load_controls(a, checkpoints) != (baseline, retained):
        raise ValueError("Control heads changed before final verification")
    write_summary(a, baseline, retained, fitted, workers_finished=True)
    print(f"Completed {len(fitted)} encoder-only Semantic jobs: {a.output / 'summary.json'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--data", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    outputs = ROOT / "outputs"
    p.add_argument("--output", type=Path, default=outputs / "stage2_encoder_only_semantic_20261206")
    p.add_argument("--scratch", type=Path)
    p.add_argument("--stage1-root", type=Path, default=outputs / "stage1_joined_baseline_full_20261107")
    p.add_argument("--convlstm-root", type=Path, default=outputs / "stage1_temporal_full_20261115")
    p.add_argument("--skip-root", type=Path, default=outputs / "stage1_final_skip_full_20261128")
    p.add_argument("--activity-root", type=Path, default=outputs / "semantic_depth_activity_20261110/manifests")
    p.add_argument("--baseline-semantic-config", type=Path, default=outputs / "stage2_dsec_semantic_linear_20261109/E1/final/config.json")
    p.add_argument("--m3ed-target-root", type=Path, default=outputs / "stage2_m3ed_semantic_linear_20261109/E1/targets")
    p.add_argument("--statistics", type=Path, default=outputs / "stage1_joined_baseline_full_20261107/m3ed_common.json")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--status", action="store_true")
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    p.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--worker-cache-bytes", type=int, help=argparse.SUPPRESS)
    p.add_argument("--parent-lock-fd", type=int, help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        gpus = parse_gpus(a.gpus)
    except ValueError as error:
        p.error(str(error))
    if len(set(a.datasets)) != len(a.datasets) or len(set(a.conditions)) != len(a.conditions):
        p.error("Datasets and conditions must be unique")
    a.scratch = a.scratch or a.data / "downstream_scratch" / a.output.name
    for name in PATH_ARGS:
        setattr(a, name, getattr(a, name).expanduser().resolve())
    a.project_root = ROOT
    if a.status:
        path = a.output / "summary.json"
        fitted = read(path).get("encoder_only_z", {}) if path.is_file() else {}
        for ds, condition in requested_jobs(a):
            key = f"{ds}_{condition}"
            print(f"[{key}] {label(condition)} | " + ("verified head" if key in fitted else "pending / no verified receipt"))
        print(f"{len(fitted)}/{len(requested_jobs(a))} | 完了印={(a.output / '_SUCCESS').is_file()}")
        return
    if a.worker:
        ds, condition = a.worker
        if (ds not in DATASETS or condition not in CONDITIONS or not a.execute
                or a.parent_lock_fd is None or a.worker_status is None or a.worker_result is None
                or type(a.worker_cache_bytes) is not int or a.worker_cache_bytes < 0):
            p.error("Expected a worker assigned by this launcher")
        if not os.path.samestat(os.fstat(a.parent_lock_fd), (a.output / ".lock").stat()):
            raise ValueError("Worker received another output's lock")
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
            raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
        a.datasets, a.conditions = [ds], [condition]
        checkpoint = checked_checkpoints(a)[f"{ds}_{condition}"]
        verify_worker_inputs(a, ds, condition, checkpoint)
        result = run_probe(a, ds, condition, checkpoint, reference_rows()[ds, "E1"], a.parent_lock_fd)
        save(a.worker_result, result)
        return
    for ds, condition in requested_jobs(a):
        print(f"[{ds}_{condition}] {label(condition)} | existing Stage 1: {checkpoint_path(a, ds, condition)}")
    if not (a.preflight or a.execute):
        print(f"{len(requested_jobs(a))} new z-only Semantic jobs, zero Stage 1 training. "
              f"GPU pool {','.join(gpus)}. Use --preflight or --execute on sig-gpu5.")
        return
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    checkpoints = checked_checkpoints(a)
    baseline, retained = load_controls(a, checkpoints)
    if a.preflight:
        for ds, condition in requested_jobs(a):
            checkpoint = Path(checkpoints[f"{ds}_{condition}"]["checkpoint"])
            if ds == "dsec":
                build_semantic_job(a, checkpoint=checkpoint, name="preflight-" + uuid4().hex,
                                   label=label(condition), feature="z", encoder_only=True)
            else:
                subprocess.run([*m3ed_command(a, checkpoint, a.scratch / ("preflight-" + uuid4().hex),
                                              a.output / ("preflight-" + uuid4().hex), condition), "--preflight"],
                               cwd=ROOT, check=True)
        print("Read-only preflight verified checkpoints, controls and Semantic data. No training performed.")
        return
    if a.output == a.scratch or a.output in a.scratch.parents or a.scratch in a.output.parents:
        raise ValueError("Semantic output and temporary scratch roots must be separate")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(study="encoder_only_semantic", readout="encoder_only_z", data=str(a.data),
                        datasets=a.datasets, conditions=a.conditions, checkpoints=checkpoints,
                        controls={"E0": baseline, "h": retained},
                        paths={k: str(getattr(a, k)) for k in PATH_ARGS if k not in ("output", "scratch")})
        path = a.output / "inputs.json"
        if path.is_file():
            if read(path) != identity:
                raise ValueError("Different inputs or control heads; choose a fresh --output")
        elif any(child.name != ".lock" for child in a.output.iterdir()):
            raise FileExistsError("Unidentified existing output; preserving all artifacts")
        else:
            save(path, identity)
        dispatch(a, gpus, checkpoints, baseline, retained, lock)


if __name__ == "__main__":
    main()
