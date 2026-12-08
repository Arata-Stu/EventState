#!/usr/bin/env python3
"""Matched h/z Semantic heads and same-head history controls for the memory study."""
import argparse
from copy import copy
from dataclasses import dataclass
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

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import sha256_file
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.evaluate_b3_skip_history import validate_skip_scales
from tools import memory_ablation_conditions as conditions
from tools.placement_gpu import idle_placement_gpus
from tools.run_temporal_downstream import idle_gpus
from tools.run_encoder_only_semantic import (
    GROUPS, HASHES, head_recipe, load_control, project_path, read, reference_rows,
    save, support_checked,
)
from tools.temporal_downstream_semantic import build_semantic_job, run_semantic_job, _split

CONDITIONS = conditions.CONDITIONS
DATASETS = conditions.DATASETS
FEATURES = ("h", "z")
PATH_ARGS = ("data", "output", "scratch", "stage1_root", "activity_root",
             "baseline_semantic_config", "m3ed_target_root", "statistics")
STUDY = "memory_ablation_semantic"


def label(condition, feature):
    return conditions.label(condition) + ("・読み出しh（履歴保持）" if feature == "h"
                                         else "・推論はencoderのみ（z）")


@dataclass(frozen=True)
class SemanticContext:
    """Explicit adapter for readout labels and a checked physical placement.

    A different study may reuse extraction, receipts and history scoring without
    mutating this module's condition registry or global functions.
    """
    study: str
    label: object
    history_condition: object = None
    receipt_metadata: object = None


def semantic_context(a):
    return getattr(a, "semantic_context", None) or SemanticContext(STUDY, label)


def readout_label(a, condition, feature):
    return semantic_context(a).label(condition, feature)


def requested_models(a):
    return [(ds, c) for c in a.conditions for ds in a.datasets]


def requested_jobs(a):
    return [(ds, c, f) for ds, c in requested_models(a) for f in FEATURES]


def job_key(dataset, condition, feature):
    return f"{dataset}_{condition}_{feature}"


def checkpoint_path(a, dataset, condition):
    return conditions.stage1_checkpoint(a.stage1_root, dataset, condition, a.steps)


def checked_checkpoints(a):
    """Require the full continuation plan, shared initialization, and audited configs."""
    from event_state.training import load_checkpoint_config_metadata

    plan_path = a.stage1_root / "plan.json"
    plan = read(plan_path)
    if not isinstance(plan, list) or len({row["name"] for row in plan}) != len(plan):
        raise ValueError("Invalid or duplicate Stage 1 memory-study plan")
    jobs = {row["name"]: row for row in plan}
    result, sources = {}, {}
    for ds, condition in requested_models(a):
        key = f"{ds}_{condition}"
        planned = jobs.get(key + "_w1")
        if planned is None:
            raise ValueError(f"Missing Stage 1 planned condition: {key}")
        expected_sha = planned.get("initial_checkpoint_sha256")
        if (not isinstance(expected_sha, str) or len(expected_sha) != 64
                or any(ch not in "0123456789abcdef" for ch in expected_sha)):
            raise ValueError("Stage 1 plan lacks an initial checkpoint digest")
        path = checkpoint_path(a, ds, condition)
        metadata = load_checkpoint_config_metadata(path)
        mask = planned.get("mask_recipe")
        loss = planned.get("loss_recipe")
        if not isinstance(mask, dict) or not isinstance(loss, dict):
            raise ValueError("Stage 1 plan lacks the mask/Cross recipe")
        if loss != conditions.loss_recipe(condition, a.cross_weight, "full"):
            raise ValueError("Stage 1 plan used another Cross-loss recipe")
        conditions.validate_checkpoint(metadata.config, ds, condition, metadata.global_step,
            steps=a.steps, stage="full", cross_weight=a.cross_weight, mask=mask,
            initial_checkpoint_sha256=expected_sha)
        initialization = metadata.config["training"]
        source = project_path(initialization["initialize_from"]).resolve()
        if source not in sources:
            sources[source] = sha256_file(source)
        if sources[source] != expected_sha:
            raise ValueError("Initial Stage 1 checkpoint changed since continuation training")
        result[key] = dict(checkpoint=str(path), backbone_sha256=sha256_file(path),
            seed=0, global_step=metadata.global_step, initialized_from=str(source),
            initial_checkpoint_sha256=expected_sha, mask_recipe=mask, loss_recipe=loss,
            stage1_plan_sha256=sha256_file(plan_path))
    for ds in a.datasets:
        if len({v["initial_checkpoint_sha256"] for k, v in result.items() if k.startswith(ds + "_")}) != 1:
            raise ValueError("All ablation arms of a dataset must share one initial checkpoint")
    return result


def load_baselines(a):
    return {ds: load_control(ds, "E0") for ds in a.datasets}


def m3ed_command(a, checkpoint, cache, output, condition, feature):
    command = [sys.executable, "-u", str(ROOT / "tools/run_common_m3ed_semantic.py"),
        "--checkpoint", str(checkpoint), "--prepared-root", str(a.data / "m3ed_cache/half_dagr"),
        "--target-root", str(a.m3ed_target_root), "--statistics", str(a.statistics),
        "--cache", str(cache), "--output", str(output), "--features", feature,
        "--activity-manifest", str(a.activity_root / "m3ed.json"),
        "--condition-label", readout_label(a, condition, feature)]
    if feature == "z":
        command.append("--encoder-only")
    return command


def data_snapshot(a, dataset):
    """Bind shared prepared metadata and all Semantic targets before any head fits."""
    if dataset == "m3ed":
        split = load_common(dataset)["splits"]
        files = [p for seq in (*split["train"], *split["val"]) for p in (
            a.data / "m3ed_cache/half_dagr" / seq / "metadata.json",
            a.m3ed_target_root / seq / "targets.h5")]
    else:
        from tools.temporal_downstream_semantic import _split, _labels
        config = read(a.baseline_semantic_config)
        root = project_path(config["labels_root"])
        split = _split(ROOT / "tools/manifests/dsec_semantic_split.yaml")
        files = []
        for role, sequences in split.items():
            for seq in sequences:
                directory, _ = _labels(root, role, seq)
                files.extend(sorted(p for p in directory.glob("*.png") if p.stem.isdecimal()))
                files.append(a.data / "DSEC_cache/events/gep_rgb" / seq / "metadata.json")
    files.extend((a.activity_root / f"{dataset}.json", ROOT / "tools/manifests" /
                  ("dsec_semantic_split.yaml" if dataset == "dsec" else "m3ed_semantic_common_v1.yaml"),
                  a.baseline_semantic_config if dataset == "dsec" else a.statistics))
    result = {}
    for path in files:
        stat = path.stat()
        result[str(path)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                 sha256=sha256_file(path))
    return result


def check_snapshot(snapshot):
    """Detect file replacement during the run; reports also verify target/support hashes."""
    for path, expected in snapshot.items():
        stat = Path(path).stat()
        if stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            raise ValueError(f"Semantic inputs changed during the run: {path}")


def estimate_bytes(a, dataset, checkpoint):
    if dataset == "dsec":
        return build_semantic_job(a, checkpoint=checkpoint, name="estimate-" + uuid4().hex,
            label="memory-study cache estimate", feature="h")["cache_bytes"]
    import h5py
    import hdf5plugin  # noqa: F401
    import numpy as np
    split = load_common("m3ed")["splits"]
    count = 0
    for seq in (*split["train"], *split["val"]):
        with h5py.File(a.m3ed_target_root / seq / "targets.h5") as target:
            count += int(np.count_nonzero(target["semantics_frame_valid"][1:]))
    return count * (384 * 22 * 40 * 2 + 4096)


def cache_provenance(a, dataset, feature, checkpoint, cache, config):
    """Prove that the newly fitted h head used this checkpoint's owned feature cache."""
    if project_path(config["feature_cache_dir"]).resolve() != cache.resolve():
        raise ValueError("Head used another feature cache")
    if not (cache / "_SUCCESS").is_file() or cache.is_symlink():
        raise ValueError("Incomplete or unowned Semantic feature cache")
    split = load_common("m3ed")["splits"] if dataset == "m3ed" else _split(
        ROOT / "tools/manifests/dsec_semantic_split.yaml")
    sequences = {role: split[role] for role in (("train", "val") if dataset == "m3ed" else ("train", "val", "test"))}
    names = list(dict.fromkeys(seq for values in sequences.values() for seq in values))
    metadata = {}
    for seq in names:
        path = cache / seq / "metadata.json"
        value = read(path)
        indices = value.get("cached_frame_indices", [])
        if (value.get("checkpoint_sha256") != checkpoint["backbone_sha256"]
                or value.get("features") != [feature] or value.get("state_policy") != "continuous"
                or value.get("encoder_only", False) is not (feature == "z")
                or feature == "z" and value.get("readout") != "encoder_only_z"
                or not indices or len(indices) != len(set(indices))):
            raise ValueError(f"Different Semantic feature identity: {seq}")
        metadata[seq] = sha256_file(path)
    identity = read(cache / "identity.json") if dataset == "m3ed" else None
    if identity is not None and (identity.get("checkpoint_sha256") != checkpoint["backbone_sha256"]
                                or identity.get("features") != [feature]):
        raise ValueError("M3ED feature cache belongs to another checkpoint/readout")
    if identity is not None:
        snapshot = read(a.output / "inputs.json")["data_snapshots"][dataset]
        expected_sources = {seq: [snapshot[str(a.data / "m3ed_cache/half_dagr" / seq / "metadata.json")]["sha256"],
                                 snapshot[str(a.m3ed_target_root / seq / "targets.h5")]["sha256"]]
                            for seq in names}
        if identity.get("sources") != expected_sources:
            raise ValueError("M3ED cache used different source events or Semantic targets")
    return dict(checkpoint_sha256=checkpoint["backbone_sha256"], feature=feature,
        readout="encoder_only_z" if feature == "z" else "continuous_h",
        metadata_sha256=metadata, identity=identity)


def verify_head(a, dataset, condition, feature, checkpoint, attempt, *, cached_provenance=None):
    key = job_key(dataset, condition, feature)
    directory = a.output / key / attempt
    if sha256_file(Path(checkpoint["checkpoint"])) != checkpoint["backbone_sha256"]:
        raise ValueError("Stage 1 checkpoint changed after the Semantic job was planned")
    if Path(attempt).name != attempt or not attempt.startswith("run-") or not (directory / "_SUCCESS").is_file():
        raise ValueError("Incomplete or unsafe Semantic attempt")
    head = directory / ("final/last.pt" if dataset == "dsec" else f"{feature}/best.pt")
    report_path = directory / ("activity_test.json" if dataset == "dsec" else f"{feature}/activity_groups.json")
    report = read(report_path)
    recipe, config = head_recipe(dataset, feature, head)
    activity = report["activity_evaluation"]
    reference = reference_rows()[dataset, "E1"]
    role = "test" if dataset == "dsec" else "validation"
    if (report.get("feature") != feature or report.get("role") != role
            or activity.get("condition_label") != readout_label(a, condition, feature)
            or activity.get("head_sha256") != sha256_file(head)
            or activity.get("state_policy_by_sequence") != reference["state_policy_by_sequence"]):
        raise ValueError("Different Semantic head, readout, or continuous evaluation")
    scores = support_checked(activity, reference)
    if type(report.get("mIoU")) not in (int, float) or not math.isclose(report["mIoU"], scores["all"], abs_tol=1e-12):
        raise ValueError("Overall Semantic score differs from activity support")
    if feature == "z":
        expected = dict(encoder_only=True, readout="encoder_only_z", backbone_sha256=checkpoint["backbone_sha256"])
        if any(report.get(k) != v or config.get(k) != v for k, v in expected.items()):
            raise ValueError("z must bypass the temporal model and prove its checkpoint identity")
    elif config.get("encoder_only", False) or report.get("encoder_only", False):
        raise ValueError("h head cannot use the encoder-only path")
    if dataset == "dsec":
        records = [json.loads(line) for line in (directory / "development/metrics.jsonl").read_text().splitlines()]
        if (not records or any(r.get("epoch") != i or type(r.get("val/mIoU")) not in (int, float)
                              or not math.isfinite(r["val/mIoU"]) or not 0 <= r["val/mIoU"] <= 1
                              for i, r in enumerate(records))
                or config["selected_development_epoch"] != max(records, key=lambda r: r["val/mIoU"])["epoch"]):
            raise ValueError("DSEC refit duration differs from development selection")
    cache = a.scratch / key / attempt
    provenance = cached_provenance
    if provenance is None:
        provenance = cache_provenance(a, dataset, feature, checkpoint, cache, config)
    proof_path = directory / "feature_provenance.json"
    if proof_path.is_file():
        if read(proof_path) != provenance:
            raise ValueError("Saved feature-cache proof differs")
    elif cached_provenance is not None:
        raise ValueError("Missing saved feature-cache proof")
    else:
        save(proof_path, provenance)
    if (provenance.get("checkpoint_sha256") != checkpoint["backbone_sha256"]
            or provenance.get("feature") != feature
            or project_path(config["feature_cache_dir"]).resolve() != cache.resolve()):
        raise ValueError("Saved feature provenance differs from the requested head")
    result = dict(dataset=dataset, condition=condition, label=readout_label(a, condition, feature), feature=feature,
        encoder_only=feature == "z", readout="encoder_only_z" if feature == "z" else "continuous_h",
        role=role, seed=0, global_step=a.steps, backbone=checkpoint["checkpoint"],
        checkpoint=checkpoint["checkpoint"], backbone_sha256=checkpoint["backbone_sha256"],
        initialized_from=checkpoint["initialized_from"], initial_checkpoint_sha256=checkpoint["initial_checkpoint_sha256"],
        mask_recipe=checkpoint["mask_recipe"], loss_recipe=checkpoint["loss_recipe"], attempt=attempt,
        head=str(head), head_sha256=sha256_file(head), report=str(report_path), report_sha256=sha256_file(report_path),
        head_config_sha256=sha256_file(head.parent / "config.json"), head_recipe=recipe, mIoU=scores,
        comparison_hashes={k: activity[k] for k in HASHES}, feature_provenance=provenance,
        feature_provenance_path=str(proof_path), feature_provenance_sha256=sha256_file(proof_path))
    placement = semantic_context(a).history_condition
    if placement is not None:
        result["history_condition"] = placement(condition)
    enrich = semantic_context(a).receipt_metadata
    if enrich is not None:
        extra = enrich(condition, checkpoint)
        if set(extra).intersection(result):
            raise ValueError("Study metadata cannot override a verified Semantic identity")
        result.update(extra)
    return result


def validate_history(receipt, value, reference):
    validate_skip_scales(value, receipt.get("history_condition", receipt["condition"]))
    expected = dict(state_policy="reset_each_window", head_sha256=receipt["head_sha256"],
        backbone_sha256=receipt["backbone_sha256"], activity_manifest_sha256=reference["manifest_sha256"],
        comparison_hashes={k: reference[k] for k in HASHES}, continuous_report=receipt["report"],
        continuous_mIoU=receipt["mIoU"])
    reset = value.get("reset_each_window_mIoU", {})
    gains = value.get("continuous_minus_reset_pp", {})
    if (any(value.get(k) != v for k, v in expected.items())
            or set(reset) != set(GROUPS) or set(gains) != set(GROUPS)
            or any(type(reset[g]) not in (int, float) or not math.isfinite(reset[g]) or not 0 <= reset[g] <= 1
                   or type(gains[g]) not in (int, float) or not math.isfinite(gains[g])
                   or not math.isclose(gains[g], 100 * (receipt["mIoU"][g] - reset[g]), abs_tol=1e-8)
                   for g in GROUPS)):
        raise ValueError("History scores do not match this head, checkpoint, or activity support")


def verify_saved(a, dataset, condition, feature, checkpoint):
    key = job_key(dataset, condition, feature)
    saved = read(a.output / key / "verified.json")
    proof_path = a.output / key / saved["attempt"] / "feature_provenance.json"
    if (saved.get("feature_provenance_path") != str(proof_path)
            or sha256_file(proof_path) != saved.get("feature_provenance_sha256")
            or read(proof_path) != saved.get("feature_provenance")):
        raise ValueError("Saved feature-cache proof changed")
    actual = verify_head(a, dataset, condition, feature, checkpoint, saved["attempt"],
                         cached_provenance=read(proof_path))
    if any(saved.get(k) != v for k, v in actual.items()):
        raise ValueError("Saved Semantic receipt no longer matches its head/report/config")
    if feature == "h":
        path = Path(saved["history_path"])
        history = read(path)
        if (history.get("identity") != dict(head_sha256=saved["head_sha256"],
                backbone_sha256=saved["backbone_sha256"], continuous_report_sha256=saved["report_sha256"])
                or sha256_file(path) != saved.get("history_sha256")
                or history.get("evaluation") != saved.get("history")):
            raise ValueError("Saved history evaluation changed")
        validate_history(saved, history["evaluation"], reference_rows()[dataset, "E1"])
    return saved


def verify_worker_inputs(a, dataset, condition, checkpoint):
    saved = read(a.output / "inputs.json")
    paths = {k: str(getattr(a, k)) for k in PATH_ARGS if k not in ("output", "scratch")}
    if (saved.get("study") != semantic_context(a).study or saved.get("steps") != a.steps
            or saved.get("cross_weight") != a.cross_weight or saved.get("scratch") != str(a.scratch)
            or saved.get("paths") != paths
            or saved.get("checkpoints", {}).get(f"{dataset}_{condition}") != checkpoint
            or saved.get("baseline", {}).get(dataset) != load_control(dataset, "E0")):
        raise ValueError("Worker inputs or E0 head changed since parent validation")
    check_snapshot(saved["data_snapshots"][dataset])


def run_probe(a, dataset, condition, feature, checkpoint, lock_fd):
    started = time.time()
    base = dict(started_at=started, pid=os.getpid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    def status(value):
        if a.worker_status:
            save(a.worker_status, dict(base, **value))
    key = job_key(dataset, condition, feature)
    directory = a.output / key
    attempt = "run-" + uuid4().hex[:12]
    output, cache = directory / attempt, a.scratch / key / attempt
    if cache.exists() or output.exists():
        raise FileExistsError("Preserving an existing Semantic attempt")
    status(dict(phase="validating matched Semantic readout", remaining_cache_bytes=a.worker_cache_bytes))
    cache.parent.mkdir(parents=True, exist_ok=True)
    owner_path = cache.parent / (attempt + ".owner.json")
    if owner_path.exists():
        raise FileExistsError("Preserving an existing feature-cache owner")
    owner = dict(cache=str(cache), output=str(output), backbone_sha256=checkpoint["backbone_sha256"],
                 feature=feature, study=semantic_context(a).study)
    save(owner_path, owner)
    if dataset == "dsec":
        settings = copy(a)
        settings.output, settings.scratch, settings.parent_lock_fd = directory, cache.parent, lock_fd
        job = build_semantic_job(settings, checkpoint=Path(checkpoint["checkpoint"]), name=attempt,
                                  label=readout_label(a, condition, feature), feature=feature, encoder_only=feature == "z")
        job["name"] = key
        run_semantic_job(settings, job, status_callback=status)
    else:
        command = m3ed_command(a, checkpoint["checkpoint"], cache, output, condition, feature)
        command += ["--parent-lock-fd", str(lock_fd)]
        if a.worker_status:
            command += ["--worker-status", str(a.worker_status)]
        subprocess.run(command, cwd=ROOT, check=True, pass_fds=(lock_fd,))
    result = verify_head(a, dataset, condition, feature, checkpoint, attempt)
    if feature == "h":
        status(dict(phase="scoring same-head history reset", remaining_cache_bytes=0))
        from tools.evaluate_b3_skip_history import evaluate_history
        history_receipt = dict(result, condition=result.get("history_condition", condition))
        evaluation = evaluate_history(dataset, history_receipt, a.activity_root / f"{dataset}.json", data_root=a.data)
        validate_history(result, evaluation, reference_rows()[dataset, "E1"])
        history_path = output / "history.json"
        save(history_path, dict(identity=dict(head_sha256=result["head_sha256"],
            backbone_sha256=result["backbone_sha256"], continuous_report_sha256=result["report_sha256"]),
            evaluation=evaluation))
        result.update(history=evaluation, history_path=str(history_path), history_sha256=sha256_file(history_path))
    result.update(cache=str(cache), started_at=started, finished_at=time.time())
    result["wall_seconds"] = result["finished_at"] - started
    # Verify ownership before declaring success, then delete only this successful attempt's cache.
    if cache.exists():
        if cache.is_symlink() or not cache.resolve().is_relative_to(a.scratch.resolve()) or read(owner_path) != owner:
            raise ValueError(f"Cache ownership differs; preserving cache: {cache}")
    save(directory / "verified.json", result)
    if cache.exists():
        shutil.rmtree(cache)
    owner_path.unlink(missing_ok=True)
    status(dict(phase="completed", remaining_cache_bytes=0))
    print(f"[{key}] {readout_label(a, condition, feature)} | mIoU={100 * result['mIoU']['all']:.3f}%", flush=True)
    return result


def write_summary(a, baseline, fitted, *, workers_finished=False):
    comparisons = {}
    for ds, condition in requested_models(a):
        h = fitted.get(job_key(ds, condition, "h"))
        z = fitted.get(job_key(ds, condition, "z"))
        if h is None or z is None:
            continue
        if (h["backbone_sha256"] != z["backbone_sha256"] or h["head_recipe"] != z["head_recipe"]
                or h["head_recipe"] != baseline[ds]["head_recipe"]
                or h["comparison_hashes"] != z["comparison_hashes"]):
            raise ValueError("h/z heads differ in checkpoint, recipe, or comparison support")
        comparisons[f"{ds}_{condition}"] = dict(
            z_minus_E0_pp={g: 100 * (z["mIoU"][g] - baseline[ds]["mIoU"][g]) for g in GROUPS},
            h_minus_z_pp={g: 100 * (h["mIoU"][g] - z["mIoU"][g]) for g in GROUPS},
            history_gain_pp=h["history"]["continuous_minus_reset_pp"])
    save(a.output / "summary.json", dict(study=semantic_context(a).study, mIoU_unit="fraction", effect_unit="percentage points",
        baseline=baseline, semantic=fitted, comparisons=comparisons,
        requested_jobs=[job_key(*job) for job in requested_jobs(a)]))
    marker = a.output / "_SUCCESS"
    if workers_finished and len(fitted) == len(requested_jobs(a)) and len(comparisons) == len(requested_models(a)):
        marker.write_text("All h/z Semantic workers, same-head resets, and comparisons verified.\n")
    else:
        marker.unlink(missing_ok=True)


def worker_command(a, job, status, result, lock_fd):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute", "--worker", job["dataset"],
        job["condition"], job["feature"], "--steps", str(a.steps), "--cross-weight", str(a.cross_weight),
        "--worker-status", str(status),
        "--worker-result", str(result), "--parent-lock-fd", str(lock_fd),
        "--worker-cache-bytes", str(job["remaining_cache_bytes"])]
    for name in PATH_ARGS:
        command += ["--" + name.replace("_", "-"), str(getattr(a, name))]
    return command


def dispatch(a, gpus, checkpoints, baseline, snapshots, lock):
    (a.output / "_SUCCESS").unlink(missing_ok=True)
    fitted, pending, sizes = {}, [], {}
    for ds, condition, feature in requested_jobs(a):
        key = job_key(ds, condition, feature)
        checkpoint = checkpoints[f"{ds}_{condition}"]
        if (a.output / key / "verified.json").is_file():
            fitted[key] = verify_saved(a, ds, condition, feature, checkpoint)
        else:
            if ds not in sizes:
                sizes[ds] = estimate_bytes(a, ds, Path(checkpoint["checkpoint"]))
            pending.append(dict(name=key, dataset=ds, condition=condition, feature=feature,
                label=label(condition, feature), kind="semantic", remaining_cache_bytes=sizes[ds]))
    save(a.output / "plan.json", dict(study=STUDY, steps=a.steps, jobs=[dict(name=job_key(ds,c,f),
        dataset=ds, condition=c, feature=f, label=label(c,f), checkpoint=checkpoints[f"{ds}_{c}"]["checkpoint"])
        for ds,c,f in requested_jobs(a)], gpus=list(gpus)))
    write_summary(a, baseline, fitted)
    def controls_unchanged():
        if load_baselines(a) != baseline:
            raise ValueError("E0 controls changed during the memory Semantic study")
        for value in snapshots.values():
            check_snapshot(value)
    def completed(key, worker_result):
        ds, condition, feature = (worker_result[k] for k in ("dataset", "condition", "feature"))
        if key != job_key(ds, condition, feature) or (ds, condition, feature) not in requested_jobs(a):
            raise ValueError("Worker returned another Semantic condition")
        fitted[key] = verify_saved(a, ds, condition, feature, checkpoints[f"{ds}_{condition}"])
        controls_unchanged()
        write_summary(a, baseline, fitted)
    if pending:
        a.scratch.mkdir(parents=True, exist_ok=True)
        print(f"GPU pool {','.join(gpus)} | {len(pending)} pending h/z jobs; h jobs include same-head reset evaluation | "
              f"scratch free {shutil.disk_usage(a.scratch).free / 2**30:.1f} GiB", flush=True)
        run_parallel(pending, gpus, scratch=a.scratch, state_dir=a.output / "logs" / ("dispatch-" + uuid4().hex),
            lock_fd=lock.fileno(), idle_devices=idle_placement_gpus,
            worker_command=lambda job,sp,rp: worker_command(a,job,sp,rp,lock.fileno()), on_complete=completed)
    controls_unchanged()
    # Reverify all artifacts at the final boundary, including any heads completed early.
    for ds, condition, feature in requested_jobs(a):
        key = job_key(ds, condition, feature)
        fitted[key] = verify_saved(a, ds, condition, feature, checkpoints[f"{ds}_{condition}"])
    write_summary(a, baseline, fitted, workers_finished=True)
    print(f"Completed {len(fitted)} memory-study Semantic jobs: {a.output / 'summary.json'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(conditions.DEFAULT_DATASETS))
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--steps", type=int, default=conditions.DEFAULT_STEPS)
    p.add_argument("--cross-weight", type=float, default=4.0)
    p.add_argument("--data", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--stage1-root", type=Path, default=ROOT / conditions.DEFAULT_STAGE1_ROOT)
    p.add_argument("--output", type=Path, default=ROOT / conditions.DEFAULT_SEMANTIC_ROOT)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--activity-root", type=Path, default=ROOT / "outputs/semantic_depth_activity_20261110/manifests")
    p.add_argument("--baseline-semantic-config", type=Path, default=ROOT / "outputs/stage2_dsec_semantic_linear_20261109/E1/final/config.json")
    p.add_argument("--m3ed-target-root", type=Path, default=ROOT / "outputs/stage2_m3ed_semantic_linear_20261109/E1/targets")
    p.add_argument("--statistics", type=Path, default=ROOT / "outputs/stage1_joined_baseline_full_20261107/m3ed_common.json")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--status", action="store_true")
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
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
    if (a.steps <= 0 or not math.isfinite(a.cross_weight) or a.cross_weight <= 0
            or len(set(a.datasets)) != len(a.datasets) or len(set(a.conditions)) != len(a.conditions)):
        p.error("Datasets/conditions must be unique and --steps positive")
    a.scratch = a.scratch or a.data / "downstream_scratch" / a.output.name
    for name in PATH_ARGS:
        setattr(a, name, getattr(a, name).expanduser().resolve())
    a.project_root = ROOT
    if a.status:
        path = a.output / "summary.json"
        fitted = read(path).get("semantic", {}) if path.is_file() else {}
        for ds,c,f in requested_jobs(a):
            key=job_key(ds,c,f)
            print(f"[{key}] {label(c,f)} | " + ("verified head" if key in fitted else "pending / no verified receipt"))
        print(f"{len(fitted)}/{len(requested_jobs(a))} | 完了印={(a.output / '_SUCCESS').is_file()}")
        return
    if a.worker:
        ds,c,f=a.worker
        if (ds not in DATASETS or c not in CONDITIONS or f not in FEATURES or not a.execute
                or a.parent_lock_fd is None or a.worker_status is None or a.worker_result is None
                or type(a.worker_cache_bytes) is not int or a.worker_cache_bytes < 0):
            p.error("Expected a worker assigned by this launcher")
        if not os.path.samestat(os.fstat(a.parent_lock_fd), (a.output / ".lock").stat()):
            raise ValueError("Worker received another output's lock")
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
            raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
        a.datasets,a.conditions=[ds],[c]
        checkpoint=checked_checkpoints(a)[f"{ds}_{c}"]
        verify_worker_inputs(a,ds,c,checkpoint)
        result=run_probe(a,ds,c,f,checkpoint,a.parent_lock_fd)
        save(a.worker_result,result)
        return
    for ds,c,f in requested_jobs(a):
        print(f"[{job_key(ds,c,f)}] {label(c,f)} | checkpoint: {checkpoint_path(a,ds,c)}")
    if not (a.preflight or a.execute):
        print(f"{len(requested_jobs(a))} Semantic h/z jobs; every h head includes same-head history reset. "
              f"Stage 1 additional updates={a.steps}, GPU pool {','.join(gpus)}.")
        return
    os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ.get("PATH", "")
    os.environ["PYTHONPATH"]=os.pathsep.join(filter(None,(str(ROOT),os.environ.get("PYTHONPATH"))))
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    checkpoints=checked_checkpoints(a)
    baseline=load_baselines(a)
    if a.preflight:
        for ds,c,f in requested_jobs(a):
            checkpoint=Path(checkpoints[f"{ds}_{c}"]["checkpoint"])
            if ds=="dsec":
                build_semantic_job(a,checkpoint=checkpoint,name="preflight-"+uuid4().hex,
                                   label=label(c,f),feature=f,encoder_only=f=="z")
            else:
                subprocess.run([*m3ed_command(a,checkpoint,a.scratch/("preflight-"+uuid4().hex),
                    a.output/("preflight-"+uuid4().hex),c,f),"--preflight"],cwd=ROOT,check=True)
        print("Read-only preflight verified Stage 1 continuation, E0 controls and h/z Semantic data.")
        return
    if a.output==a.scratch or a.output in a.scratch.parents or a.scratch in a.output.parents:
        raise ValueError("Semantic output and temporary scratch roots must be separate")
    snapshots={ds:data_snapshot(a,ds) for ds in a.datasets}
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=dict(study=STUDY,steps=a.steps,cross_weight=a.cross_weight,scratch=str(a.scratch),
            datasets=a.datasets,conditions=a.conditions,
            checkpoints=checkpoints,baseline=baseline,data_snapshots=snapshots,
            paths={k:str(getattr(a,k)) for k in PATH_ARGS if k not in ("output","scratch")})
        path=a.output/"inputs.json"
        if path.is_file():
            if read(path)!=identity:
                raise ValueError("Different inputs, checkpoints or E0 controls; choose a fresh --output")
        elif any(child.name!=".lock" for child in a.output.iterdir()):
            raise FileExistsError("Unidentified existing output; preserving all artifacts")
        else:
            save(path,identity)
        dispatch(a,gpus,checkpoints,baseline,snapshots,lock)


if __name__=="__main__":
    main()
