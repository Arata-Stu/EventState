#!/usr/bin/env python3
"""M3ED sequence-length z/h probes, with verified read-only T16 reuse.

Natural low-activity onset resets and object tracking are outside this runner.
Every newly fitted h head receives the existing same-head per-window reset.
"""
import argparse
from copy import copy, deepcopy
import fcntl
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import run_memory_ablation_semantic as backend
from tools import sequence_length_conditions as conditions
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.run_temporal_downstream import idle_gpus

read, save, sha256_file = backend.read, backend.save, backend.sha256_file
GROUPS, FEATURES = backend.GROUPS, backend.FEATURES
CONDITIONS, DATASETS = conditions.CONDITIONS, conditions.DATASETS
STUDY = "sequence_length_semantic"
SOURCE_CONDITION = backend.CONDITIONS[0]
PATH_ARGS = (*backend.PATH_ARGS, "baseline_semantic_root")


def label(condition, feature):
    return conditions.label(condition, feature)


def physical_history_condition(condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown sequence-length condition")
    return "E1_b12_skip"


def receipt_metadata(condition, checkpoint):
    meta = checkpoint["training_metadata"]
    return dict(training_metadata=meta, **{k: meta[k] for k in (
        "sequence_length", "detach_state_every", "frames_per_update", "planned_frames")})


CONTEXT = backend.SemanticContext(STUDY, label, physical_history_condition, receipt_metadata)
job_key = backend.job_key
requested_models, requested_jobs = backend.requested_models, backend.requested_jobs


def configure(a):
    a.semantic_context = CONTEXT
    a.project_root = ROOT
    a.cross_weight = 4.0  # All three arms use the common 0-Cross recipe.
    a.scratch = a.scratch or a.data / "downstream_scratch" / a.output.name
    for name in PATH_ARGS:
        setattr(a, name, getattr(a, name).expanduser().resolve())
    return a


def checkpoint_path(a, dataset, condition):
    return conditions.stage1_checkpoint(a.stage1_root, dataset, condition, a.steps)


def checked_checkpoints(a):
    from tools.run_sequence_length_stage1 import reuse_completed
    plan_path = a.stage1_root / "plan.json"
    plan = read(plan_path)
    expected = {f"m3ed_{c}_w1" for c in CONDITIONS}
    if (not isinstance(plan, list) or len(plan) != len(expected)
            or {j.get("name") for j in plan} != expected
            or not (a.stage1_root / "_SUCCESS").is_file()):
        raise ValueError("Expected the complete, verified three-arm M3ED Stage 1 plan")
    by_name = {j["name"]: j for j in plan}
    initial_shas = {j.get("initial_checkpoint_sha256") for j in plan}
    if (len(initial_shas) != 1 or any(not isinstance(v, str) or len(v) != 64
            or any(c not in "0123456789abcdef" for c in v) for v in initial_shas)):
        raise ValueError("Sequence-length arms must share the same initial checkpoint digest")
    result = {}
    source_hashes = {}
    for dataset, condition in requested_models(a):
        planned = by_name[f"{dataset}_{condition}_w1"]
        path = checkpoint_path(a, dataset, condition).resolve(strict=True)
        if str(path) != str(Path(planned["checkpoint"]).resolve(strict=True)):
            raise ValueError("Checkpoint differs from the Stage 1 plan")
        mask, loss = planned.get("mask_recipe"), planned.get("loss_recipe")
        if (mask != conditions.mask_recipe(condition)
                or loss != conditions.loss_recipe(condition, stage="full")):
            raise ValueError("Sequence-length comparison requires unmasked basic h distillation")
        receipt_path = a.stage1_root / planned["name"] / "verified.json"
        if (not receipt_path.is_file()
                or Path(planned["output_directory"]).resolve() != receipt_path.parent.resolve()
                or planned.get("stage") != "full" or planned.get("steps") != a.steps):
            raise ValueError("Missing or differently owned final Stage 1 receipt")
        verified = reuse_completed(planned)
        if (verified is None or verified.get("condition") != condition or verified.get("dataset") != dataset
                or verified.get("global_step") != a.steps
                or verified.get("checkpoint_sha256") != sha256_file(path)):
            raise ValueError("Stage 1 receipt does not confirm this completed sequence-length model")
        source = backend.project_path(verified["initial_checkpoint"]).resolve(strict=True)
        if source not in source_hashes:
            source_hashes[source] = sha256_file(source)
        if source_hashes[source] != planned["initial_checkpoint_sha256"]:
            raise ValueError("Initial model-only checkpoint changed since Stage 1")
        training = dict(conditions.sequence_recipe(condition), steps=a.steps,
            planned_frames=planned["planned_frames"], seed=0, source_global_step=99999,
            stage1_plan_sha256=sha256_file(plan_path),
            stage1_receipt=str(receipt_path), stage1_receipt_sha256=sha256_file(receipt_path),
            training_summary=verified["training_summary"],
            common_train=backend.load_common(dataset)["splits"]["train"],
            semantic_validation=backend.load_common(dataset)["splits"]["val"],
            semantic_split="m3ed_semantic_common_v1")
        result[f"{dataset}_{condition}"] = dict(checkpoint=str(path), backbone_sha256=sha256_file(path),
            initialized_from=str(source), initial_checkpoint_sha256=planned["initial_checkpoint_sha256"],
            mask_recipe=mask, loss_recipe=loss, seed=0, global_step=verified["global_step"],
            stage1_plan_sha256=training["stage1_plan_sha256"], training_metadata=training)
    return result


def _source_arguments(a, identity):
    if identity.get("study") != backend.STUDY or identity.get("steps") != a.steps:
        raise ValueError("The reusable Semantic study has a different protocol or update budget")
    source = backend.parser().parse_args([])
    for name in backend.PATH_ARGS:
        if name == "output":
            value = a.baseline_semantic_root
        elif name == "scratch":
            value = identity["scratch"]
        else:
            value = identity["paths"][name]
        setattr(source, name, Path(value))
    source.steps, source.cross_weight = identity["steps"], identity["cross_weight"]
    source.datasets, source.conditions = ["m3ed"], [SOURCE_CONDITION]
    source.project_root = ROOT
    return source


def input_content_identity(a, snapshot):
    """Compare logical input bytes, allowing the copied statistics file to move.

    Both source and current runs separately check their file timestamps. mtime
    and absolute copy locations are not evidence of different training inputs.
    """
    roots = sorted(((a.data, "data"), (a.m3ed_target_root, "targets"),
                    (a.activity_root, "activity")), key=lambda v: len(str(v[0])), reverse=True)
    result = {}
    for filename, value in snapshot.items():
        path = Path(filename)
        key = str(path)
        if path == a.statistics:
            key = "statistics"
        else:
            for root, role in roots:
                if path.is_relative_to(root):
                    key = role + ":" + str(path.relative_to(root))
                    break
        if key in result:
            raise ValueError("Ambiguous logical Semantic input identity")
        result[key] = dict(size=value["size"], sha256=value["sha256"])
    return result


def baseline_alias(a, dataset, condition, feature, checkpoint, baseline, snapshots):
    """Missing receipts fall back; existing incompatible artifacts fail closed."""
    if condition != CONDITIONS[0]:
        return None
    root = a.baseline_semantic_root
    receipt_path = root / job_key(dataset, SOURCE_CONDITION, feature) / "verified.json"
    if not receipt_path.parent.exists():
        return None
    if not receipt_path.is_file():
        raise ValueError(f"Partial reusable Semantic output has no verified receipt: {receipt_path.parent}")
    # Original writers use an exclusive output lock. This read-only shared lock
    # prevents a cooperating restart from replacing inputs while we alias them.
    with (root / ".lock").open("rb") as source_lock:
        fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return _baseline_alias_locked(a, dataset, condition, feature, checkpoint, baseline, snapshots, receipt_path)


def _baseline_alias_locked(a, dataset, condition, feature, checkpoint, baseline, snapshots, receipt_path):
    root = a.baseline_semantic_root
    marker = root / "_SUCCESS"
    if not marker.is_file():
        raise ValueError("Reusable Semantic receipt exists, but its source study is not complete")
    identity_path = root / "inputs.json"
    identity = read(identity_path)
    source = _source_arguments(a, identity)
    original = backend.checked_checkpoints(source)[f"{dataset}_{SOURCE_CONDITION}"]
    for field in ("backbone_sha256", "initial_checkpoint_sha256", "mask_recipe", "loss_recipe"):
        if original.get(field) != checkpoint.get(field):
            raise ValueError(f"T16 reusable Semantic checkpoint differs in {field}")
    if (identity.get("baseline", {}).get(dataset) != baseline[dataset]
            or input_content_identity(source, identity.get("data_snapshots", {}).get(dataset, {}))
            != input_content_identity(a, snapshots[dataset])):
        raise ValueError("Reusable Semantic head used different E0 controls or input hashes")
    backend.verify_worker_inputs(source, dataset, SOURCE_CONDITION, original)
    artifact = backend.verify_saved(source, dataset, SOURCE_CONDITION, feature, original)
    if (artifact["head_recipe"] != baseline[dataset]["head_recipe"]
            or artifact["initial_checkpoint_sha256"] != checkpoint["initial_checkpoint_sha256"]
            or artifact["backbone_sha256"] != checkpoint["backbone_sha256"]):
        raise ValueError("Reusable Semantic head has another recipe or initialization")
    result = deepcopy(artifact)
    result.update(condition=condition, label=label(condition, feature),
                  history_condition=physical_history_condition(condition), artifact_condition=SOURCE_CONDITION,
                  reused_from=dict(study=backend.STUDY, condition=SOURCE_CONDITION, semantic_root=str(root),
                    receipt=str(receipt_path), receipt_sha256=sha256_file(receipt_path),
                    inputs=str(identity_path), inputs_sha256=sha256_file(identity_path),
                    success_marker=str(marker), success_marker_sha256=sha256_file(marker)))
    result.update(receipt_metadata(condition, checkpoint))
    return result


def verify_saved(a, dataset, condition, feature, checkpoint, baseline, snapshots):
    path = a.output / job_key(dataset, condition, feature) / "verified.json"
    saved = read(path)
    if "reused_from" in saved:
        actual = baseline_alias(a, dataset, condition, feature, checkpoint, baseline, snapshots)
        if actual is None or actual != saved:
            raise ValueError("Reused Semantic alias changed or lost its original proof")
        return saved
    result = backend.verify_saved(a, dataset, condition, feature, checkpoint)
    if result.get("training_metadata") != checkpoint["training_metadata"]:
        raise ValueError("Saved Semantic head lost its sequence-length metadata")
    return result


def write_summary(a, baseline, fitted, checkpoints, *, workers_finished=False):
    # Keep the shared pair/support checks; only this function may finish this study.
    backend.write_summary(a, baseline, fitted, workers_finished=False)
    summary = read(a.output / "summary.json")
    summary.update(training={key: value["training_metadata"] for key, value in checkpoints.items()},
        reused_jobs=[key for key, value in fitted.items() if "reused_from" in value],
        natural_low_activity_onset_evaluated=False, object_tracking_evaluated=False)
    for dataset, condition in requested_models(a):
        key = f"{dataset}_{condition}"
        h, z = (fitted.get(job_key(dataset, condition, f)) for f in ("h", "z"))
        if h is not None and z is not None:
            summary["comparisons"][key].update(z_mIoU=z["mIoU"], continuous_h_mIoU=h["mIoU"],
                reset_h_mIoU=h["history"]["reset_each_window_mIoU"])
    save(a.output / "summary.json", summary)
    if (workers_finished and set(fitted) == {job_key(*j) for j in requested_jobs(a)}
            and len(summary["comparisons"]) == len(requested_models(a))):
        (a.output / "_SUCCESS").write_text("All sequence-length z/h heads, aliases and same-head resets verified.\n")


def verify_worker_inputs(a, dataset, condition, checkpoint):
    saved = read(a.output / "inputs.json")
    paths = {k: str(getattr(a, k)) for k in PATH_ARGS if k not in ("output", "scratch")}
    if (saved.get("study") != STUDY or saved.get("steps") != a.steps
            or saved.get("scratch") != str(a.scratch) or saved.get("paths") != paths
            or saved.get("checkpoints", {}).get(f"{dataset}_{condition}") != checkpoint
            or saved.get("baseline", {}).get(dataset) != backend.load_control(dataset, "E0")):
        raise ValueError("Sequence-length worker inputs changed after parent validation")
    backend.check_snapshot(saved["data_snapshots"][dataset])


def worker_command(a, job, status, result, lock_fd):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute", "--worker", job["dataset"],
        job["condition"], job["feature"], "--steps", str(a.steps), "--worker-status", str(status),
        "--worker-result", str(result), "--worker-cache-bytes", str(job["remaining_cache_bytes"]),
        "--parent-lock-fd", str(lock_fd)]
    for name in PATH_ARGS:
        command += ["--" + name.replace("_", "-"), str(getattr(a, name))]
    return command


def dispatch(a, gpus, checkpoints, baseline, snapshots, lock):
    (a.output / "_SUCCESS").unlink(missing_ok=True)
    fitted, pending, sizes = {}, [], {}
    for dataset, condition, feature in requested_jobs(a):
        key = job_key(dataset, condition, feature)
        checkpoint = checkpoints[f"{dataset}_{condition}"]
        if (a.output / key / "verified.json").is_file():
            fitted[key] = verify_saved(a, dataset, condition, feature, checkpoint, baseline, snapshots)
            continue
        alias = baseline_alias(a, dataset, condition, feature, checkpoint, baseline, snapshots)
        if alias is not None:
            save(a.output / key / "verified.json", alias)
            fitted[key] = alias
            print(f"[{key}] {label(condition, feature)} | verified alias of {SOURCE_CONDITION}", flush=True)
            continue
        if dataset not in sizes:
            sizes[dataset] = backend.estimate_bytes(a, dataset, Path(checkpoint["checkpoint"]))
        pending.append(dict(name=key, dataset=dataset, condition=condition, feature=feature,
            label=label(condition, feature), kind="semantic", remaining_cache_bytes=sizes[dataset]))
    save(a.output / "plan.json", dict(study=STUDY, steps=a.steps, jobs=[dict(name=job_key(ds,c,f),
        dataset=ds, condition=c, feature=f, label=label(c,f), checkpoint=checkpoints[f"{ds}_{c}"]["checkpoint"],
        training_metadata=checkpoints[f"{ds}_{c}"]["training_metadata"],
        reused_from=fitted.get(job_key(ds,c,f), {}).get("reused_from"))
        for ds,c,f in requested_jobs(a)], gpus=list(gpus)))
    write_summary(a, baseline, fitted, checkpoints)
    def unchanged():
        if backend.load_baselines(a) != baseline:
            raise ValueError("E0 controls changed during the sequence-length study")
        for snapshot in snapshots.values():
            backend.check_snapshot(snapshot)
    def completed(key, worker_result):
        dataset, condition, feature = (worker_result[k] for k in ("dataset", "condition", "feature"))
        if key != job_key(dataset, condition, feature) or (dataset, condition, feature) not in requested_jobs(a):
            raise ValueError("Worker returned an unrequested sequence-length head")
        fitted[key] = verify_saved(a, dataset, condition, feature, checkpoints[f"{dataset}_{condition}"], baseline, snapshots)
        unchanged()
        write_summary(a, baseline, fitted, checkpoints)
    if pending:
        a.scratch.mkdir(parents=True, exist_ok=True)
        run_parallel(pending, gpus, scratch=a.scratch, state_dir=a.output / "logs" / ("dispatch-" + uuid4().hex),
            lock_fd=lock.fileno(), idle_devices=idle_placement_gpus,
            worker_command=lambda job,sp,rp: worker_command(a,job,sp,rp,lock.fileno()), on_complete=completed)
    unchanged()
    if checked_checkpoints(a) != checkpoints:
        raise ValueError("Stage 1 checkpoints or sequence-length plan changed during head fitting")
    for dataset, condition, feature in requested_jobs(a):
        key = job_key(dataset, condition, feature)
        fitted[key] = verify_saved(a, dataset, condition, feature, checkpoints[f"{dataset}_{condition}"], baseline, snapshots)
    write_summary(a, baseline, fitted, checkpoints, workers_finished=True)
    print(f"Completed {len(fitted)} sequence-length Semantic heads ({sum('reused_from' in v for v in fitted.values())} reused): "
          f"{a.output / 'summary.json'}", flush=True)


def parser():
    p = backend.parser()
    p.description = __doc__
    # Keep the existing data/head CLI; this study is explicitly M3ED-only.
    for action in p._actions:
        if action.dest == "datasets":
            action.choices, action.default = DATASETS, list(DATASETS)
        elif action.dest == "conditions":
            action.choices, action.default = CONDITIONS, list(CONDITIONS)
        elif action.dest == "stage1_root":
            action.default = ROOT / conditions.DEFAULT_STAGE1_ROOT
        elif action.dest == "output":
            action.default = ROOT / conditions.DEFAULT_SEMANTIC_ROOT
    p.add_argument("--baseline-semantic-root", type=Path, default=ROOT / conditions.DEFAULT_BASELINE_SEMANTIC_ROOT)
    return p


def main(argv=None):
    p = parser()
    parsed = p.parse_args(argv)
    if parsed.cross_weight != 4.0:
        p.error("This study fixes Cross to zero in every arm; --cross-weight is not configurable")
    a = configure(parsed)
    try:
        gpus = parse_gpus(a.gpus)
    except ValueError as error:
        p.error(str(error))
    if (a.steps <= 0 or len(set(a.datasets)) != len(a.datasets)
            or len(set(a.conditions)) != len(a.conditions)):
        p.error("Use distinct supported models and a positive update count")
    if a.status:
        saved = read(a.output / "summary.json").get("semantic", {}) if (a.output / "summary.json").is_file() else {}
        for ds,c,f in requested_jobs(a):
            row = saved.get(job_key(ds,c,f), {})
            state = "reused head" if row.get("reused_from") else "verified head" if row else "pending"
            print(f"[{job_key(ds,c,f)}] {label(c,f)} | {state}")
        print(f"{len(saved)}/{len(requested_jobs(a))} | 完了印={(a.output / '_SUCCESS').is_file()}")
        return
    if a.worker:
        dataset, condition, feature = a.worker
        if (dataset not in DATASETS or condition not in CONDITIONS or feature not in FEATURES or not a.execute
                or a.parent_lock_fd is None or a.worker_status is None or a.worker_result is None
                or type(a.worker_cache_bytes) is not int or a.worker_cache_bytes < 0):
            p.error("Expected an assigned sequence-length Semantic worker")
        if not os.path.samestat(os.fstat(a.parent_lock_fd), (a.output / ".lock").stat()):
            raise ValueError("Worker received another output root's lock")
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
            raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
        a.datasets, a.conditions = [dataset], [condition]
        checkpoint = checked_checkpoints(a)[f"{dataset}_{condition}"]
        verify_worker_inputs(a, dataset, condition, checkpoint)
        result = backend.run_probe(a, dataset, condition, feature, checkpoint, a.parent_lock_fd)
        save(a.worker_result, result)
        return
    for ds,c,f in requested_jobs(a):
        print(f"[{job_key(ds,c,f)}] {label(c,f)} | checkpoint: {checkpoint_path(a,ds,c)}")
    if not (a.execute or a.preflight):
        print("Read-only plan: 3 M3ED conditions x z/h; eligible T16 heads are verified before reuse. "
              "No natural-onset reset or object tracking is performed.")
        return
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    checkpoints, baseline = checked_checkpoints(a), backend.load_baselines(a)
    snapshots = {ds: backend.data_snapshot(a, ds) for ds in a.datasets}
    if a.preflight:
        for ds,c,f in requested_jobs(a):
            checkpoint = checkpoints[f"{ds}_{c}"]
            if baseline_alias(a, ds, c, f, checkpoint, baseline, snapshots) is not None:
                continue
            backend.subprocess.run([*backend.m3ed_command(a, checkpoint["checkpoint"],
                a.scratch / ("preflight-" + uuid4().hex), a.output / ("preflight-" + uuid4().hex), c, f), "--preflight"],
                cwd=ROOT, check=True)
        print("Read-only preflight verified sequence checkpoints, reusable heads and Semantic inputs.")
        return
    if a.output == a.scratch or a.output in a.scratch.parents or a.scratch in a.output.parents:
        raise ValueError("Semantic output and temporary cache roots must be separate")
    if (a.output == a.baseline_semantic_root or a.output in a.baseline_semantic_root.parents
            or a.baseline_semantic_root in a.output.parents):
        raise ValueError("New Semantic output must be separate from the reusable source artifacts")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(study=STUDY, steps=a.steps, scratch=str(a.scratch), datasets=a.datasets,
            conditions=a.conditions, checkpoints=checkpoints, baseline=baseline, data_snapshots=snapshots,
            paths={k: str(getattr(a,k)) for k in PATH_ARGS if k not in ("output", "scratch")})
        path = a.output / "inputs.json"
        if path.is_file():
            if read(path) != identity:
                raise ValueError("Different sequence-length inputs or checkpoints; choose a new --output")
        elif any(child.name != ".lock" for child in a.output.iterdir()):
            raise FileExistsError("Unidentified existing output; preserving artifacts")
        else:
            save(path, identity)
        dispatch(a, gpus, checkpoints, baseline, snapshots, lock)


if __name__ == "__main__":
    main()
