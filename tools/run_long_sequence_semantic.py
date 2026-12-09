#!/usr/bin/env python3
"""Frozen M3ED z/h heads and same-head resets for matched long-sequence training."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import long_sequence_protocol as protocol
from tools import run_memory_ablation_semantic as backend
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.run_temporal_downstream import idle_gpus

CONDITIONS = tuple(protocol.ARMS)
DATASETS = ("m3ed",)
FEATURES, GROUPS = backend.FEATURES, backend.GROUPS
PATH_ARGS = backend.PATH_ARGS
STUDY = "long_sequence_semantic"
read, save, sha256_file = backend.read, backend.save, backend.sha256_file
job_key = backend.job_key
requested_models, requested_jobs = backend.requested_models, backend.requested_jobs


def label(condition, feature):
    text = protocol.label(condition)
    if feature not in FEATURES:
        raise ValueError("Expected z or h readout")
    return text + ("・読み出しh（履歴保持）" if feature == "h" else "・推論はencoderのみ（z）")


def physical_history_condition(condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown long-sequence condition")
    return "E1_b12_skip"


def receipt_metadata(condition, checkpoint):
    metadata = checkpoint["training_metadata"]
    return dict(training_metadata=metadata, **{key: metadata[key] for key in (
        "sequence_length", "gradient_accumulation", "detach_state_every", "frames_per_update", "planned_frames")})


CONTEXT = backend.SemanticContext(STUDY, label, physical_history_condition, receipt_metadata)


def configure(a):
    a.semantic_context, a.project_root = CONTEXT, ROOT
    a.scratch = a.scratch or a.data / "downstream_scratch" / (a.output.parent.name + "_" + a.output.name)
    for name in PATH_ARGS:
        setattr(a, name, getattr(a, name).expanduser().resolve())
    return a


def source_plan_path(a):
    return a.stage1_root.parent / "plan.json"


def checkpoint_metadata(path):
    # Keep read-only CLI plans and portable tests free from Torch imports.
    from event_state.training import load_checkpoint_config_metadata
    return load_checkpoint_config_metadata(path)


def validate_checkpoint_config(config, global_step, plan, condition, steps):
    """Bind the final model to the arm and common, unmasked h-only objective."""
    from event_state.dense.common_protocol import audit_common
    audit_common(config)
    arm = protocol.ARMS[condition]
    training, temporal = config["training"], config["model"]["temporal"]
    sampling, loss = training.get("sampling", {}), config["loss"]
    basic = backend.conditions.CONDITIONS[0]
    mask = backend.conditions.mask_recipe(basic)
    recipe = backend.conditions.loss_recipe(basic, stage="full")
    if (global_step != steps or config.get("seed") != 0 or config["dataset"].get("name") != "m3ed"
            or config["dataset"].get("train_sequences") != list(protocol.TRAIN)
            or config["dataset"].get("sequence_length") != arm["sequence_length"]
            or training.get("long_sequence_study") != condition or training.get("max_steps") != steps
            or training.get("gradient_accumulation") != arm["gradient_accumulation"]
            or training.get("precision") != "fp16" or training.get("validation_enabled", True)
            or sampling.get("mode") != "mixed" or sampling.get("batching") != "separate"
            or sampling.get("random_batch_size") != 1 or sampling.get("stream_batch_size") != 1
            or sampling.get("random_weight") != 1 or sampling.get("stream_weight") != 1
            or training.get("batch_size") != 2 or not config.get("teacher", {}).get("cache_features")
            or temporal.get("type") != "four_stage_lstm" or temporal.get("after_blocks") != [12]
            or temporal.get("residual_skip") is not True
            or temporal.get("detach_state_every") != arm["detach_state_every"]
            or any(temporal.get(key) != 384 for key in ("input_dim", "hidden_dim", "output_dim"))
            or training.get("observation_mask") != mask
            or training.get("event_dropout", {}).get("enabled", False)
            or config["dataset"].get("activity_mask", False)
            or not loss.get("h_distill", {}).get("enabled")
            or loss.get("h_distill", {}).get("cosine_weight") != 1
            or loss.get("h_distill", {}).get("mse_weight") != 1
            or loss.get("z_objective", {}).get("type") != "none"
            or loss.get("z_objective", {}).get("weight") != 0):
        raise ValueError("Final checkpoint differs from the matched long-sequence arm")
    for key in ("kind", "intra_weight", "cross_weight", "gram_row_chunk_size", "relation_gradient_diagnostics"):
        if loss.get(key) != recipe[key]:
            raise ValueError(f"Long-sequence objective differs in {key}")
    if plan["training"]["steps"] != steps or plan["training"]["frames_per_update"] != 1024:
        raise ValueError("Different planned long-sequence update/input budget")
    return mask, recipe


def checked_checkpoints(a):
    plan_path = source_plan_path(a)
    plan = read(plan_path)
    protocol.verify_plan_files(plan)
    summary_path = a.stage1_root / "summary.json"
    summary = read(summary_path)
    if (not (a.stage1_root / "_SUCCESS").is_file()
            or summary.get("study") != protocol.STUDY or summary.get("phase") != "full"
            or summary.get("plan_sha256") != sha256_file(plan_path)
            or set(summary.get("results", {})) != set(CONDITIONS)):
        raise ValueError("Require all three verified full long-sequence training arms")
    if a.steps != plan["training"]["steps"]:
        raise ValueError("Semantic --steps differs from completed Stage 1")
    source = plan["source"]
    if sha256_file(source["checkpoint"]) != source["checkpoint_sha256"]:
        raise ValueError("The shared model-only initialization changed")
    artifacts, reports = {}, {}
    for condition in CONDITIONS:
        row = summary["results"][condition]
        artifact = Path(row["artifact"]).resolve(strict=True)
        if (row.get("phase") != "full" or row.get("condition") != condition or row.get("status") != "complete"
                or not artifact.is_relative_to(a.stage1_root / condition)):
            raise ValueError("Stage 1 result belongs to a different condition/output")
        protocol.checked_artifact(artifact, plan_path, "full", condition)
        artifacts[condition], reports[condition] = artifact, read(artifact / "training_summary.json")
    if summary.get("budget_comparison") != protocol.compare_training(reports, plan, "full"):
        raise ValueError("Stage 1 summary no longer proves the matched input/update budgets")
    result = {}
    for dataset, condition in requested_models(a):
        artifact = artifacts[condition]
        path = artifact / "checkpoint.pt"
        metadata = checkpoint_metadata(path)
        mask, loss = validate_checkpoint_config(metadata.config, metadata.global_step, plan, condition, a.steps)
        training = reports[condition]
        if (training.get("successful_updates") != a.steps or training.get("optimizer_attempts") != a.steps
                or training.get("optimizer_skips") != 0 or training.get("input_frames_seen") != a.steps * 1024
                or training.get("source_checkpoint_sha256") != source["checkpoint_sha256"]):
            raise ValueError("Stage 1 did not complete the exact shared input/update budget")
        arm = protocol.ARMS[condition]
        details = dict(arm, steps=a.steps, planned_frames=a.steps * 1024, frames_per_update=1024,
            seed=0, source_global_step=source["global_step"], stage1_plan_sha256=sha256_file(plan_path),
            stage1_summary=str(summary_path), stage1_summary_sha256=sha256_file(summary_path),
            stage1_artifact=str(artifact), stage1_manifest_sha256=sha256_file(artifact / "manifest.json"),
            training_summary=training, common_train=list(protocol.TRAIN), semantic_validation=list(protocol.VALIDATION),
            semantic_split="m3ed_semantic_common_v1")
        result[f"{dataset}_{condition}"] = dict(checkpoint=str(path), backbone_sha256=sha256_file(path),
            initialized_from=source["checkpoint"], initial_checkpoint_sha256=source["checkpoint_sha256"],
            seed=0, global_step=a.steps, mask_recipe=mask, loss_recipe=loss,
            stage1_plan_sha256=details["stage1_plan_sha256"], training_metadata=details)
    return result


def checkpoint_path(a, dataset, condition):
    # Dry plans cannot know a future attempt UUID and must not load checkpoints.
    return a.stage1_root / condition / "attempt-*/checkpoint.pt"


def worker_command(a, job, status, result, lock_fd):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute", "--worker", job["dataset"],
        job["condition"], job["feature"], "--steps", str(a.steps), "--worker-status", str(status),
        "--worker-result", str(result), "--worker-cache-bytes", str(job["remaining_cache_bytes"]),
        "--parent-lock-fd", str(lock_fd)]
    for name in PATH_ARGS:
        command += ["--" + name.replace("_", "-"), str(getattr(a, name))]
    return command


def write_summary(a, baseline, fitted, *, workers_finished=False):
    # Publish the final marker only after this study's enriched summary is saved.
    backend.write_summary(a, baseline, fitted, workers_finished=False)
    path = a.output / "summary.json"
    value = read(path)
    value["source_plan"] = str(source_plan_path(a))
    value["source_plan_sha256"] = sha256_file(source_plan_path(a))
    value["primary_comparison"] = dict(
        short_control=CONDITIONS[0], same_input_short_gradient=CONDITIONS[1], long_gradient=CONDITIONS[2],
        note="The two T512 arms share input; T32 also changes clip grouping despite the matched update/window budget.")
    for dataset, condition in requested_models(a):
        h, z = (fitted.get(job_key(dataset, condition, feature)) for feature in ("h", "z"))
        if h is not None and z is not None:
            value["comparisons"][f"{dataset}_{condition}"].update(
                z_mIoU=z["mIoU"], continuous_h_mIoU=h["mIoU"],
                reset_h_mIoU=h["history"]["reset_each_window_mIoU"])
    save(path, value)
    if (workers_finished and set(fitted) == {job_key(*job) for job in requested_jobs(a)}
            and len(value["comparisons"]) == len(requested_models(a))):
        (a.output / "_SUCCESS").write_text("All long-sequence z/h heads and same-head resets verified.\n")


def dispatch(a, gpus, checkpoints, baseline, snapshots, lock):
    (a.output / "_SUCCESS").unlink(missing_ok=True)
    fitted, pending = {}, []
    estimate = None
    for dataset, condition, feature in requested_jobs(a):
        key = job_key(dataset, condition, feature)
        checkpoint = checkpoints[f"{dataset}_{condition}"]
        if (a.output / key / "verified.json").is_file():
            fitted[key] = backend.verify_saved(a, dataset, condition, feature, checkpoint)
            continue
        if estimate is None:
            estimate = backend.estimate_bytes(a, dataset, Path(checkpoint["checkpoint"]))
        pending.append(dict(name=key, dataset=dataset, condition=condition, feature=feature,
            label=label(condition, feature), kind="semantic", remaining_cache_bytes=estimate))
    save(a.output / "plan.json", dict(study=STUDY, steps=a.steps,
        source_plan=str(source_plan_path(a)), source_plan_sha256=sha256_file(source_plan_path(a)),
        jobs=[dict(name=job_key(ds,c,f), dataset=ds, condition=c, feature=f, label=label(c,f),
            checkpoint=checkpoints[f"{ds}_{c}"]["checkpoint"],
            training_metadata=checkpoints[f"{ds}_{c}"]["training_metadata"])
            for ds,c,f in requested_jobs(a)], gpus=list(gpus)))
    write_summary(a, baseline, fitted)

    def unchanged():
        if backend.load_baselines(a) != baseline or checked_checkpoints(a) != checkpoints:
            raise ValueError("Stage 1 model, training recipe or E0 controls changed during Semantic fitting")
        for snapshot in snapshots.values():
            backend.check_snapshot(snapshot)

    def completed(key, result):
        dataset, condition, feature = (result[name] for name in ("dataset", "condition", "feature"))
        if key != job_key(dataset, condition, feature) or (dataset, condition, feature) not in requested_jobs(a):
            raise ValueError("Worker returned another long-sequence readout")
        fitted[key] = backend.verify_saved(a, dataset, condition, feature, checkpoints[f"{dataset}_{condition}"])
        unchanged()
        write_summary(a, baseline, fitted)

    if pending:
        a.scratch.mkdir(parents=True, exist_ok=True)
        print(f"Long-sequence Semantic: {len(pending)} pending z/h heads; h includes same-head reset", flush=True)
        directory = a.output / "logs" / ("dispatch-" + uuid4().hex)
        try:
            run_parallel(pending, gpus, scratch=a.scratch,
                state_dir=directory, lock_fd=lock.fileno(), idle_devices=idle_placement_gpus,
                worker_command=lambda job,sp,rp: worker_command(a,job,sp,rp,lock.fileno()), on_complete=completed)
        except BaseException:
            for path in sorted(directory.glob("*.log")):
                with path.open("rb") as stream:
                    stream.seek(max(0,path.stat().st_size-20000))
                    print(f"Worker log: {path}\n"+"\n".join(stream.read().decode(errors="replace").splitlines()[-45:]),flush=True)
            raise
    unchanged()
    for dataset, condition, feature in requested_jobs(a):
        fitted[job_key(dataset,condition,feature)] = backend.verify_saved(
            a, dataset, condition, feature, checkpoints[f"{dataset}_{condition}"])
    write_summary(a, baseline, fitted, workers_finished=True)
    print(f"Completed {len(fitted)} long-sequence Semantic heads and three same-head resets: {a.output}/summary.json", flush=True)


def parser():
    p = backend.parser()
    p.description = __doc__
    for action in p._actions:
        if action.dest == "datasets":
            action.choices, action.default = DATASETS, list(DATASETS)
        elif action.dest == "conditions":
            action.choices, action.default = CONDITIONS, list(CONDITIONS)
        elif action.dest == "stage1_root":
            action.default = ROOT / "outputs/long_sequence_20261209/full"
        elif action.dest == "output":
            action.default = ROOT / "outputs/long_sequence_20261209/semantic"
        elif action.dest == "steps":
            action.default = 625
    return p


def main(argv=None):
    p = parser()
    a = configure(p.parse_args(argv))
    if (a.steps < 1 or a.cross_weight != 4.0 or len(set(a.datasets)) != len(a.datasets)
            or len(set(a.conditions)) != len(a.conditions)):
        p.error("Expected the fixed M3ED basic-h study and distinct models")
    try:
        gpus = parse_gpus(a.gpus)
    except ValueError as error:
        p.error(str(error))
    if a.status:
        rows = read(a.output / "summary.json").get("semantic", {}) if (a.output / "summary.json").is_file() else {}
        for ds,c,f in requested_jobs(a):
            print(f"[{job_key(ds,c,f)}] {label(c,f)} | " + ("verified head" if job_key(ds,c,f) in rows else "pending"))
        print(f"{len(rows)}/{len(requested_jobs(a))} | 完了印={(a.output / '_SUCCESS').is_file()}")
        return
    if a.worker:
        dataset, condition, feature = a.worker
        if (dataset not in DATASETS or condition not in CONDITIONS or feature not in FEATURES or not a.execute
                or a.parent_lock_fd is None or a.worker_status is None or a.worker_result is None
                or type(a.worker_cache_bytes) is not int or a.worker_cache_bytes < 0):
            p.error("Expected an assigned long-sequence Semantic worker")
        if not os.path.samestat(os.fstat(a.parent_lock_fd), (a.output / ".lock").stat()):
            raise ValueError("Worker received another output root's lock")
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
            raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
        a.datasets, a.conditions = [dataset], [condition]
        checkpoint = checked_checkpoints(a)[f"{dataset}_{condition}"]
        backend.verify_worker_inputs(a, dataset, condition, checkpoint)
        result = backend.run_probe(a, dataset, condition, feature, checkpoint, a.parent_lock_fd)
        save(a.worker_result, result)
        return
    for dataset,condition,feature in requested_jobs(a):
        print(f"[{job_key(dataset,condition,feature)}] {label(condition,feature)} | "
              f"checkpoint: {checkpoint_path(a,dataset,condition)}")
    if not (a.execute or a.preflight):
        print("Read-only plan: 3 matched M3ED conditions x z/h, each h head with same-head reset. No legacy head aliases.")
        return
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    checkpoints, baseline = checked_checkpoints(a), backend.load_baselines(a)
    snapshots = {dataset: backend.data_snapshot(a,dataset) for dataset in a.datasets}
    if a.preflight:
        for dataset,condition,feature in requested_jobs(a):
            backend.subprocess.run([*backend.m3ed_command(a, checkpoints[f"{dataset}_{condition}"]["checkpoint"],
                a.scratch / ("preflight-" + uuid4().hex), a.output / ("preflight-" + uuid4().hex), condition,feature),
                "--preflight"], cwd=ROOT, check=True)
        print("Read-only preflight verified all long-sequence models and Semantic inputs.")
        return
    if a.output == a.scratch or a.output in a.scratch.parents or a.scratch in a.output.parents:
        raise ValueError("Semantic output and temporary cache roots must be separate")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(study=STUDY, steps=a.steps, cross_weight=a.cross_weight,
            scratch=str(a.scratch), datasets=a.datasets, conditions=a.conditions,
            checkpoints=checkpoints, baseline=baseline, data_snapshots=snapshots,
            paths={key:str(getattr(a,key)) for key in PATH_ARGS if key not in ("output","scratch")})
        path = a.output / "inputs.json"
        if path.is_file():
            if read(path) != identity:
                raise ValueError("Different long-sequence Semantic inputs; preserve artifacts and choose a new output")
        elif any(child.name != ".lock" for child in a.output.iterdir()):
            raise FileExistsError("Unidentified Semantic output is preserved")
        else:
            save(path, identity)
        dispatch(a,gpus,checkpoints,baseline,snapshots,lock)


if __name__ == "__main__":
    main()
