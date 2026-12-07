#!/usr/bin/env python3
"""Matched model-only warm starts for observation-mask x Cross distillation.

Without --preflight/--execute this prints an unverified plan without Torch or
server data access. Incomplete training directories are never overwritten.
"""
import argparse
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
from event_state.dense.protocol import digest, sha256_file
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.memory_ablation_conditions import (
    CONDITIONS, DATASETS, DEFAULT_SOURCE_ROOT, DEFAULT_SMOKE_ROOT, DEFAULT_STAGE1_ROOT,
    DEFAULT_STEPS, DEFAULT_SMOKE_STEPS, label, loss_recipe, mask_recipe,
)
from tools.placement_gpu import idle_placement_gpus
from tools.run_dense_pretrain import _hydra_object
from tools.stage1_progress import Stage1JobProgress
from tools.summarize_training_logs import parse_log


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_checkpoint(a, dataset):
    return a.source_root / f"{dataset}_E1_b12_skip_w1/checkpoints/step_00099999.pt"


def source_metadata(path):
    # Explicit server modes only: the training package imports Torch.
    from event_state.training import load_checkpoint_config_metadata
    from event_state.training.warm_start import validate_source_config
    metadata = load_checkpoint_config_metadata(path)
    dataset = metadata.config["dataset"]["name"]
    validate_source_config(metadata.config, metadata.global_step, dataset)
    return metadata.config


def recipes(a, condition):
    mask = mask_recipe(condition, probability=a.mask_probability, patch_fraction=a.patch_fraction,
                       suffix_windows=a.suffix_windows, recovery_windows=a.recovery_windows,
                       min_prefix_windows=a.min_prefix_windows, min_active_pixels=a.min_active_pixels,
                       min_active_frames=a.min_active_frames)
    return mask, loss_recipe(condition, a.cross_weight, a.stage)


def plan(a, *, check_inputs=False, metadata_loader=source_metadata):
    """Build identical-budget jobs; only explicit server modes validate assets."""
    if a.seed != 0 or a.num_workers < 0 or a.steps < 2 or a.smoke_steps < 2:
        raise ValueError("Use seed 0, nonnegative workers and at least two updates")
    if not a.datasets or len(set(a.datasets)) != len(a.datasets) or any(d not in DATASETS for d in a.datasets):
        raise ValueError("Choose distinct supported datasets")
    steps = a.smoke_steps if a.stage == "smoke" else a.steps
    warmup = min(9 if a.stage == "smoke" else 99, steps - 1)
    jobs = []
    for ds in a.datasets:
        protocol = load_common(ds)
        initial = source_checkpoint(a, ds)
        stats_path = a.statistics_dir / f"{ds}_common.json"
        if check_inputs:
            source = metadata_loader(initial)
            if source["dataset"]["name"] != ds:
                raise ValueError("Source checkpoint belongs to another dataset")
            stats = read(stats_path)
            if (stats.get("protocol_sha256") != digest(protocol) or stats.get("sequences") != protocol["splits"]["train"]
                    or stats.get("event_window_us") is not None
                    or source["dataset"]["normalization_provenance"] != {
                        k: stats[k] for k in ("sequences", "normalize_mean", "normalize_std", "protocol_sha256")}):
                raise ValueError(f"{ds}: statistics must match the completed source and common train pool")
            mean, std = stats["normalize_mean"], stats["normalize_std"]
            if len(mean) != 3 or len(std) != 3 or not all(math.isfinite(v) for v in mean + std) or min(std) <= 0:
                raise ValueError("Invalid normalization coefficients")
            source_sha, stats_sha = sha256_file(initial), sha256_file(stats_path)
        else:
            source = None
            stats = dict(protocol_sha256=digest(protocol), sequences=protocol["splits"]["train"],
                         normalize_mean=[0., 0., 0.], normalize_std=[1., 1., 1.], event_window_us=None)
            source_sha, stats_sha = "UNVERIFIED_PREFLIGHT_REQUIRED", None
        events = a.data_root / ("DSEC_cache/events/gep_rgb" if ds == "dsec" else "m3ed_cache/half_dagr")
        teacher = a.data_root / ("DSEC_cache/dinov3_vits16" if ds == "dsec" else "m3ed_cache/dinov3_vits16_640x352")
        data = a.data_root / "DSEC" if ds == "dsec" else events
        if check_inputs:
            for directory in (data, events, teacher):
                if not directory.is_dir():
                    raise FileNotFoundError(directory)
            if not a.teacher_checkpoint.is_file():
                raise FileNotFoundError(a.teacher_checkpoint)
        branch, clip = (4, 8) if ds == "dsec" else (2, 16)
        for condition in CONDITIONS:
            mask, loss = recipes(a, condition)
            if mask["suffix_windows"] + mask["recovery_windows"] + mask["min_prefix_windows"] > clip:
                raise ValueError("Observation prefix, suffix and recovery do not fit the training clip")
            if mask["min_active_frames"] > clip - mask["suffix_windows"] - mask["recovery_windows"]:
                raise ValueError("Observation evidence cannot fit the prefix")
            name = f"{ds}_{condition}_w1"
            output = a.output_root / name
            command = [sys.executable, "-u", "train.py", f"dataset={'dsec_det_train41' if ds == 'dsec' else 'm3ed_half_dagr'}",
                       "model=four_stage_lstm", "experiment=h_distill_lstm", "seed=0", "device=auto",
                       f"dataset.root={data}", "++dataset.common_stage1=true",
                       "dataset.train_sequences=" + json.dumps(protocol["splits"]["train"], separators=(",", ":")),
                       "dataset.val_sequences=null", "dataset.val_split=null",
                       "++dataset.normalization_provenance=" + _hydra_object(stats),
                       "dataset.representation.normalize_mean=" + json.dumps(stats["normalize_mean"], separators=(",", ":")),
                       "dataset.representation.normalize_std=" + json.dumps(stats["normalize_std"], separators=(",", ":")),
                       f"dataset.event_cache_dir={events}", f"teacher.cache_dir={teacher}", "teacher.cache_features=true",
                       f"teacher.checkpoint={a.teacher_checkpoint}", f"++model.event_encoder.checkpoint={a.teacher_checkpoint}",
                       "++model.temporal.after_blocks=[12]", "++model.temporal.residual_skip=true",
                       "++dataset.activity_mask=false", "dataset.augmentation.enabled=false",
                       "training.event_dropout.enabled=false", "training.validation_enabled=false",
                       "training.sampling.mode=mixed", "++training.sampling.batching=joined",
                       f"++training.sampling.stream_segments_per_sequence={1 if ds == 'dsec' else 2}",
                       f"training.sampling.random_batch_size={branch}", f"training.sampling.stream_batch_size={branch}",
                       "training.sampling.random_weight=1.0", "training.sampling.stream_weight=1.0",
                       "training.sampling.shuffle_sequences=true", f"training.batch_size={2 * branch}",
                       "training.gradient_accumulation=1", "++training.distributed_world_size=1",
                       f"dataset.sequence_length={clip}", f"training.max_steps={steps}", f"scheduler.warmup_steps={warmup}",
                       "optimizer.lr=0.0001", "training.precision=fp16", f"training.num_workers={a.num_workers}",
                       "training.resume=null", f"++training.initialize_from={initial}",
                       f"++training.initialize_sha256={source_sha}",
                       f"training.checkpoint_every={steps if a.stage == 'smoke' else min(1000, steps)}",
                       f"training.log_every={1 if a.stage == 'smoke' else 20}",
                       f"experiment.name={condition}", f"hydra.run.dir={output}", "hydra.output_subdir=null",
                       "hydra/job_logging=disabled", "hydra/hydra_logging=disabled"]
            if ds == "m3ed":
                command.append(f"dataset.prepared_root={events}")
            command.append("++training.observation_mask={" + ",".join(
                k + ":" + json.dumps(v, separators=(",", ":")) for k, v in mask.items()) + "}")
            for field in ("kind", "intra_weight", "cross_weight", "gram_row_chunk_size", "relation_gradient_diagnostics"):
                value = str(loss[field]).lower() if isinstance(loss[field], bool) else str(loss[field])
                command.append(f"++loss.{field}={value}")
            jobs.append(dict(name=name, dataset=ds, condition=condition, label=label(condition), command=command,
                stage=a.stage, steps=steps, world=1, checkpoint=str(output / "checkpoints" / f"step_{steps:08d}.pt"),
                initial_checkpoint=str(initial), initial_checkpoint_sha256=source_sha,
                source_global_step=99999, initialization="model_only_fresh_optimizer_scheduler_stream",
                mask_recipe=mask, loss_recipe=loss, after_blocks=[12], residual_skip=True,
                effective_clips=2 * branch, planned_frames=steps * 2 * branch * clip,
                statistics=str(stats_path), statistics_sha256=stats_sha, protocol=protocol))
            jobs[-1]["source_config"] = source
    return jobs


def compose_job(job):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="config", overrides=job["command"][job["command"].index("train.py") + 1:])
    # Hydra sets this resolver during train.py, whereas compose() has no run.
    cfg.output.directory = str(Path(job["checkpoint"]).parent.parent)
    return cfg, OmegaConf.to_container(cfg, resolve=True)


def preflight_job(job):
    from event_state.training import load_checkpoint_config_metadata
    from event_state.training.factory import validate_config
    from event_state.training.warm_start import validate_initialization_config
    from event_state.training.checkpoint import critical_config
    path = Path(job["initial_checkpoint"])
    if sha256_file(path) != job["initial_checkpoint_sha256"]:
        raise ValueError("Source checkpoint changed since the plan was validated")
    source = load_checkpoint_config_metadata(path)
    if source.config != job["source_config"]:
        raise ValueError("Source configuration changed since the plan was validated")
    cfg, current = compose_job(job)
    validate_config(cfg)
    validate_initialization_config(current, source.config, source.global_step)
    saved = source.signatures.get("evaluation", {})
    canonical = critical_config(current, mode="evaluation")
    if source.signatures.get("format_version") != 1 or any(saved.get(k) != canonical.get(k) for k in ("model", "teacher")):
        raise ValueError("Source model/teacher signature differs from the current pretrained assets")
    return current


def smoke_health(job, logfile):
    """Require real mask exposure and finite, active loss paths before full fit."""
    logfile = Path(logfile).resolve(strict=True)
    root = Path(job["checkpoint"]).parent.parent.parent.resolve()
    if (not logfile.is_relative_to(root / "logs") or logfile.name != job["name"] + ".log"
            or not logfile.parent.name.startswith("dispatch-")):
        raise ValueError("Smoke diagnostics must come from this job's managed worker log")
    records = parse_log(logfile)["train"]
    if [r.step for r in records] != list(range(1, job["steps"] + 1)):
        raise ValueError("Smoke health requires one complete train record per successful update")
    required = ("loss", "h_distill_loss", "h_base_loss", "grad_norm", "grad_norm/event_encoder", "grad_norm/temporal",
                "h_projected_base_grad_norm_loss", "h_projected_cross_grad_norm_loss",
                "h_projected_weighted_cross_grad_norm_loss", "h_cross_loss", "h_weighted_cross_loss")
    if (any(any(k not in r.values for k in required) for r in records)
            or any(not math.isfinite(v) for r in records for v in r.values.values())):
        raise ValueError("Smoke health found missing diagnostics or nonfinite loss/gradient metrics")
    for field in ("grad_norm/event_encoder", "grad_norm/temporal", "h_projected_base_grad_norm_loss"):
        if not any(r.values[field] > 0 for r in records):
            raise ValueError(f"Smoke health found no active gradient for {field}")
    cross_active = job["loss_recipe"]["cross_weight"] > 0
    cross_fields = ("h_cross_loss", "h_weighted_cross_loss", "h_projected_cross_grad_norm_loss",
                    "h_projected_weighted_cross_grad_norm_loss")
    if cross_active:
        if any(not any(r.values[field] > 0 for r in records) for field in cross_fields):
            raise ValueError("Cross smoke arm did not exercise a positive loss and gradient")
    elif any(r.values[field] != 0 for r in records for field in cross_fields):
        raise ValueError("Cross diagnostics must remain zero in the no-Cross smoke arms")
    applied = [r.values.get("observation_mask_applied_clip_fraction", 0.) for r in records]
    fractions = [r.values.get("observation_mask_fraction", 0.) for r in records]
    if job["mask_recipe"]["enabled"]:
        if (any("observation_mask_applied_clip_fraction" not in r.values or "observation_mask_fraction" not in r.values
                for r in records) or max(applied) <= 0 or max(fractions) <= 0):
            raise ValueError("Mask smoke arm never masked an observed patch; inspect prefix eligibility before full training")
    elif any(v != 0 for v in (*applied, *fractions)):
        raise ValueError("No-mask smoke arm unexpectedly applied an observation mask")
    return dict(log=str(logfile), log_sha256=sha256_file(logfile), successful_records=len(records),
                all_logged_metrics_finite=True, mask_exercised=max(applied) > 0,
                maximum_applied_clip_fraction=max(applied), maximum_mask_fraction=max(fractions),
                cross_exercised=cross_active, active_encoder_and_temporal_gradients=True)


def verified_job(job, *, smoke_log=None):
    from event_state.training import load_checkpoint_config_metadata
    from tools.memory_ablation_conditions import validate_checkpoint
    checkpoint = Path(job["checkpoint"])
    metadata = load_checkpoint_config_metadata(checkpoint)
    validate_checkpoint(metadata.config, job["dataset"], job["condition"], metadata.global_step,
                        steps=job["steps"], stage=job["stage"],
                        cross_weight=job["loss_recipe"]["cross_weight"] or 4.0,
                        mask=job["mask_recipe"], initial_checkpoint_sha256=job["initial_checkpoint_sha256"])
    _, expected = compose_job(job)
    from event_state.training.warm_start import plain
    if plain(metadata.config) != expected:
        raise ValueError("Completed checkpoint config differs from its exact planned command")
    summary = read(checkpoint.parent.parent / "training_summary.json")
    attempts, frames = summary.get("optimizer_attempts"), summary.get("input_frames_seen")
    if (summary.get("successful_updates") != job["steps"] or summary.get("world_size") != 1
            or type(attempts) is not int or attempts < job["steps"]
            or summary.get("optimizer_skips") != attempts - job["steps"]
            or type(frames) is not int or frames < job["planned_frames"]):
        raise ValueError("Training summary does not confirm the requested successful updates")
    result = dict(name=job["name"], dataset=job["dataset"], condition=job["condition"], label=job["label"],
                checkpoint=str(checkpoint), checkpoint_sha256=sha256_file(checkpoint), global_step=metadata.global_step,
                initial_checkpoint=job["initial_checkpoint"], initial_checkpoint_sha256=job["initial_checkpoint_sha256"],
                mask_recipe=job["mask_recipe"], loss_recipe=job["loss_recipe"], training_summary=summary)
    if job["stage"] == "smoke":
        if smoke_log is None:
            smoke_log = read(checkpoint.parent.parent / "verified.json")["smoke_health"]["log"]
        result["smoke_health"] = smoke_health(job, smoke_log)
    return result


def reuse_completed(job):
    directory = Path(job["checkpoint"]).parent.parent
    receipt = directory / "verified.json"
    if not directory.exists():
        return None
    if not receipt.is_file():
        raise FileExistsError(f"Preserving incomplete training at {directory}; choose a new --output-root for a fresh attempt")
    saved = read(receipt)
    actual = verified_job(job)
    if any(saved.get(k) != v for k, v in actual.items()):
        raise ValueError(f"Completed training artifacts changed: {directory}")
    return saved


def worker(a):
    if a.parent_lock_fd is None or a.worker_status is None or a.worker_result is None:
        raise ValueError("Worker must be assigned by the locked parent launcher")
    if not os.path.samestat(os.fstat(a.parent_lock_fd), (a.output_root / ".lock").stat()):
        raise ValueError("Worker received another output root's lock")
    from tools.run_temporal_downstream import idle_gpus
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    jobs = read(a.output_root / "plan.json")
    job = next(j for j in jobs if j["name"] == a.worker)
    directory = Path(job["checkpoint"]).parent.parent
    if directory.exists():
        raise FileExistsError(f"Preserving existing worker directory: {directory}; use a new --output-root")
    started = time.time()
    base = dict(started_at=started, pid=os.getpid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""), remaining_cache_bytes=0)
    def status(phase):
        save(a.worker_status, dict(base, phase=phase))
    status("validating model-only warm start")
    preflight_job(job)
    if sha256_file(job["statistics"]) != job["statistics_sha256"]:
        raise ValueError("Normalization statistics changed after preflight")
    status("Stage 1 additional training")
    proc = subprocess.Popen(job["command"], cwd=ROOT, pass_fds=(a.parent_lock_fd,))
    progress = Stage1JobProgress()
    while proc.poll() is None:
        update = progress.status(a.worker_status.with_name(job["name"] + ".log"), job["steps"], time.monotonic())
        if update:
            print(f"[{job['name']}] {job['label']} | {update}", flush=True)
        time.sleep(2)
    if proc.returncode:
        raise RuntimeError(f"{job['name']}: train.py exited with status {proc.returncode}")
    status("verifying final checkpoint")
    result = verified_job(job, smoke_log=a.worker_status.with_name(job["name"] + ".log"))
    result.update(started_at=started, finished_at=time.time())
    result["wall_seconds"] = result["finished_at"] - started
    save(directory / "verified.json", result)
    save(a.worker_result, result)
    status("completed")


def execute(a, jobs, gpus):
    a.output_root.mkdir(parents=True, exist_ok=True)
    with (a.output_root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = a.output_root / "plan.json"
        if plan_path.is_file():
            if read(plan_path) != jobs:
                raise ValueError("Different experiment inputs; choose a new --output-root")
        elif any(p.name != ".lock" for p in a.output_root.iterdir()):
            raise FileExistsError("Unidentified output preserved; choose a new --output-root")
        else:
            save(plan_path, jobs)
            (a.output_root / "source.patch").write_text(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT, text=True))
            (a.output_root / "revision.txt").write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True))
            snapshot = a.output_root / "source"
            for folder in ("event_state", "tools", "configs", "tests"):
                shutil.copytree(ROOT / folder, snapshot / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            shutil.copy2(ROOT / "train.py", snapshot / "train.py")
            for ds in a.datasets:
                shutil.copy2(a.statistics_dir / f"{ds}_common.json", a.output_root / f"{ds}_common.json")
        (a.output_root / "_SUCCESS").unlink(missing_ok=True)
        fitted, pending = {}, []
        for job in jobs:
            result = reuse_completed(job)
            if result is not None:
                fitted[job["name"]] = result
                print(f"[{job['name']}] {job['label']} | verified existing training", flush=True)
            else:
                pending.append(dict(job, kind="stage1", remaining_cache_bytes=0))
        def completed(name, value):
            job = next(j for j in jobs if j["name"] == name)
            fitted[name] = reuse_completed(job)
            save(a.output_root / "summary.json", dict(results=fitted, requested_jobs=[j["name"] for j in jobs]))
        def command(job, status, result):
            return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job["name"],
                    "--output-root", str(a.output_root), "--worker-status", str(status), "--worker-result", str(result),
                    "--parent-lock-fd", str(lock.fileno())]
        if pending:
            run_parallel(pending, gpus, scratch=a.output_root, state_dir=a.output_root / "logs" / ("dispatch-" + uuid4().hex),
                         lock_fd=lock.fileno(), idle_devices=idle_placement_gpus, worker_command=command, on_complete=completed)
        for job in jobs:
            if sha256_file(job["initial_checkpoint"]) != job["initial_checkpoint_sha256"]:
                raise ValueError("Source checkpoint changed before final verification")
            fitted[job["name"]] = reuse_completed(job)
        save(a.output_root / "summary.json", dict(results=fitted, requested_jobs=[j["name"] for j in jobs]))
        (a.output_root / "_SUCCESS").write_text("All model-only warm-start jobs and final checkpoint recipes verified.\n")
        print(f"Completed memory-ablation Stage 1 {a.stage}: {len(jobs)} jobs | {a.output_root}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "full"), default="smoke")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=["m3ed"])
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--smoke-steps", type=int, default=DEFAULT_SMOKE_STEPS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--statistics-dir", type=Path, default=ROOT / "outputs/stage1_joined_baseline_full_20261107")
    p.add_argument("--teacher-checkpoint", type=Path, default=Path("/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"))
    p.add_argument("--source-root", type=Path, default=ROOT / DEFAULT_SOURCE_ROOT)
    p.add_argument("--output-root", type=Path)
    p.add_argument("--cross-weight", type=float, default=4.)
    p.add_argument("--mask-probability", type=float, default=.5)
    p.add_argument("--patch-fraction", "--mask-fraction", dest="patch_fraction", type=float, default=.25)
    for name, default in (("suffix-windows", 4), ("recovery-windows", 1), ("min-prefix-windows", 2),
                          ("min-active-pixels", 1), ("min-active-frames", 1)):
        aliases = ["--" + name]
        if name in ("suffix-windows", "recovery-windows"):
            aliases.append("--mask-" + name)
        p.add_argument(*aliases, dest=name.replace("-", "_"), type=int, default=default)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--worker-status", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--parent-lock-fd", type=int, help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    a.output_root = a.output_root or ROOT / (DEFAULT_SMOKE_ROOT if a.stage == "smoke" else DEFAULT_STAGE1_ROOT)
    for key in ("output_root", "source_root", "data_root", "statistics_dir", "teacher_checkpoint"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    if a.worker:
        worker(a)
        return
    try:
        gpus = parse_gpus(a.gpus)
        jobs = plan(a, check_inputs=a.preflight or a.execute)
    except (ValueError, FileNotFoundError) as error:
        p.error(str(error))
    for job in jobs:
        print(f"[{job['name']}] {job['label']} | +{job['steps']} updates | source={job['initial_checkpoint']}", flush=True)
    if not (a.execute or a.preflight):
        print("UNVERIFIED plan only; no checkpoint/data loaded. Use --preflight or --execute on the learning server.")
        return
    for job in jobs:
        preflight_job(job)
    if a.preflight:
        print("Read-only preflight verified source checkpoints, warm-start compatibility and all composed jobs.")
        return
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    execute(a, jobs, gpus)


if __name__ == "__main__":
    main()
