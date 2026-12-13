#!/usr/bin/env python3
"""Matched fresh E0/E1/M1/M2 Stage 1 distillation on the M3ED common train split."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.protocol import digest, sha256_file
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.run_memory_ablation import _run
from tools.run_memory_ablation_stage1 import compose_job, read, save
from tools.run_sequence_length_stage1 import _override, verify_training_budget
from tools.run_stage1_common import plan as common_plan
from tools.run_temporal_downstream import idle_gpus
from tools.stage1_progress import Stage1JobProgress
from tools.summarize_training_logs import parse_log

LABELS = {
    "M2": "Encoder＋LSTM＋Memory（y蒸留）",
    "M1": "Encoder＋Memory（y蒸留）",
    "E1": "Encoder＋LSTM（h蒸留）",
    "E0": "Encoder（z蒸留）",
}
TESTS = (
    "tests/test_stage1_selective_memory_server.py",
    "tests/test_stage1_memory_training_server.py",
    "tests/test_stage1_memory_config_server.py",
    "tests/test_selective_memory_stage1_runner_stdlib.py",
)


def source_digest():
    files = [ROOT / "train.py", Path(__file__).resolve(), *(ROOT / "event_state").rglob("*.py"),
             *(ROOT / "configs").rglob("*.yaml")]
    return digest({str(p.relative_to(ROOT)): sha256_file(p) for p in files})


def plan(a, stage, *, check_inputs=False):
    """Use the same DINO initialization, protected split and 64-window budget as common Stage 1."""
    if stage not in ("smoke", "full") or min(a.steps, a.smoke_steps) < 2:
        raise ValueError("Specify smoke or full with at least two updates")
    directory = a.output_root / stage
    steps = a.smoke_steps if stage == "smoke" else a.steps
    base = argparse.Namespace(**vars(a))
    base.phase, base.stage, base.seed = "baseline", stage, 0
    base.gpus, base.output_root = ",".join(a.gpus), directory
    template = common_plan(base, datasets=("m3ed",), check_inputs=check_inputs, allow_existing=True)[0]
    initializer = sha256_file(a.teacher_checkpoint) if check_inputs else None
    jobs = []
    for condition, label in LABELS.items():
        job = deepcopy(template)
        lstm, memory = condition in ("M2", "E1"), condition in ("M2", "M1")
        name = f"m3ed_{condition}_w1"
        output = directory / name
        overrides = {
            "experiment": "selective_memory" if memory else "h_distill_lstm" if lstm else "gep_baseline",
            "model": "four_stage_lstm" if lstm else "no_memory",
            "experiment.name": condition, "hydra.run.dir": output,
            "dataset.sequence_length": 32, "training.batch_size": 2,
            "training.sampling.random_batch_size": 1, "training.sampling.stream_batch_size": 1,
            "training.max_steps": steps, "scheduler.warmup_steps": min(9 if stage == "smoke" else 999, steps - 1),
            "training.checkpoint_every": steps if stage == "smoke" else min(9999, steps),
        }
        if lstm:
            overrides.update({"model.temporal.after_blocks": "[12]", "model.temporal.residual_skip": True})
        for key, value in overrides.items():
            _override(job["command"], key, value)
        job.update(name=name, condition=condition, label=label, stage=stage, steps=steps,
                   lstm=lstm, memory=memory, effective_clips=2, planned_frames=64 * steps,
                   initializer=str(a.teacher_checkpoint), initializer_sha256=initializer,
                   checkpoint=str(output / "checkpoints" / f"step_{steps:08d}.pt"))
        jobs.append(job)
    return jobs


def smoke_health(job, log):
    records = parse_log(Path(log))["train"]
    if [record.step for record in records] != list(range(1, job["steps"] + 1)):
        raise ValueError("Expected a complete smoke log for every successful optimizer update")
    positive = ["grad_norm/event_encoder", "grad_norm/z_projector" if job["condition"] == "E0"
                else "grad_norm/h_projector"]
    if job["lstm"]:
        positive += ["grad_norm/temporal", "grad_norm/lstm"]
    if job["memory"]:
        positive += ["grad_norm/selective_memory", "memory_supervised_fraction", "memory_read_bce",
                     "memory_write_bce", "y_distill_loss"]
    for record in records:
        if "loss" not in record.values or not all(math.isfinite(v) for v in record.values.values()):
            raise ValueError("Missing loss or nonfinite smoke metrics")
    for key in positive:
        if any(key not in row.values for row in records) or not any(row.values[key] > 0 for row in records):
            raise ValueError(f"{job['condition']} smoke did not exercise {key}")
    return dict(log=str(log), log_sha256=sha256_file(log), active_metrics=positive)


def last_update(job, log):
    """Use each arm's active readout. Compare the feature loss separately from gate BCE."""
    records = parse_log(Path(log))["train"]
    if not records or records[-1].step != job["steps"]:
        raise ValueError("Missing final train record")
    values = records[-1].values
    branch = {"E0": "z", "E1": "h"}.get(job["condition"], "y")
    keys = ["loss", f"{branch}_distill_loss", f"{branch}_projected_cosine", "grad_norm/event_encoder"]
    if job["lstm"]:
        keys += ["skip_alpha", "grad_norm/lstm"]
    if job["memory"]:
        keys += ["memory_read", "memory_write", "memory_past_weight", "memory_read_bce",
                 "memory_write_bce", "memory_supervised_fraction", "grad_norm/selective_memory"]
    if any(key not in values or not math.isfinite(values[key]) for key in keys):
        raise ValueError(f"{job['condition']} final train metrics missing or nonfinite")
    return {key: values[key] for key in keys}


def command_for_run(job):
    """An interrupted full run may only continue one of its own checkpoints."""
    command = job["command"].copy()
    final = Path(job["checkpoint"])
    checkpoints = sorted(final.parent.glob("step_*.pt"))
    if checkpoints:
        last = checkpoints[-1]
        if job["stage"] != "full" or last.name >= final.name:
            raise FileExistsError(f"Unverified final checkpoint preserved at {last}")
        _override(command, "training.resume", last)
        sequences = json.dumps(job["protocol"]["splits"]["train"], separators=(",", ":"))
        _override(command, "pretraining_history", "[{sequences:" + sequences + "}]")
    return command


def verify(job, command, log):
    from event_state.training import load_checkpoint_config_metadata
    metadata = load_checkpoint_config_metadata(job["checkpoint"])
    _, expected = compose_job(dict(job, command=command))
    if metadata.config != expected or metadata.global_step != job["steps"]:
        raise ValueError(f"{job['condition']} checkpoint differs from planned config or budget")
    summary = read(Path(job["checkpoint"]).parent.parent / "training_summary.json")
    verify_training_budget(job, summary)
    result = dict(condition=job["condition"], label=job["label"], checkpoint=job["checkpoint"],
                  checkpoint_sha256=sha256_file(job["checkpoint"]), training_summary=summary,
                  resume=expected["training"]["resume"], log=str(log), last_update=last_update(job, log))
    if job["stage"] == "smoke":
        result["smoke_health"] = smoke_health(job, log)
    return result


def worker(a):
    root, gpu = a.output_root, os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if a.lock_fd is None or not os.path.samestat(os.fstat(a.lock_fd), (root / ".lock").stat()):
        raise ValueError("Worker requires its launcher's run lock")
    if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
        raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    if source_digest() != read(root / "study.json")["source_sha256"]:
        raise ValueError("Training code changed after preflight")
    job = next(item for item in read(root / a.stage / "plan.json") if item["name"] == a.worker)
    if (sha256_file(job["statistics"]) != job["statistics_sha256"]
            or sha256_file(job["initializer"]) != job["initializer_sha256"]):
        raise ValueError("Normalization or DINO initialization changed after preflight")
    command = command_for_run(job)
    log = a.worker_result.with_name(job["name"] + ".train.log")
    title = f"{job['stage']} {job['condition']} {job['label']}"
    print(f"{title} | log={log}", flush=True)
    with log.open("x") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                pass_fds=(a.lock_fd,))
        progress = Stage1JobProgress()
        while proc.poll() is None:
            line = progress.status(log, job["steps"], time.monotonic())
            if line:
                print(f"{title} | {line}", flush=True)
            time.sleep(2)
    if proc.returncode:
        raise RuntimeError(f"{title} training failed, see {log}")
    result = verify(job, command, log)
    save(Path(job["checkpoint"]).parent.parent / "verified.json", result)
    save(a.worker_result, result)


def run_stage(a, jobs, lock):
    stage = jobs[0]["stage"]
    root = a.output_root / stage
    path = root / "plan.json"
    if path.is_file():
        if read(path) != jobs:
            raise ValueError(f"Different plan at {root}. Choose a new --output-root")
    else:
        root.mkdir()
        save(path, jobs)
    # A changed checkpoint or diagnostic must invalidate an earlier success marker.
    marker = root / "_SUCCESS"
    marker.unlink(missing_ok=True)
    pending, results = [], {}
    for job in jobs:
        checkpoint = Path(job["checkpoint"])
        receipt = checkpoint.parent.parent / "verified.json"
        if receipt.is_file():
            value = read(receipt)
            if (value["checkpoint"] != str(checkpoint) or value["checkpoint_sha256"] != sha256_file(checkpoint)
                    or value["training_summary"] != read(receipt.parent / "training_summary.json")
                    or (stage == "smoke" and value["smoke_health"] != smoke_health(job, value["log"]))
                    or value["last_update"] != last_update(job, value["log"])):
                raise ValueError(f"Changed artifacts at {receipt.parent}")
            verify_training_budget(job, value["training_summary"])
            results[job["name"]] = value
            print(f"{stage} {job['condition']} {job['label']} | 検証済みの学習結果を再利用", flush=True)
        else:
            command_for_run(job)
            pending.append(dict(job, kind="stage1", remaining_cache_bytes=0))

    def command(job, status, result):
        return [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job["name"],
                "--output-root", str(a.output_root), "--stage", stage, "--lock-fd", str(lock.fileno()),
                "--worker-result", str(result)]

    if pending:
        print(f"{stage} | 最大{min(len(pending), len(a.gpus))} GPU並列、各学習の実測速度から終了見込みを更新"
              "（待機・事前検証・最終確認を除く）", flush=True)
        results.update(run_parallel(pending, a.gpus, scratch=root, worker_command=command,
                                    state_dir=root / "logs" / ("dispatch-" + uuid4().hex),
                                    idle_devices=idle_placement_gpus, lock_fd=lock.fileno()))
    if set(results) != {job["name"] for job in jobs}:
        raise RuntimeError(f"Incomplete {stage} results")
    save(root / "summary.json", results)
    marker.write_text("All four Stage 1 checkpoints verified.\n")
    print(f"Completed {stage} | {root / 'summary.json'}", flush=True)


def execute(a, stages):
    from event_state.training.factory import validate_config
    root = a.output_root
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(source_sha256=source_digest(), smoke=stages[0])
        if (root / "study.json").exists():
            if read(root / "study.json") != identity:
                raise ValueError(f"Preserving changed source or study at {root}. Choose a new --output-root")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise FileExistsError(f"Unrecognized output at {root}. Choose a new --output-root")
        else:
            save(root / "study.json", identity)
        for jobs in stages:
            for job in jobs:
                if not job["statistics_sha256"] or not job["initializer_sha256"]:
                    raise ValueError("Cannot execute preview jobs")
                validate_config(compose_job(job)[0])
        os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                          PYTHONUNBUFFERED="1")
        print("Stage 1 | CPU事前検証", flush=True)
        _run([sys.executable, "-m", "pytest", "-q", *TESTS], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        for jobs in stages:
            run_stage(a, jobs, lock)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    for flag in ("plan", "execute", "follow"):
        mode.add_argument("--" + flag, action="store_true")
    p.add_argument("--gpus", type=parse_gpus, default="0,1,2")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=99)
    p.add_argument("--steps", type=int, default=99999)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs/stage1_selective_memory_20261214")
    p.add_argument("--statistics-dir", type=Path, default=ROOT / "outputs/stage1_joined_baseline_full_20261107")
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--teacher-checkpoint", type=Path, default=Path(
        "/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"))
    for key, kind in (("worker", str), ("stage", str), ("worker-result", Path), ("lock-fd", int)):
        p.add_argument("--" + key, type=kind, help=argparse.SUPPRESS)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    a = parser().parse_args(argv)
    for key in ("output_root", "statistics_dir", "data_root", "teacher_checkpoint"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    if a.worker:
        return worker(a)
    if a.follow:
        # launch_and_follow changes cwd to the project. Pass resolved paths to the child.
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--execute",
                   "--gpus", ",".join(a.gpus), "--steps", str(a.steps), "--smoke-steps", str(a.smoke_steps),
                   "--num-workers", str(a.num_workers), "--output-root", str(a.output_root),
                   "--statistics-dir", str(a.statistics_dir), "--data-root", str(a.data_root),
                   "--teacher-checkpoint", str(a.teacher_checkpoint)]
        if a.smoke_only:
            command.append("--smoke-only")
        return launch_and_follow(command, Path(str(a.output_root) + ".log"))
    stages = [plan(a, stage, check_inputs=a.execute)
              for stage in (("smoke",) if a.smoke_only else ("smoke", "full"))]
    if a.execute:
        execute(a, stages)
        return
    print("計画のみ | M3ED共通train3 | seed 0 | T32 Random 1 + Stream 1 | DINOv3初期化 | 入力未検証")
    for jobs in stages:
        for job in jobs:
            print(f"{job['stage']} {job['condition']} {job['label']} | {job['steps']:,}更新"
                  f" | {job['planned_frames']:,}窓（更新スキップを除く） | {job['checkpoint']}")


if __name__ == "__main__":
    raise SystemExit(main())
