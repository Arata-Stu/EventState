#!/usr/bin/env python3
"""Smoke, matched continuation training, then z/h Semantic and reset controls."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus
from tools.memory_ablation_conditions import (
    CONDITIONS, DEFAULT_DATASETS, DEFAULT_SOURCE_ROOT, DEFAULT_STEPS, DEFAULT_SMOKE_STEPS,
    STAMP, label, loss_recipe, mask_recipe,
)
from tools.memory_ablation_progress import snapshot, JST


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "watch", "status", "preflight"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--datasets", nargs="+", choices=("m3ed", "dsec"), default=DEFAULT_DATASETS)
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--tag", default=STAMP)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--smoke-steps", type=int, default=DEFAULT_SMOKE_STEPS)
    p.add_argument("--cross-weight", type=float, default=4.)
    p.add_argument("--mask-probability", type=float, default=.5)
    p.add_argument("--mask-fraction", type=float, default=.25)
    p.add_argument("--mask-suffix-windows", type=int, default=4)
    p.add_argument("--mask-recovery-windows", type=int, default=1)
    p.add_argument("--source-root", type=Path, default=ROOT / DEFAULT_SOURCE_ROOT)
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--statistics-dir", type=Path, default=ROOT / "outputs/stage1_joined_baseline_full_20261107")
    p.add_argument("--teacher-checkpoint", type=Path,
                   default=Path("/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"))
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--interval", type=int, default=60)
    return p


def configuration(a):
    if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.tag) is None
            or min(a.steps, a.smoke_steps) < 2 or a.num_workers < 0
            or not 1 <= a.interval <= 60 or len(set(a.datasets)) != len(a.datasets)):
        raise ValueError("Invalid tag, datasets, step count, workers or monitoring interval")
    mask = mask_recipe(CONDITIONS[1], probability=a.mask_probability, patch_fraction=a.mask_fraction,
                       suffix_windows=a.mask_suffix_windows, recovery_windows=a.mask_recovery_windows)
    loss_recipe(CONDITIONS[2], a.cross_weight)
    if any((8 if ds == "dsec" else 16) - mask["suffix_windows"] - mask["recovery_windows"] < mask["min_prefix_windows"]
           for ds in a.datasets):
        raise ValueError("Observation prefix, suffix and recovery do not fit the clip length")
    output = ROOT / "outputs"
    return dict(study="memory_ablation", tag=a.tag, datasets=list(a.datasets), conditions=list(CONDITIONS),
                steps=a.steps, smoke_steps=a.smoke_steps, cross_weight=a.cross_weight,
                mask_parameters={k: v for k, v in mask.items() if k != "enabled"},
                source_root=str(a.source_root.resolve()), data_root=str(a.data_root.resolve()),
                statistics_dir=str(a.statistics_dir.resolve()), teacher_checkpoint=str(a.teacher_checkpoint.resolve()),
                num_workers=a.num_workers, initialization="model_weights_only_fresh_optimizer_scheduler_state",
                root=str(output / f"memory_ablation_{a.tag}"),
                smoke_root=str(output / f"stage1_memory_ablation_smoke_{a.tag}"),
                stage1_root=str(output / f"stage1_memory_ablation_full_{a.tag}"),
                semantic_root=str(output / f"stage2_memory_ablation_semantic_{a.tag}"),
                scratch=str(a.data_root.resolve() / f"downstream_scratch/stage2_memory_ablation_semantic_{a.tag}"))


def stage1_command(a, cfg, stage, *, mode="execute"):
    command = [sys.executable, "-u", str(ROOT / "tools/run_memory_ablation_stage1.py"),
               "--stage", stage, "--datasets", *a.datasets, "--gpus", ",".join(a.gpus),
               "--output-root", cfg["smoke_root" if stage == "smoke" else "stage1_root"],
               "--source-root", cfg["source_root"], "--data-root", cfg["data_root"],
               "--statistics-dir", cfg["statistics_dir"], "--teacher-checkpoint", cfg["teacher_checkpoint"],
               "--steps", str(a.steps), "--smoke-steps", str(a.smoke_steps),
               "--cross-weight", str(a.cross_weight), "--num-workers", str(a.num_workers),
               "--mask-probability", str(a.mask_probability), "--mask-fraction", str(a.mask_fraction),
               "--mask-suffix-windows", str(a.mask_suffix_windows),
               "--mask-recovery-windows", str(a.mask_recovery_windows)]
    if mode:
        command.append("--" + mode)
    return command


def semantic_command(a, cfg, *, mode="execute"):
    result = [sys.executable, "-u", str(ROOT / "tools/run_memory_ablation_semantic.py"),
              "--stage1-root", cfg["stage1_root"], "--output", cfg["semantic_root"],
              "--scratch", cfg["scratch"], "--data", cfg["data_root"],
              "--statistics", str(Path(cfg["statistics_dir"]) / "m3ed_common.json"),
              "--datasets", *a.datasets, "--gpus", ",".join(a.gpus), "--steps", str(a.steps),
              "--cross-weight", str(a.cross_weight)]
    if mode:
        result.append("--" + mode)
    return result


def _save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _run(command, *, env=None):
    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    old = {}

    def forward(signum, frame):
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            old[signum] = signal.signal(signum, forward)
        code = child.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    finally:
        if child.poll() is None:
            forward(signal.SIGTERM, None)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for signum, handler in old.items():
            signal.signal(signum, handler)


def execute(a, cfg):
    if not (ROOT / "env/bin/python").is_file():
        raise FileNotFoundError("Run on sig-gpu5 with the existing env/bin/python virtual environment")
    root = Path(cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This mask/Cross pipeline is already running; use --watch") from None
        path = root / "pipeline.json"
        if path.is_file() and json.loads(path.read_text()) != cfg:
            raise ValueError(f"Preserving a different study configuration at {root}; choose --tag for a new run")
        _save(path, cfg)
        (root / "_SUCCESS").unlink(missing_ok=True)
        _save(root / "status.json", dict(phase="preflight", pid=os.getpid(), started_at=time.time()))
        _run(stage1_command(a, cfg, "smoke", mode="preflight"))
        _run([sys.executable, "-m", "pytest", "-q", "tests/test_observation_mask_server.py",
              "tests/test_memory_warm_start_server.py", "tests/test_relation_loss.py",
              "tests/test_encoder_only_features_server.py", "tests/test_encoder_only_semantic_provenance_server.py"],
             env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        monitor = subprocess.Popen([sys.executable, "-u", "-m", "tools.memory_ablation_progress",
            "--root", cfg["root"], "--gpus", ",".join(a.gpus), "--datasets", *a.datasets,
            "--steps", str(a.steps), "--smoke-steps", str(a.smoke_steps),
            "--watch", "--interval", str(a.interval), "--parent-pid", str(os.getpid())], cwd=ROOT)
        try:
            for phase in ("smoke", "full"):
                _save(root / "status.json", dict(phase=phase, pid=os.getpid(), started_at=time.time()))
                _run(stage1_command(a, cfg, phase))
                stage_root = Path(cfg["smoke_root" if phase == "smoke" else "stage1_root"])
                if not (stage_root / "_SUCCESS").is_file():
                    raise RuntimeError(f"Stage 1 {phase} finished without its verified success marker")
                if a.smoke_only:
                    _save(root / "status.json", dict(phase="smoke_complete", pid=os.getpid(), finished_at=time.time()))
                    print(f"Smoke complete. Full training not requested: {stage_root}", flush=True)
                    return 0
            _save(root / "status.json", dict(phase="semantic", pid=os.getpid(), started_at=time.time()))
            _run(semantic_command(a, cfg, mode="preflight"))
            _run(semantic_command(a, cfg))
            if not (Path(cfg["semantic_root"]) / "_SUCCESS").is_file():
                raise RuntimeError("Semantic/reset evaluation finished without verified success marker")
            _save(root / "status.json", dict(phase="complete", pid=os.getpid(), finished_at=time.time()))
            (root / "_SUCCESS").write_text("All requested smoke, continuation, z/h and history controls verified.\n")
            print(f"Completed mask/Cross study: {cfg['semantic_root']}/summary.json", flush=True)
        except BaseException:
            _save(root / "status.json", dict(phase="failed", pid=os.getpid(), finished_at=time.time()))
            raise
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        cfg = configuration(a)
    except ValueError as exc:
        p.error(str(exc))
    if a.follow:
        forwarded = list(sys.argv[1:] if argv is None else argv)
        forwarded.remove("--follow")
        command = [str(ROOT / "env/bin/python"), "-u", "-m", "tools.run_memory_ablation", "--execute", *forwarded]
        return launch_and_follow(command, ROOT / f"outputs/memory_ablation_{a.tag}.log")
    if a.status or a.watch:
        while True:
            now = time.time()
            lines, done = snapshot(Path(cfg["root"]), len(a.gpus), now,
                                   datasets=a.datasets, steps=a.steps, smoke_steps=a.smoke_steps)
            from datetime import datetime
            print(f"{datetime.fromtimestamp(now, JST):%m/%d %H:%M JST} " + "\n".join(lines), flush=True)
            if done or not a.watch:
                return 0
            time.sleep(a.interval)
    print(f"mask×Cross: {len(a.datasets)} dataset(s), {len(CONDITIONS)} conditions, "
          f"{a.steps:,} additional Stage 1 updates per condition; source step 99,999", flush=True)
    for condition in CONDITIONS:
        print(condition + " " + label(condition), flush=True)
    if a.preflight:
        _run(stage1_command(a, cfg, "smoke", mode="preflight"))
        return 0
    if a.execute:
        return execute(a, cfg)
    print("Read-only plan. Nothing is trained without --execute or --follow.")
    for command in (stage1_command(a, cfg, "smoke"), stage1_command(a, cfg, "full"), semantic_command(a, cfg)):
        print(shlex.join(command))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
