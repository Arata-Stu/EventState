#!/usr/bin/env python3
"""Compare 16/32-window joint RGB distillation with matched input budgets."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus
from tools.run_memory_ablation import _run, _save
from tools.sequence_length_conditions import (
    CONDITIONS, DEFAULT_SOURCE_ROOT, DEFAULT_STEPS, DEFAULT_SMOKE_STEPS, STAMP, label,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "watch", "status", "preflight"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--datasets", nargs="+", choices=("m3ed",), default=("m3ed",))
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--tag", default=STAMP)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--smoke-steps", type=int, default=DEFAULT_SMOKE_STEPS)
    p.add_argument("--source-root", type=Path, default=ROOT / DEFAULT_SOURCE_ROOT)
    p.add_argument("--baseline-smoke-root", type=Path,
                   default=ROOT / "outputs/stage1_memory_ablation_smoke_20261207")
    p.add_argument("--baseline-stage1-root", type=Path,
                   default=ROOT / "outputs/stage1_memory_ablation_full_20261207")
    p.add_argument("--baseline-semantic-root", type=Path,
                   default=ROOT / "outputs/stage2_memory_ablation_semantic_20261207")
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--statistics-dir", type=Path,
                   default=ROOT / "outputs/stage1_joined_baseline_full_20261107")
    p.add_argument("--teacher-checkpoint", type=Path,
                   default=Path("/home/iASL/Arata_repo/models/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"))
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--interval", type=int, default=60)
    return p


def configuration(a):
    if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.tag) is None
            or type(a.steps) is not int or type(a.smoke_steps) is not int
            or min(a.steps, a.smoke_steps) < 2 or a.num_workers < 0
            or not 1 <= a.interval <= 60 or list(a.datasets) != ["m3ed"]):
        raise ValueError("Use M3ED, a safe tag, at least two updates and interval in [1,60]")
    output = ROOT / "outputs"
    result = dict(study="sequence_length", tag=a.tag, datasets=list(a.datasets),
        conditions=list(CONDITIONS), steps=a.steps, smoke_steps=a.smoke_steps,
        frames_per_update=64, mask_enabled=False, cross_weight=0,
        initialization="model_weights_only_fresh_optimizer_scheduler_state",
        root=str(output / f"sequence_length_{a.tag}"),
        smoke_root=str(output / f"stage1_sequence_length_smoke_{a.tag}"),
        stage1_root=str(output / f"stage1_sequence_length_full_{a.tag}"),
        semantic_root=str(output / f"stage2_sequence_length_semantic_{a.tag}"),
        scratch=str(a.data_root.expanduser().resolve() / f"downstream_scratch/stage2_sequence_length_semantic_{a.tag}"),
        num_workers=a.num_workers)
    for key in ("source_root", "baseline_smoke_root", "baseline_stage1_root", "baseline_semantic_root",
                "data_root", "statistics_dir", "teacher_checkpoint"):
        result[key] = str(getattr(a, key).expanduser().resolve())
    return result


def stage1_command(a, cfg, stage, *, mode="execute"):
    if stage not in ("smoke", "full"):
        raise ValueError("Expected smoke or full")
    command = [sys.executable, "-u", str(ROOT / "tools/run_sequence_length_stage1.py"),
        "--stage", stage, "--datasets", "m3ed", "--gpus", ",".join(a.gpus),
        "--output-root", cfg["smoke_root" if stage == "smoke" else "stage1_root"],
        "--steps", str(a.steps), "--smoke-steps", str(a.smoke_steps),
        "--num-workers", str(a.num_workers)]
    for name in ("source_root", "baseline_smoke_root", "baseline_stage1_root", "data_root",
                 "statistics_dir", "teacher_checkpoint"):
        command += ["--" + name.replace("_", "-"), cfg[name]]
    if mode:
        command.append("--" + mode)
    return command


def semantic_command(a, cfg, *, mode="execute"):
    command = [sys.executable, "-u", str(ROOT / "tools/run_sequence_length_semantic.py"),
        "--stage1-root", cfg["stage1_root"], "--output", cfg["semantic_root"],
        "--scratch", cfg["scratch"], "--data", cfg["data_root"],
        "--statistics", str(Path(cfg["statistics_dir"]) / "m3ed_common.json"),
        "--datasets", "m3ed", "--gpus", ",".join(a.gpus), "--steps", str(a.steps),
        "--baseline-semantic-root", cfg["baseline_semantic_root"]]
    if mode:
        command.append("--" + mode)
    return command


def progress_command(a, cfg):
    return [sys.executable, "-u", "-m", "tools.sequence_length_progress", "--root", cfg["root"],
        "--gpus", ",".join(a.gpus), "--watch", "--interval", str(a.interval),
        "--parent-pid", str(os.getpid())]


def execute(a, cfg):
    if not (ROOT / "env/bin/python").is_file():
        raise FileNotFoundError("Run on sig-gpu5 with the existing env/bin/python virtual environment")
    root = Path(cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This sequence-length pipeline is already running; use --watch") from None
        path = root / "pipeline.json"
        if path.is_file() and json.loads(path.read_text()) != cfg:
            raise ValueError(f"Preserving a different study at {root}; choose --tag for a new run")
        _save(path, cfg)
        (root / "_SUCCESS").unlink(missing_ok=True)
        started = time.time()
        monitor = None
        try:
            _save(root / "status.json", dict(phase="preflight", pid=os.getpid(), started_at=started))
            _run(stage1_command(a, cfg, "smoke", mode="preflight"))
            # Numerical recurrent-gradient tests run on the learning server's CPU,
            # before admitting any training worker onto its GPU.
            _run([sys.executable, "-m", "pytest", "-q", "tests/test_sequence_length_server.py",
                  "tests/test_memory_warm_start_server.py", "tests/test_encoder_only_features_server.py",
                  "tests/test_encoder_only_semantic_provenance_server.py"],
                 env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            monitor = subprocess.Popen(progress_command(a, cfg), cwd=ROOT)
            for phase in ("smoke", "full"):
                _save(root / "status.json", dict(phase=phase, pid=os.getpid(), started_at=started))
                _run(stage1_command(a, cfg, phase))
                stage_root = Path(cfg["smoke_root" if phase == "smoke" else "stage1_root"])
                if not (stage_root / "_SUCCESS").is_file():
                    raise RuntimeError(f"Stage 1 {phase} finished without verified completion")
                if a.smoke_only:
                    _save(root / "status.json", dict(phase="smoke_complete", pid=os.getpid(), finished_at=time.time()))
                    print(f"Smoke complete; no full training or Semantic launched: {stage_root}", flush=True)
                    return 0
            _save(root / "status.json", dict(phase="semantic", pid=os.getpid(), started_at=started))
            _run(semantic_command(a, cfg, mode="preflight"))
            _run(semantic_command(a, cfg))
            if not (Path(cfg["semantic_root"]) / "_SUCCESS").is_file():
                raise RuntimeError("Semantic/reset evaluation finished without verified completion")
            _save(root / "status.json", dict(phase="complete", pid=os.getpid(), finished_at=time.time()))
            (root / "_SUCCESS").write_text("All sequence-length smoke/full, z/h and same-head resets verified.\n")
            print(f"Completed sequence-length study: {cfg['semantic_root']}/summary.json", flush=True)
            return 0
        except BaseException:
            _save(root / "status.json", dict(phase="failed", pid=os.getpid(), finished_at=time.time()))
            raise
        finally:
            if monitor is not None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()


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
        command = [str(ROOT / "env/bin/python"), "-u", "-m", "tools.run_sequence_length", "--execute", *forwarded]
        return launch_and_follow(command, ROOT / f"outputs/sequence_length_{a.tag}.log")
    if a.status or a.watch:
        from datetime import datetime
        from tools.sequence_length_progress import JST, snapshot
        while True:
            now = time.time()
            lines, done = snapshot(Path(cfg["root"]), len(a.gpus), now)
            print(f"{datetime.fromtimestamp(now, JST):%m/%d %H:%M JST} " + "\n".join(lines), flush=True)
            if done or not a.watch:
                return 0
            time.sleep(a.interval)
    print("M3ED sequence length: 3 conditions, 64 input windows/update, "
          f"{a.steps:,} additional updates; source step 99,999. Mask/Cross disabled.", flush=True)
    for condition in CONDITIONS:
        print(condition + " " + label(condition), flush=True)
    print("The 16-window control is reused only after artifact verification; "
          "absent control jobs are fitted, inconsistent artifacts stop the run.", flush=True)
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
        sys.exit(130)
