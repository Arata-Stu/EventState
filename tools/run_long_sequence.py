#!/usr/bin/env python3
"""Matched T32/T512 Stage 1 continuation, frozen Semantic z/h and history resets."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import math
import os
from pathlib import Path
import re
import subprocess
import statistics
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.encoder_only_semantic_progress import last_line
from tools.long_sequence_protocol import (
    ARMS, PROFILES, SOURCE, STAMP, STREAM_POLICY, STUDY, checked_artifact,
    compare_training, label, read, save, sha256_file, verify_plan_files,
)
from tools.placement_gpu import idle_placement_gpus
from tools.progress_eta import tqdm_remaining_seconds
from tools.run_memory_ablation import _run

JST = timezone(timedelta(hours=9))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "watch", "status", "preflight", "plan"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--tag", default=STAMP)
    p.add_argument("--steps", type=int, default=625)
    p.add_argument("--smoke-steps", type=int, default=3)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--source-root", type=Path, default=ROOT / "outputs/stage1_sequence_length_full_20261208")
    p.add_argument("--probe-root", type=Path, default=ROOT / "outputs/sequence_memory_probe_20261209_streamfix")
    return p


def configure(a):
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.tag)
            or min(a.steps, a.smoke_steps) < 2 or not 1 <= a.interval <= 60):
        raise ValueError("Use a safe tag, >=2 updates per phase, and interval in [1,60]")
    for key in ("data_root", "source_root", "probe_root"):
        setattr(a, key, getattr(a, key).expanduser().resolve())
    a.output = ROOT / f"outputs/long_sequence_{a.tag}"
    return a


def build_plan(a):
    from tools import probe_sequence_memory as probe
    from tools.sequence_memory_protocol import checked_trial, verify_plan_files as verify_probe
    settings = probe.configure(probe.parser().parse_args([]))
    settings.data_root, settings.source_root = a.data_root, a.source_root
    base = probe.build_plan(settings)
    probe_plan_path = a.probe_root / "plan.json"
    measured = read(probe_plan_path)
    if (not (a.probe_root / "_SUCCESS").is_file()
            or read(a.probe_root / "status.json").get("phase") != "complete"):
        raise ValueError("Require the completed, verified VRAM exploration first")
    verify_probe(measured)
    if any(measured.get(key) != base.get(key) for key in ("source", "paths", "split", "data_snapshots")):
        raise ValueError("VRAM probe used another source or input pool")
    probe_summary_path = a.probe_root / "summary.json"
    summary = read(probe_summary_path)
    trials = summary["profiles"]["checkpoint_separate"]["trials"]
    fits = [r for r in trials if r["sequence_length"] == 512 and r["status"] == "ok"]
    if len(fits) != 1:
        raise ValueError("The selected T512/checkpoint/separate recipe has no unique successful resource trial")
    fit = fits[0]
    trial_plan = Path(fit.get("reused_from_plan", probe_plan_path))
    artifact = Path(fit["artifact"])
    recorded = checked_trial(artifact, trial_plan, "checkpoint_separate", 512)
    if (recorded["source_checkpoint_sha256"] != base["source"]["checkpoint_sha256"]
            or not recorded["activation_checkpointing"]["enabled"]
            or recorded.get("execution_batching") != "separate"):
        raise ValueError("Measured T512 execution differs from the planned full-clip recipe")
    durations = [step["wall_seconds"] for step in recorded.get("steps", [])
                 if step.get("successful_update") and isinstance(step.get("wall_seconds"),(int,float))
                 and math.isfinite(step["wall_seconds"]) and step["wall_seconds"] > 0]
    assets = dict(base["assets"])
    for path in (probe_plan_path, trial_plan, probe_summary_path, a.probe_root / "_SUCCESS",
                 artifact / "_SUCCESS", artifact / "manifest.json", artifact / "result.json"):
        assets[str(path)] = sha256_file(path)
    implementation = {}
    for filename in (
        "tools/run_long_sequence.py", "tools/train_long_sequence.py", "tools/run_long_sequence_semantic.py",
        "tools/long_sequence_protocol.py", "event_state/training/long_sequence.py", "tools/placement_gpu.py",
        "tools/common_depth_parallel.py", "tools/run_memory_ablation.py", "tools/run_memory_ablation_semantic.py",
        "tools/run_common_m3ed_semantic.py", "tools/evaluate_b3_skip_history.py",
        "event_state/dense/common_features.py", "event_state/segmentation/head.py",
        "tests/test_long_sequence_server.py", "tests/test_long_sequence_stdlib.py", "tests/test_long_sequence_semantic_stdlib.py",
    ):
        path = ROOT / filename
        implementation[str(path)] = sha256_file(path)
    assets.update(implementation)
    plan = dict(study=STUDY, version=1, project_root=str(ROOT), data_root=str(a.data_root),
        source=base["source"], paths=base["paths"], split=base["split"],
        source_probe=dict(plan=str(probe_plan_path), summary=str(probe_summary_path),
                          trial=str(artifact), trial_plan=str(trial_plan), sequence_length=512),
        training=dict(steps=a.steps, smoke_steps=a.smoke_steps, frames_per_update=1024, seed=0, precision="fp16",
            scaler_init_scale=128.0, scaler_growth_interval=1000000000, warmup_fraction=.01,
            encoder_execution="whole clip; detach only in temporal module", batching="separate",
            activation_checkpointing=True, objective="basic cached RGB h distillation; no mask/Cross/z loss",
            initialization="strict model-only shared T32 source; fresh optimizer/scaler/RNG/state for each phase",
            finite_policy="fail on any nonfinite forward/gradient or skipped optimizer update",
            selection="fixed final update; no task validation selection"),
        arms=ARMS, measurement=dict(seed=0, precision="fp16"), profiles=PROFILES, stream_policy=STREAM_POLICY,
        assets=assets, implementation=implementation, data_snapshots=base["data_snapshots"],
        timing_proxy=dict(full512_seconds_per_update=statistics.median(durations) if durations else None,
            source="successful T512 VRAM-probe updates; reference only, replaced by current training measurements"),
        comparison="primary T512 detach32 vs full512: same inputs/updates; T32 also changes clip grouping/random resets")
    verify_plan_files(plan)
    return plan


def completed_training(output, plan_path, phase, condition):
    found = []
    for run in sorted((output / phase / condition).glob("attempt-*")):
        if (run / "_SUCCESS").is_file():
            checked_artifact(run, plan_path, phase, condition)
            found.append(run)
    if len(found) > 1:
        raise ValueError(f"Ambiguous completed training artifacts: {phase}/{condition}")
    return found[0] if found else None


def snapshot(output, now=None):
    now = time.time() if now is None else now
    output = Path(output)
    if not (output / "status.json").is_file():
        return ["長系列学習：起動前照合／計測待ち"], False
    state = read(output / "status.json")
    phase = state["phase"]
    lines = [f"長系列学習：{phase}、並列上限{state.get('gpu_slots',3)} GPU"]
    if phase in ("complete", "failed", "smoke_complete"):
        return lines + [str(output)], True
    if phase == "semantic":
        directories = sorted((output / "semantic/logs").glob("dispatch-*"), key=lambda p:p.stat().st_mtime)
        dispatch = directories[-1] if directories else None
        done = sum((output / "semantic" / f"m3ed_{c}_{f}/verified.json").is_file() for c in ARMS for f in ("z","h"))
        lines.append(f"  Semantic完了 {done}/6 heads（hは同じheadで履歴リセット評価まで）")
        if dispatch:
            for status in sorted(dispatch.glob("*.status.json")):
                worker = read(status)
                tail = last_line(status.with_name(status.name.replace(".status.json", ".log")))
                detail = worker.get("phase", "実行中")
                seconds = tqdm_remaining_seconds(tail)
                if seconds is not None:
                    finish = datetime.fromtimestamp(now+seconds,JST)
                    detail += f" | 表示中区間のみ残り約{seconds/3600:.2f}時間、{finish:%m/%d %H:%M} JST見込み"
                name = status.name.removesuffix('.status.json')
                labels = {f"m3ed_{c}_{f}":label(c,f) for c in ARMS for f in ("z","h")}
                lines.append(f"  {name} {labels.get(name,'')} | {detail}")
        lines.append("  Semantic全体終了時刻は計測待ち。GPU/容量待ち、後続区間は表示中区間のETAに含まない。")
        return lines, False
    for condition, filename in state.get("worker_statuses", {}).items():
        if not Path(filename).is_file():
            lines.append(f"  {condition} {label(condition)} | GPU待ち／起動準備")
            continue
        worker = read(filename)
        detail = worker.get("phase", "実行中")
        remaining = worker.get("remaining_seconds")
        if isinstance(remaining, (int,float)) and math.isfinite(remaining) and remaining >= 0:
            finish = datetime.fromtimestamp(now+remaining,JST)
            detail += f" | 現条件の現工程残り約{remaining/3600:.2f}時間、{finish:%m/%d %H:%M} JST見込み（今回の実測）"
        lines.append(f"  {condition} {label(condition)} | {detail}")
    lines.append("  全体終了時刻は未確定：後続の本学習／Semanticは未計測。GPU待ち・保存/最終照合は別。")
    return lines, False


def dispatch(a, plan, phase, lock_fd):
    plan_path = a.output / "plan.json"
    results, jobs = {}, []
    for condition in ARMS:
        run = completed_training(a.output, plan_path, phase, condition)
        if run is not None:
            results[condition] = dict(artifact=str(run), phase=phase, condition=condition, status="complete")
            print(f"[{condition}] {label(condition)} | verified existing {phase}", flush=True)
        else:
            run = a.output / phase / condition / ("attempt-"+uuid4().hex)
            jobs.append(dict(name=condition, condition=condition, run=run, phase=phase,
                             label=condition+" "+label(condition), kind="stage1", remaining_cache_bytes=0))
    if jobs:
        directory = a.output / "logs" / (phase+"-"+uuid4().hex)
        save(a.output / "status.json", dict(phase=phase, pid=os.getpid(), gpu_slots=len(a.gpus),
            dispatch=str(directory), worker_statuses={j["condition"]:str(directory/(j["name"]+".status.json")) for j in jobs}))
        notice = 0.
        def pulse(seconds):
            nonlocal notice
            if time.monotonic() >= notice:
                print(datetime.now(JST).strftime("%m/%d %H:%M JST ")+"\n".join(snapshot(a.output)[0]), flush=True)
                notice = time.monotonic()+a.interval
            time.sleep(seconds)
        def command(job, status, result):
            return [sys.executable,"-u",str(ROOT/"tools/train_long_sequence.py"),"--plan",str(plan_path),
                "--condition",job["condition"],"--phase",phase,"--output",str(job["run"]),
                "--worker-status",str(status),"--worker-result",str(result),"--device","cuda:0"]
        def finished(condition, result):
            job = next(j for j in jobs if j["condition"]==condition)
            checked_artifact(job["run"],plan_path,phase,condition)
            if any(result.get(k)!=v for k,v in dict(artifact=str(job["run"]),phase=phase,condition=condition,status="complete").items()):
                raise ValueError("Worker returned another long-sequence artifact")
            results[condition]=result
        try:
            run_parallel(jobs,a.gpus,scratch=a.output,state_dir=directory,worker_command=command,
                         lock_fd=lock_fd,idle_devices=idle_placement_gpus,on_complete=finished,sleep=pulse)
        except BaseException:
            for path in sorted(directory.glob("*.log")):
                with path.open("rb") as stream:
                    stream.seek(max(0,path.stat().st_size-20000))
                    print(f"Worker log: {path}\n"+"\n".join(stream.read().decode(errors="replace").splitlines()[-45:]),flush=True)
            raise
    reports={condition:read(Path(row["artifact"])/"training_summary.json") for condition,row in results.items()}
    comparison=compare_training(reports,plan,phase)
    verify_plan_files(plan)
    phase_root=a.output/phase
    save(phase_root/"summary.json",dict(study=STUDY,phase=phase,plan_sha256=sha256_file(plan_path),
        results=results,budget_comparison=comparison))
    (phase_root/"_SUCCESS").write_text("All three matched-budget training conditions verified.\n")
    return results


def semantic_command(a, mode):
    return [sys.executable,"-u",str(ROOT/"tools/run_long_sequence_semantic.py"),"--stage1-root",str(a.output/"full"),
        "--output",str(a.output/"semantic"),"--data",str(a.data_root),"--gpus",",".join(a.gpus),
        "--statistics",str(a.source_root/"m3ed_common.json"),"--steps",str(a.steps),"--"+mode]


def execute(a, plan):
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/".lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=a.output/"plan.json"
        if path.is_file():
            if read(path)!=plan:
                raise ValueError("Preserving a different plan; choose a new --tag")
        elif any(p.name!=".lock" for p in a.output.iterdir()):
            raise FileExistsError("Preserving unidentified output; choose a new --tag")
        else:
            save(path,plan)
        (a.output/"_SUCCESS").unlink(missing_ok=True)
        save(a.output/"status.json",dict(phase="preflight",pid=os.getpid(),gpu_slots=len(a.gpus)))
        monitor=None
        try:
            subprocess.run([sys.executable,"-m","pytest","-q","tests/test_long_sequence_server.py",
                "tests/test_sequence_memory_checkpoint_server.py","tests/test_long_sequence_stdlib.py",
                "tests/test_long_sequence_semantic_stdlib.py"],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=""),check=True)
            dispatch(a,plan,"smoke",lock.fileno())
            if a.smoke_only:
                save(a.output/"status.json",dict(phase="smoke_complete",pid=os.getpid(),gpu_slots=len(a.gpus)))
                print("Smoke completed; no full training or Semantic launched.",flush=True)
                return 0
            measured = plan.get("timing_proxy",{}).get("full512_seconds_per_update")
            if measured:
                seconds = measured*a.steps
                finish = datetime.now(JST)+timedelta(seconds=seconds)
                print(f"[E1_b12_skip_long512] {label('E1_b12_skip_long512')} | "
                      f"本学習参考値 約{seconds/3600:.2f}時間、{finish:%m/%d %H:%M} JST見込み "
                      "（T512 probe成功更新の実測。1条件の学習のみ、今回実測で更新。GPU待ち・他条件・Semanticは別）",flush=True)
            dispatch(a,plan,"full",lock.fileno())
            save(a.output/"status.json",dict(phase="semantic",pid=os.getpid(),gpu_slots=len(a.gpus)))
            _run(semantic_command(a,"preflight"))
            monitor=subprocess.Popen([sys.executable,"-u","-m","tools.run_long_sequence","--watch", "--tag",a.tag,
                "--gpus",",".join(a.gpus),"--interval",str(a.interval)],cwd=ROOT)
            _run(semantic_command(a,"execute"))
            if not (a.output/"semantic/_SUCCESS").is_file():
                raise RuntimeError("Semantic/history readouts lack verified completion")
            verify_plan_files(plan)
            report=read(a.output/"semantic/summary.json")
            save(a.output/"summary.json",dict(study=STUDY,plan_sha256=sha256_file(path),
                training=read(a.output/"full/summary.json"),semantic=report))
            save(a.output/"status.json",dict(phase="complete",pid=os.getpid(),gpu_slots=len(a.gpus),finished_at=time.time()))
            (a.output/"_SUCCESS").write_text("Smoke/full and all frozen z/h Semantic/reset comparisons verified.\n")
            print(f"Completed matched long-sequence study: {a.output}/summary.json",flush=True)
            return 0
        except BaseException as error:
            save(a.output/"status.json",dict(phase="failed",pid=os.getpid(),gpu_slots=len(a.gpus),error=str(error)))
            raise
        finally:
            if monitor:
                monitor.terminate()
                try: monitor.wait(timeout=5)
                except subprocess.TimeoutExpired: monitor.kill();monitor.wait()


def main(argv=None):
    a=configure(parser().parse_args(argv))
    if a.follow:
        args=list(sys.argv[1:] if argv is None else argv);args.remove("--follow")
        return launch_and_follow([sys.executable,"-u","-m","tools.run_long_sequence","--execute",*args],
                                 ROOT/f"outputs/long_sequence_{a.tag}.log")
    if a.status or a.watch:
        while True:
            lines,done=snapshot(a.output)
            print(datetime.now(JST).strftime("%m/%d %H:%M JST ")+"\n".join(lines),flush=True)
            if done or not a.watch:return 0
            time.sleep(a.interval)
    if a.plan or not (a.execute or a.preflight):
        print(f"M3ED train3 seed0; {a.steps} successful updates/arm ×1024windows = {a.steps*1024:,} windows/arm.")
        for c in ARMS:print(c,label(c))
        print("R1+S1 separate + ViT checkpoint; primary same-input T512 detach32/full comparison.")
        print(f"smoke {a.smoke_steps} → fresh-source full → six z/h Semantic heads + three same-head resets.")
        print(f"Read-only plan; server execution required: {a.output}")
        return 0
    plan=build_plan(a)
    if a.preflight:
        print("Source, completed VRAM trial and input identities verified; no training launched.")
        return 0
    return execute(a,plan)


if __name__=="__main__":
    raise SystemExit(main())
