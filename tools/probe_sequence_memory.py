#!/usr/bin/env python3
"""Find measured sequence-length fit/OOM brackets on idle server GPUs.

This performs disposable Stage 1 optimizer updates, not full training or model
selection. No checkpoint or downstream head is replaced or newly trained.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.sequence_memory_protocol import (
    PROFILES, SOURCE, STAMP, STREAM_POLICY, STUDY, TRAIN, VALIDATION, checked_trial,
    compare_input_prefixes, read, save, search_state, sha256_file, verify_plan_files,
)

JST = timezone(timedelta(hours=9))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "watch", "status", "preflight", "plan"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--tag", default=STAMP)
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--min-length", type=int, default=32)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--no-refine", action="store_true")
    p.add_argument("--successful-steps", type=int, default=3)
    p.add_argument("--max-attempts", type=int, default=12)
    p.add_argument("--timeout-minutes", type=float, default=30.)
    p.add_argument("--source-root", type=Path, default=ROOT / "outputs/stage1_sequence_length_full_20261208")
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--reuse-from", type=Path, help="Read completed measurements from the original verified probe; use a new tag")
    return p


def configure(a):
    import math
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.tag)
            or a.min_length < 32 or a.max_length < a.min_length
            or a.min_length % 16 or a.max_length % 16
            or a.successful_steps < 2 or a.max_attempts < a.successful_steps
            or not math.isfinite(a.timeout_minutes) or a.timeout_minutes <= 0
            or not 1 <= a.interval <= 60):
        raise ValueError("Use a safe tag, multiples of16 >=32, >=2 successful updates and positive limits")
    a.source_root, a.data_root = a.source_root.expanduser().resolve(), a.data_root.expanduser().resolve()
    a.output = ROOT / f"outputs/sequence_memory_probe_{a.tag}"
    if a.reuse_from is not None:
        a.reuse_from = a.reuse_from.expanduser().resolve()
        if a.reuse_from == a.output:
            raise ValueError("--reuse-from must preserve the old output; choose a different --tag")
    return a


def build_plan(a):
    """Verify the completed T32 Stage 1 chain; downstream caches are unnecessary."""
    from tools import run_sequence_length_semantic as sources
    from event_state.training import load_checkpoint_config_metadata
    source_args = sources.parser().parse_args([])
    source_args.stage1_root, source_args.data = a.source_root, a.data_root
    source_args.datasets, source_args.conditions = ["m3ed"], [SOURCE]
    source_args = sources.configure(source_args)
    receipt = sources.checked_checkpoints(source_args)["m3ed_" + SOURCE]
    checkpoint = Path(receipt["checkpoint"])
    metadata = load_checkpoint_config_metadata(checkpoint)
    raw = metadata.config
    if metadata.global_step != 10000:
        raise ValueError("Expected the completed additional-10k T32 Stage 1 source")
    paths = dict(prepared_root=str(a.data_root / "m3ed_cache/half_dagr"),
                 teacher_cache_dir=str(a.data_root / "m3ed_cache/dinov3_vits16_640x352"),
                 teacher_checkpoint=str(Path(raw["model"]["event_encoder"]["checkpoint"]).resolve()),
                 statistics=str((a.source_root / "m3ed_common.json").resolve()))
    source_plan = a.source_root / "plan.json"
    rows = read(source_plan)
    planned = next(j for j in rows if j["name"] == "m3ed_" + SOURCE + "_w1")
    stats = read(paths["statistics"])
    if (stats.get("sequences") != list(TRAIN)
            or any(stats.get(k) != raw["dataset"]["normalization_provenance"].get(k)
                   for k in ("protocol_sha256", "normalize_mean", "normalize_std"))
            or sha256_file(paths["statistics"]) != planned["statistics_sha256"]):
        raise ValueError("Source normalization statistics changed")
    source_receipt = Path(receipt["training_metadata"]["stage1_receipt"])
    assets = {str(checkpoint): receipt["backbone_sha256"],
              str(source_plan): receipt["stage1_plan_sha256"],
              str(source_receipt): receipt["training_metadata"]["stage1_receipt_sha256"],
              receipt["initialized_from"]: receipt["initial_checkpoint_sha256"]}
    for filename in (paths["teacher_checkpoint"], paths["statistics"],
                     ROOT / "tools/manifests/m3ed_stage1_common_v1.json"):
        assets[str(filename)] = sha256_file(filename)
    snapshots = {}
    # Metadata is small and byte-hashed. Every consumed event/teacher tensor is
    # separately hashed by the worker; no claim of hashing the full payload pool.
    for directory in (Path(paths["prepared_root"]), Path(paths["teacher_cache_dir"])):
        for sequence in TRAIN:
            path = directory / sequence / "metadata.json"
            stat = path.stat()
            digest = sha256_file(path)
            assets[str(path)] = digest
            snapshots[str(path)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest)
    implementation = {}
    for filename in (
        "tools/probe_sequence_memory.py", "tools/probe_sequence_memory_worker.py",
        "tools/sequence_memory_protocol.py", "tools/sequence_memory_supervisor.py", "tools/sequence_memory_reuse.py",
        "event_state/training/sequence_memory.py", "event_state/training/sequence_memory_probe.py",
        "event_state/training/engine.py", "event_state/training/data.py", "event_state/training/factory.py",
        "event_state/training/checkpoint.py", "event_state/data/m3ed.py",
        "event_state/models/event_state.py", "event_state/models/temporal/stages.py",
        "event_state/models/temporal/lstm.py",
        "tests/test_sequence_memory_checkpoint_server.py", "tests/test_sequence_memory_probe_server.py",
        "tests/test_sequence_memory_supervisor_stdlib.py", "tests/test_sequence_memory_probe_stdlib.py",
        "tests/test_sequence_memory_reuse_stdlib.py",
    ):
        path = ROOT / filename
        implementation[str(path)] = sha256_file(path)
    assets.update(implementation)
    plan = dict(study=STUDY, version=1, project_root=str(ROOT), data_root=str(a.data_root),
        source=dict(condition=SOURCE, checkpoint=str(checkpoint), checkpoint_sha256=receipt["backbone_sha256"],
                    config=raw, global_step=metadata.global_step, receipt=receipt),
        paths=paths, split=dict(train=list(TRAIN), validation=list(VALIDATION)),
        sampling=dict(sequence_lengths_base=32, random_batch_size=1, stream_batch_size=1,
                      gradient_accumulation=1, detach_state_every=None),
        measurement=dict(successful_steps=a.successful_steps, max_attempts=a.max_attempts, precision="fp16", seed=0),
        profiles=PROFILES, stream_policy=STREAM_POLICY, assets=assets, implementation=implementation, data_snapshots=snapshots,
        search=dict(min_length=a.min_length, max_length=a.max_length, resolution=16, refine=not a.no_refine),
        timeout_seconds=a.timeout_minutes * 60,
        purpose="disposable resource measurement; no accuracy comparison or full-training launch",
        input_contract="same native joined R1/S1 samplers at each T; compare consumed tensor-hash prefixes",
        initialization="strict model-only T32 source; fresh optimizer/scaler/state/RNG for every trial")
    if a.reuse_from is not None:
        from tools.sequence_memory_reuse import prepare_reuse
        plan["reuse"] = prepare_reuse(a.reuse_from, plan)
        plan["assets"].update(plan["reuse"]["assets"])
    verify_plan_files(plan)
    return plan


def load_trials(output, plan_path):
    results = {profile: [] for profile in PROFILES}
    for profile in PROFILES:
        for path in sorted((output / "trials" / profile).glob("T*/attempt-*")):
            if not (path / "_SUCCESS").is_file():
                continue  # Preserve a failed or interrupted attempt, retry in a new directory.
            length = int(path.parent.name[1:])
            value = checked_trial(path, plan_path, profile, length)
            value["artifact"] = str(path)
            results[profile].append(value)
    return results


def summarize(plan, results):
    flat = [r for values in results.values() for r in values]
    hardware = {(r.get("gpu_name"), r.get("device_total_bytes")) for r in flat}
    if len(hardware) > 1:
        raise ValueError("Do not combine capacity observations from heterogeneous GPUs")
    return dict(study=STUDY, profiles={name: dict(label=PROFILES[name]["label"],
        **search_state(values, plan["search"]), trials=values) for name, values in results.items()},
        input_comparison=compare_input_prefixes(flat),
        interpretation="largest tested successful length and observed OOM bracket; no full-training or accuracy guarantee")


def snapshot(output, now=None):
    now = time.time() if now is None else now
    status_path = Path(output) / "status.json"
    if not status_path.is_file():
        return ["系列長VRAM探索：起動前照合／計測待ち"], False
    status = read(status_path)
    lines = [f"系列長VRAM探索：{status['phase']}（並列上限{status.get('gpu_slots', 3)} GPU）"]
    summary_path = Path(output) / "summary.json"
    if summary_path.is_file():
        for name, value in read(summary_path)["profiles"].items():
            best = next((r for r in value["trials"] if r["sequence_length"] == value["largest_tested_successful_length"]), None)
            detail = (f" | peak allocated/reserved={best['peak_allocated_bytes']/2**30:.2f}/"
                      f"{best['peak_reserved_bytes']/2**30:.2f} GiB" if best else "")
            lines.append(f"  {name} {value['label']} | 成功最大T={value['largest_tested_successful_length']} "
                         f"OOM最小T={value['smallest_observed_oom_length']} | "
                         + (value["termination"] or f"次T={value['next_length']}") + detail)
    for job, path in status.get("worker_statuses", {}).items():
        if not Path(path).is_file():
            lines.append(f"  {job} | GPU待ち／入力読込中")
            continue
        worker = read(path)
        detail = worker.get("phase", worker.get("state", "実行中"))
        remaining = worker.get("remaining_seconds")
        if isinstance(remaining, (float, int)) and remaining >= 0:
            finish = datetime.fromtimestamp(now + remaining, JST)
            detail += f" | 現試行の暫定残り{remaining/3600:.2f}時間、{finish:%m/%d %H:%M} JST見込み（今回の実測、skip・読込待ちで変動）"
        lines.append(f"  {job} | {detail}")
    done = status["phase"] in ("complete", "failed")
    if not done:
        lines.append("  全体終了時刻は未確定：次のT・OOM境界は測定後に決定。GPU待ちは見積もり外。")
    return lines, done


def report_failure_logs(directory):
    for path in sorted(directory.glob("*.log")):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 20000))
            print(f"Worker log: {path}\n" + "\n".join(stream.read().decode(errors="replace").splitlines()[-40:]), flush=True)


def execute(a, plan):
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = a.output / "plan.json"
        if plan_path.exists():
            if read(plan_path) != plan:
                raise ValueError("Saved plan differs; preserve artifacts and choose a new --tag")
        else:
            if any(path.name != ".lock" for path in a.output.iterdir()):
                raise FileExistsError("Unidentified existing output is preserved; choose a new --tag")
            save(plan_path, plan)
        (a.output / "_SUCCESS").unlink(missing_ok=True)
        state = dict(phase="preflight", pid=os.getpid(), gpu_slots=len(a.gpus), started_at=time.time())
        save(a.output / "status.json", state)
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            subprocess.run([sys.executable, "-m", "pytest", "-q",
                "tests/test_sequence_memory_checkpoint_server.py", "tests/test_sequence_memory_probe_server.py",
                "tests/test_sequence_memory_supervisor_stdlib.py", "tests/test_sequence_memory_probe_stdlib.py",
                "tests/test_sequence_memory_reuse_stdlib.py"],
                cwd=ROOT, env=env, check=True)
            results = load_trials(a.output, plan_path)
            if plan.get("reuse"):
                from tools.sequence_memory_reuse import load_reused
                imported = load_reused(plan)
                for profile, values in imported.items():
                    results[profile].extend(values)
                    if values:
                        print(f"[reuse] {profile} {PROFILES[profile]['label']} | "
                              f"verified {len(values)} existing measurements from {plan['reuse']['plan']}", flush=True)
            next_notice = 0.
            while True:
                verify_plan_files(plan)
                summary = summarize(plan, results)
                save(a.output / "summary.json", summary)
                jobs = []
                for name, value in summary["profiles"].items():
                    length = value["next_length"]
                    if length is None:
                        continue
                    run = a.output / "trials" / name / f"T{length:05d}" / ("attempt-" + uuid4().hex)
                    jobs.append(dict(name=f"{name}_T{length}", profile=name, sequence_length=length, run=run,
                                     label=name + " " + value["label"], kind="memory_probe", remaining_cache_bytes=0))
                if not jobs:
                    break
                directory = a.output / "logs" / ("round-" + uuid4().hex)
                state.update(phase="measuring", dispatch=str(directory),
                             worker_statuses={j["name"]: str(directory / (j["name"] + ".status.json")) for j in jobs})
                save(a.output / "status.json", state)

                def finished(name, _value):
                    job = next(j for j in jobs if j["name"] == name)
                    value = checked_trial(job["run"], plan_path, job["profile"], job["sequence_length"])
                    value["artifact"] = str(job["run"])
                    results[job["profile"]].append(value)
                    save(a.output / "summary.json", summarize(plan, results))

                def command(job, status, result):
                    return [sys.executable, "-u", str(ROOT / "tools/sequence_memory_supervisor.py"),
                        "--timeout-seconds", str(plan["timeout_seconds"]), "--", sys.executable, "-u",
                        str(ROOT / "tools/probe_sequence_memory_worker.py"), "--plan", str(plan_path),
                        "--profile", job["profile"], "--sequence-length", str(job["sequence_length"]),
                        "--output", str(job["run"]), "--worker-status", str(status),
                        "--worker-result", str(result), "--device", "cuda:0"]

                def pulse(seconds):
                    nonlocal next_notice
                    if time.monotonic() >= next_notice:
                        lines, _done = snapshot(a.output)
                        print(datetime.now(JST).strftime("%m/%d %H:%M JST ") + "\n".join(lines), flush=True)
                        next_notice = time.monotonic() + a.interval
                    time.sleep(seconds)
                try:
                    run_parallel(jobs, a.gpus, scratch=a.output, state_dir=directory,
                        worker_command=command, lock_fd=lock.fileno(), on_complete=finished,
                        idle_devices=idle_placement_gpus, sleep=pulse)
                except BaseException:
                    report_failure_logs(directory)
                    raise
            verify_plan_files(plan)
            state.update(phase="complete", finished_at=time.time(), worker_statuses={})
            save(a.output / "status.json", state)
            (a.output / "_SUCCESS").write_text("All three resource searches completed, not full training.\n")
            for line in snapshot(a.output)[0]:
                print(line, flush=True)
            print(f"Completed sequence memory probe: {a.output}/summary.json", flush=True)
            return 0
        except BaseException as error:
            state.update(phase="failed", error=str(error), finished_at=time.time())
            save(a.output / "status.json", state)
            raise


def main(argv=None):
    a = configure(parser().parse_args(argv))
    if a.follow:
        forwarded = list(sys.argv[1:] if argv is None else argv)
        forwarded.remove("--follow")
        return launch_and_follow([sys.executable, "-u", "-m", "tools.probe_sequence_memory", "--execute", *forwarded],
                                 ROOT / f"outputs/sequence_memory_probe_{a.tag}.log")
    if a.watch or a.status:
        while True:
            lines, done = snapshot(a.output)
            print(datetime.now(JST).strftime("%m/%d %H:%M JST ") + "\n".join(lines), flush=True)
            if done or not a.watch:
                return 0
            time.sleep(a.interval)
    if a.plan or not (a.execute or a.preflight):
        print("M3ED common train3; E1 Encoder＋LSTM（h蒸留）・12層後スキップ; encoder/LSTM/projector all trainable.")
        print(f"T{a.min_length}→doubling to tested cap T{a.max_length}; CUDA OOM bracket refinement in16-window steps.")
        print(f"{a.successful_steps} successful FP16 AdamW updates/trial, <= {a.max_attempts} attempts, timeout {a.timeout_minutes:g} min/trial.")
        for key, value in PROFILES.items():
            print(key, value["label"])
        print("Stream segments: keep source count when possible, fall back uniformly to one at long T.")
        if a.reuse_from is not None:
            print(f"Reuse completed verified measurements read-only: {a.reuse_from}")
        print(f"Real server preflight required. Output: {a.output}; no full training or Semantic launched.")
        return 0
    plan = build_plan(a)
    if a.preflight:
        print(f"Verified source/data/implementation: {plan['source']['checkpoint']}")
        return 0
    return execute(a, plan)


if __name__ == "__main__":
    raise SystemExit(main())
