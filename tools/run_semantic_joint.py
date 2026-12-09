#!/usr/bin/env python3
"""Matched M3ED Semantic joint fine-tuning, smoke through native evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus, run_parallel
from tools.placement_gpu import idle_placement_gpus
from tools.semantic_joint_protocol import (
    DEFAULT_PRECISION, GROUPS, POLICIES, SOURCE, STAMP, STUDY, TRAIN, VALIDATION, activity_manifest_file_sha256, checked_artifact,
    compare_training, label, read, save, sha256_file, validate_plan, verify_plan_files,
)

JST = timezone(timedelta(hours=9))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for name in ("execute", "follow", "watch", "status", "preflight", "plan"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--tag", default=STAMP)
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--smoke-steps", type=int, default=3)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--encoder-lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--precision", choices=("bf16", "fp32"), default=DEFAULT_PRECISION)
    p.add_argument("--review-root", type=Path, default=ROOT / "outputs/sequence_retention_review_20261209")
    p.add_argument("--data-root", type=Path, default=Path("/home/iASL/Arata_repo/dataset"))
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    return p


def configure(a):
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.tag)
            or min(a.steps, a.smoke_steps) < 1 or not 1 <= a.interval <= 60
            or any(not math.isfinite(x) or x <= 0 for x in (a.encoder_lr, a.head_lr))):
        raise ValueError("Use a safe tag, positive steps/LRs and interval in [1,60]")
    a.review_root, a.data_root = a.review_root.expanduser().resolve(), a.data_root.expanduser().resolve()
    a.output = ROOT / f"outputs/semantic_joint_{a.tag}"
    return a


def build_plan(a):
    """Recheck the completed source chain without using deleted feature payloads."""
    from tools import render_sequence_retention_review as retention
    from event_state.training import load_checkpoint_config_metadata

    path = a.review_root / "plan.json"
    if not (a.review_root / "_SUCCESS").is_file() or read(a.review_root / "status.json").get("phase") != "complete":
        raise ValueError("Complete the source retention review first")
    with (a.review_root / ".lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        source = read(path)
        if (source.get("study") != retention.STUDY or Path(source["data_root"]).resolve() != a.data_root
                or Path(source["project_root"]).resolve() != ROOT):
            raise ValueError("Source review belongs to a different study, project or dataset")
        retention.validate_sources(source)
        models = retention.source_models(SimpleNamespace(
            semantic_root=Path(source["source_summary"]).parent, data_root=a.data_root))
        if models != source["models"]:
            raise ValueError("Source model/head identities changed since retention review")
        receipt = models[SOURCE]["h"]
        head_config_path = Path(receipt["head"]).parent / "config.json"
        hc = read(head_config_path)
        raw = load_checkpoint_config_metadata(receipt["checkpoint"]).config
        semantic_inputs = Path(source["source_summary"]).parent / "inputs.json"
        snapshots = read(semantic_inputs)["data_snapshots"]["m3ed"]
        assets = {str(path): sha256_file(path), source["source_summary"]: source["source_summary_sha256"],
                  str(semantic_inputs): sha256_file(semantic_inputs), source["selection"]: source["selection_sha256"],
                  source["activity_manifest"]: activity_manifest_file_sha256(source, snapshots),
                  receipt["checkpoint"]: receipt["backbone_sha256"], receipt["head"]: receipt["head_sha256"],
                  str(head_config_path): receipt["head_config_sha256"], receipt["report"]: receipt["report_sha256"]}
        paths = dict(prepared_root=str(a.data_root / "m3ed_cache/half_dagr"),
                     target_root=str(Path(hc["target_cache_dir"]).resolve()),
                     teacher_cache_dir=str(Path(raw["teacher"]["cache_dir"]).resolve()),
                     teacher_checkpoint=str(Path(raw["model"]["event_encoder"]["checkpoint"]).resolve()),
                     statistics=str(Path(read(semantic_inputs)["paths"]["statistics"]).resolve()),
                     split_manifest=str(ROOT / "tools/manifests/m3ed_semantic_common_v1.yaml"),
                     activity_manifest=source["activity_manifest"])
        assets[paths["split_manifest"]] = sha256_file(paths["split_manifest"])
        implementation = {str(ROOT / name): sha256_file(ROOT / name) for name in (
            "tools/run_semantic_joint.py", "tools/semantic_joint_protocol.py",
            "tools/train_m3ed_semantic_joint.py", "tools/eval_m3ed_semantic_joint.py",
            "event_state/segmentation/joint_training.py", "event_state/evaluation/semantic_joint_evaluation.py",
            "event_state/data/m3ed.py", "event_state/dense/source.py", "event_state/segmentation/head.py",
            "event_state/models/event_state.py", "event_state/models/temporal/stages.py",
            "event_state/evaluation/sequence_retention_metrics.py")}
        assets.update(implementation)
        plan = dict(study=STUDY, version=1, project_root=str(ROOT), data_root=str(a.data_root),
            source=dict(condition=SOURCE, checkpoint=receipt["checkpoint"], backbone_sha256=receipt["backbone_sha256"],
                head=receipt["head"], head_sha256=receipt["head_sha256"], head_config=str(head_config_path),
                head_config_sha256=receipt["head_config_sha256"], receipt=receipt), paths=paths,
            split=dict(train=list(TRAIN), validation=list(VALIDATION)), assets=assets, implementation=implementation,
            data_snapshots=snapshots, activity_manifest_identity_sha256=source["activity_manifest_sha256"],
            scenes=source["scenes"], fixed_rois={"car_urban_day_ucity_small_loop": [330,245,390,305]},
            training=dict(steps=a.steps, smoke_steps=a.smoke_steps, sequence_length=32,
                random_batch_size=1, stream_batch_size=1, frames_per_update=64, seed=0,
                encoder_lr=a.encoder_lr, head_lr=a.head_lr, weight_decay=0.01,
                precision=a.precision, gradient_clip=1.0,
                loss="valid-pixel Semantic CE only; no RGB, mask or Cross loss",
                selection="final fixed update; no validation selection", augmentation="none; native center crop",
                module_mode="eval_except_zero_dropout_lstm_train_with_gradients",
                finite_policy="no GradScaler skips; fail on nonfinite loss/gradient",
                random_candidates="T32 clips with at least one valid Semantic label",
                initialization="same source backbone/head, fresh optimizer and recurrent state"),
            evaluation=dict(precision="backbone FP32; feature FP16 round then FP32; head FP16 AMP on CUDA",
                primary=dict(keep="continuous", reset="frame_reset"),
                keep_controls=["frame_reset", "natural_episode_onset_reset"],
                source_frozen_reference="descriptive; task-adapted model is not a frozen generic representation"),
            arms={policy: dict(condition_id="E1_b12_skip_semft_" + policy, label=label(policy)) for policy in POLICIES})
    verify_plan_files(plan)
    return plan


def find_completed(output, plan_path, phase, policy):
    candidates = []
    for run in sorted((output / phase / policy).glob("attempt-*")):
        if (run / "_SUCCESS").is_file():
            checked_artifact(run, plan_path, phase, policy)
            candidates.append(run)
    if len(candidates) > 1:
        raise ValueError(f"Multiple completed artifacts are ambiguous: {phase}/{policy}")
    return candidates[0] if candidates else None


def worker_command(job, status, result, plan_path):
    evaluation = job["phase"] == "evaluation"
    script = "eval_m3ed_semantic_joint.py" if evaluation else "train_m3ed_semantic_joint.py"
    command = [sys.executable, "-u", str(ROOT / "tools" / script), "--plan", str(plan_path),
        "--condition", job["policy"], "--output", str(job["run"]), "--device", "cuda:0",
        "--worker-status", str(status), "--worker-result", str(result)]
    return command + (["--checkpoint", str(job["checkpoint"])] if evaluation else ["--stage", job["phase"]])


def report_worker_failure_logs(jobs, state_dir):
    """Surface the actual worker exception in the followed parent log."""
    for job in jobs:
        path = Path(state_dir) / (job["name"] + ".log")
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 32768))
                lines = stream.read().decode(errors="replace").splitlines()[-60:]
        except OSError:
            continue
        if lines:
            print(f"[{job['name']}] worker log tail: {path}\n" + "\n".join(lines), flush=True)


def dispatch(a, plan, phase, lock_fd, trained=None):
    verify_plan_files(plan)
    plan_path = a.output / "plan.json"
    complete, jobs = {}, []
    for policy in POLICIES:
        run = find_completed(a.output, plan_path, phase, policy)
        if run is not None:
            complete[policy] = run
            print(f"[{plan['arms'][policy]['condition_id']}] {label(policy)} | {phase}: verified existing artifact", flush=True)
            continue
        run = a.output / phase / policy / ("attempt-" + uuid4().hex)
        job = dict(name=phase + "_" + policy, policy=policy, phase=phase, run=run,
                   label=plan["arms"][policy]["condition_id"] + " " + label(policy), kind="semantic", remaining_cache_bytes=0)
        if trained is not None:
            job["checkpoint"] = trained[policy] / "checkpoint.pt"
        jobs.append(job)
    if jobs:
        state_dir = a.output / "logs" / (phase + "-" + uuid4().hex)
        save(a.output / "status.json", dict(phase=phase, pid=os.getpid(), started_at=time.time(),
            dispatch=str(state_dir), jobs={j["name"]: str(j["run"]) for j in jobs}))
        def finished(name, result):
            job = next(j for j in jobs if j["name"] == name)
            checked_artifact(job["run"], plan_path, phase, job["policy"])
            complete[job["policy"]] = job["run"]
        try:
            run_parallel(jobs, a.gpus, scratch=a.output, state_dir=state_dir,
                worker_command=lambda job, status, result: worker_command(job, status, result, plan_path),
                lock_fd=lock_fd, on_complete=finished, idle_devices=idle_placement_gpus)
        except Exception:
            report_worker_failure_logs(jobs, state_dir)
            raise
    if set(complete) != set(POLICIES):
        raise RuntimeError("One comparison arm did not finish")
    verify_plan_files(plan)
    if phase != "evaluation":
        compare_training(*(read(complete[p] / "training_summary.json") for p in POLICIES),
                         steps=plan["training"]["smoke_steps" if phase == "smoke" else "steps"])
    return complete


def summarize(plan, trained, evaluated):
    budget = compare_training(*(read(trained[p] / "training_summary.json") for p in POLICIES), steps=plan["training"]["steps"])
    reports = {p: read(evaluated[p] / "report.json") for p in POLICIES}
    for policy, report in reports.items():
        if (report.get("condition") != plan["arms"][policy]
                or report.get("checkpoint_sha256") != sha256_file(trained[policy] / "checkpoint.pt")
                or Path(report.get("checkpoint", "")).resolve() != (trained[policy] / "checkpoint.pt").resolve()
                or report.get("training") != read(trained[policy] / "training_summary.json")):
            raise ValueError("Evaluation did not use this arm's verified final checkpoint and trained head")
    keep = reports["keep"]["full_validation"]["policies"]
    reset = reports["reset"]["full_validation"]["policies"]
    # Check exact target/timestamp/activity support, not only equal score counts.
    hashes = ("samples_sha256", "samples_targets_sha256", "activity_assignments_sha256", "validity_support_sha256")
    reference = keep["continuous"]["activity_evaluation"]
    for report in (keep["frame_reset"], reset["frame_reset"]):
        other = report["activity_evaluation"]
        if any(reference[key] != other[key] for key in hashes):
            raise ValueError("Evaluation arms use different samples, labels, activity or pixel support")
    def scores(report):
        return {g: report["groups"][g]["mIoU"] for g in GROUPS}
    primary, same_reset, reset_trained = scores(keep["continuous"]), scores(keep["frame_reset"]), scores(reset["frame_reset"])
    return dict(study=STUDY, version=1, training_budget=budget, source=plan["source"],
        arms={p: dict(**plan["arms"][p], training=str(trained[p]), evaluation=str(evaluated[p]),
                     report=reports[p]) for p in POLICIES},
        comparison=dict(keep_primary=primary, keep_same_head_reset=same_reset, reset_trained_primary=reset_trained,
            history_gain_pp={g:100*(primary[g]-same_reset[g]) for g in GROUPS},
            keep_vs_reset_training_pp={g:100*(primary[g]-reset_trained[g]) for g in GROUPS}),
        caveat="Task-adapted Semantic comparison; pseudo-labels, seed0; episode/ROI are not tracked instances.")


def execute(a, plan):
    if not (ROOT / "env/bin/python").is_file():
        raise FileNotFoundError("Run training on sig-gpu5 in the existing env")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = a.output / "plan.json"
        if path.is_file():
            if read(path) != plan:
                raise ValueError("Preserving a different study; use a new --tag")
        elif any(p.name != ".lock" for p in a.output.iterdir()):
            raise ValueError("Preserving unrecognized outputs; use a new --tag")
        else:
            save(path, plan)
        (a.output / "_SUCCESS").unlink(missing_ok=True)
        monitor = None
        try:
            save(a.output / "status.json", dict(phase="server_cpu_tests", pid=os.getpid()))
            subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_semantic_joint_training_server.py",
                            "tests/test_semantic_joint_evaluation_server.py"], cwd=ROOT, check=True,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            monitor = subprocess.Popen([sys.executable,"-u","-m","tools.run_semantic_joint","--watch",
                "--tag",a.tag,"--gpus",",".join(a.gpus),"--interval",str(a.interval),"--parent-pid",str(os.getpid())], cwd=ROOT)
            dispatch(a, plan, "smoke", lock.fileno())
            if a.smoke_only:
                save(a.output / "status.json", dict(phase="smoke_complete", pid=os.getpid(), finished_at=time.time()))
                print("Both smoke arms passed. Full training/evaluation not launched.", flush=True)
                return 0
            trained = dispatch(a, plan, "full", lock.fileno())
            evaluated = dispatch(a, plan, "evaluation", lock.fileno(), trained)
            save(a.output / "summary.json", summarize(plan, trained, evaluated))
            save(a.output / "status.json", dict(phase="complete", pid=os.getpid(), finished_at=time.time()))
            (a.output / "_SUCCESS").write_text("Both exact-budget joint training arms and native evaluations verified.\n")
            print(f"Completed matched Semantic joint fine-tuning: {a.output}/summary.json", flush=True)
            return 0
        except BaseException as error:
            previous = read(a.output / "status.json")
            save(a.output / "status.json", dict(phase="failed", failed_phase=previous.get("phase"),
                error=str(error), dispatch=previous.get("dispatch"), pid=os.getpid(), finished_at=time.time()))
            raise
        finally:
            if monitor:
                monitor.terminate()
                try:
                    monitor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    monitor.kill(); monitor.wait()


def snapshot(output, slots, now):
    output = Path(output)
    if not (output / "status.json").is_file():
        return ["Semantic共同微調整：起動前照合／計測待ち"], False
    status = read(output / "status.json")
    phase = status["phase"]
    if phase in ("complete", "failed", "smoke_complete"):
        return [f"Semantic共同微調整：{phase} | {output}"], True
    lines = [f"Semantic共同微調整：{phase}、並列上限{min(slots,2)} GPU"]
    directory = Path(status.get("dispatch", output / "not-yet-dispatched"))
    estimates, total = [], len(status.get("jobs", {}))
    for job, run in status.get("jobs", {}).items():
        policy = job.rsplit("_",1)[-1]
        entry = directory / (job + ".status.json")
        if (Path(run) / "_SUCCESS").is_file():
            lines.append(f"  {label(policy)} | 完了")
            estimates.append(0.)
        elif entry.is_file():
            state = read(entry)
            remaining = state.get("remaining_seconds")
            detail = state.get("phase", "実行中")
            if isinstance(remaining,(int,float)) and math.isfinite(remaining) and remaining >= 0:
                estimates.append(remaining)
                finish=datetime.fromtimestamp(now+remaining,JST)
                detail += f" | 現工程残り約{remaining/3600:.2f}時間、{finish:%m/%d %H:%M} JST見込み（今回の実測）"
            else:
                detail += " | 残り時間を計測中"
            lines.append(f"  E1_b12_skip_semft_{policy} {label(policy)} | {detail}")
        else:
            lines.append(f"  E1_b12_skip_semft_{policy} {label(policy)} | GPU待ち／起動待ち")
    if total and len(estimates)==total:
        seconds=max(estimates) if slots >= total else sum(estimates)
        lines.append(f"  現工程の概算残り{seconds/3600:.2f}時間（GPU待ち除外、最大{min(slots,2)} GPU）")
    if phase != "evaluation":
        lines.append("  全体終了時刻は未確定：後続の本学習／全val・自然区間評価は未計測")
    else:
        lines.append("  GPU待ち・最終照合は見積もり対象外")
    return lines, False


def main(argv=None):
    a = configure(parser().parse_args(argv))
    if a.follow:
        forwarded = list(sys.argv[1:] if argv is None else argv); forwarded.remove("--follow")
        return launch_and_follow([str(ROOT/"env/bin/python"),"-u","-m","tools.run_semantic_joint","--execute",*forwarded],
                                 ROOT/f"outputs/semantic_joint_{a.tag}.log")
    if a.watch or a.status:
        while True:
            lines, done = snapshot(a.output,len(a.gpus),time.time())
            print(datetime.now(JST).strftime("%m/%d %H:%M JST ")+"\n".join(lines),flush=True)
            if done or not a.watch:
                return 0
            if a.parent_pid:
                try: os.kill(a.parent_pid,0)
                except ProcessLookupError: return 0
            time.sleep(a.interval)
    print(f"M3ED {SOURCE}: same backbone/head; train3 only; T32 R1+S1, 64 windows/update.",flush=True)
    for policy in POLICIES:
        print("E1_b12_skip_semft_"+policy+" "+label(policy),flush=True)
    print(f"smoke {a.smoke_steps} + independent full {a.steps} updates/arm, {a.precision}; then val2 and natural episodes.",flush=True)
    if not (a.execute or a.preflight):
        print("Plan only; no files written or GPU workers launched. Use --preflight on sig-gpu5.")
        return 0
    plan = build_plan(a)
    if a.preflight:
        print("Source weights, h head, native data snapshots, split and scene identities verified. No GPU training launched.")
        return 0
    return execute(a,plan)


if __name__ == "__main__":
    raise SystemExit(main())
