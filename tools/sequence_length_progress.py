"""Read-only progress and qualified ETA for the matched 16/32-window study."""

import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import hashlib
import math
import os
from pathlib import Path
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from tools.common_depth_parallel import parse_gpus
from tools.encoder_only_semantic_progress import last_line
from tools.memory_ablation_progress import read, running, latest_dispatch, queue_time, training_proxies
from tools.progress_eta import tqdm_remaining_seconds
from tools.sequence_length_conditions import (
    CONDITIONS, DEFAULT_DATASETS, DEFAULT_STEPS, DEFAULT_SMOKE_STEPS,
    DEFAULT_BASELINE_STAGE1_ROOT, DEFAULT_BASELINE_SEMANTIC_ROOT,
    STAMP, label,
)
from tools.stage1_progress import read_stage1_progress

JST = timezone(timedelta(hours=9))
DEFAULT_PIPELINE = PROJECT / f"outputs/sequence_length_{STAMP}"
GROUPS = {"all", "p00_20", "p20_40", "p40_60", "p60_80", "p80_100"}
OBSERVATIONS = {}


def absolute(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def artifact(value):
    try:
        return isinstance(value, str) and absolute(value).is_file() and absolute(value).stat().st_size > 0
    except OSError:
        return False


def digest_matches(value, expected):
    if not artifact(value) or not isinstance(expected, str) or len(expected) != 64:
        return False
    try:
        return hashlib.sha256(absolute(value).read_bytes()).hexdigest() == expected
    except OSError:
        return False


def reuse_proof(proof, *, checkpoint=None, target=None):
    """Read the small immutable receipts; do not hash large weights every minute."""
    if not isinstance(proof, dict):
        return False
    receipt_path = proof.get("receipt", proof.get("path"))
    if not digest_matches(receipt_path, proof.get("receipt_sha256")):
        return False
    source = read(absolute(receipt_path))
    if not isinstance(source, dict):
        return False
    marker = proof.get("success_marker")
    if marker is None:
        marker = absolute(receipt_path).parent.parent / "_SUCCESS"
    if not absolute(marker).is_file():
        return False
    if "success_marker_sha256" in proof and not digest_matches(str(marker), proof["success_marker_sha256"]):
        return False
    for key in ("plan", "inputs"):
        if key in proof and not digest_matches(proof[key], proof.get(key + "_sha256")):
            return False
    if checkpoint is not None:
        if (proof.get("path", checkpoint) != checkpoint or source.get("checkpoint") != checkpoint
                or not artifact(checkpoint)):
            return False
    source_condition = proof.get("source_condition", proof.get("condition"))
    if (source_condition is not None and source.get("condition") != source_condition
            or target is not None and source.get("global_step", source.get("steps")) != target):
        return False
    return True


def stage1_complete(row, job, target):
    checkpoint = job.get("checkpoint")
    return (isinstance(row, dict) and row.get("condition") == job["condition"]
            and row.get("dataset") == job["dataset"]
            and row.get("global_step", row.get("steps")) == target
            and row.get("checkpoint") == checkpoint
            and artifact(checkpoint)
            and (not job.get("reused_from") or reuse_proof(job["reused_from"], checkpoint=checkpoint, target=target))
            and (not row.get("reused_from") or reuse_proof(row["reused_from"], checkpoint=checkpoint, target=target)))


def semantic_complete(row, dataset, condition, feature):
    if (not isinstance(row, dict) or row.get("dataset") != dataset or row.get("condition") != condition
            or row.get("feature") != feature or set(row.get("mIoU", {})) != GROUPS
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                   for v in row.get("mIoU", {}).values())
            or not all(artifact(row.get(key)) for key in ("head", "report"))
            or row.get("reused_from") and not reuse_proof(row["reused_from"])):
        return False
    if feature == "z":
        return row.get("encoder_only") is True and row.get("readout") == "encoder_only_z"
    history = row.get("history")
    if isinstance(history, dict) and "evaluation" in history:
        history = history["evaluation"]
    if not isinstance(history, dict) and row.get("history_path"):
        history = read(absolute(row["history_path"])).get("evaluation", {})
    return (isinstance(history, dict) and history.get("state_policy") == "reset_each_window"
            and artifact(row.get("history_path")))


def worker_files(stage, name):
    dispatch = latest_dispatch(stage)
    if dispatch:
        return dispatch / f"{name}.log", read(dispatch / f"{name}.status.json")
    return stage / "logs" / f"{name}.log", {}


def original_stage1_rate(stage, dataset):
    name = f"{dataset}_E1_b12_skip_mem_base_w1"
    row = read(stage / name / "verified.json")
    steps = row.get("global_step", row.get("steps"))
    if ((stage / "_SUCCESS").is_file() and positive(steps) and positive(row.get("wall_seconds"))
            and row.get("condition") == "E1_b12_skip_mem_base" and artifact(row.get("checkpoint"))):
        return row["wall_seconds"] / steps, "既存mem_baseの壁時計実測"
    logfile, _ = worker_files(stage, name)
    progress = read_stage1_progress(logfile)
    if progress and positive(progress.seconds_per_update):
        return progress.seconds_per_update, "既存mem_baseの学習ログ実測"
    return None, None


def rate_estimate(stage, job, target, now, *, smoke, baseline, fallback):
    logfile, _ = worker_files(stage, job["name"])
    progress = read_stage1_progress(logfile)
    observations = OBSERVATIONS.setdefault(str(logfile), deque(maxlen=10))
    if progress and (not observations or progress.step > observations[-1][1]):
        observations.append((now, progress.step))
    if len(observations) > 1 and observations[-1][1] > observations[0][1] and now > observations[0][0]:
        return ((observations[-1][0] - observations[0][0]) / (observations[-1][1] - observations[0][1]),
                "今回の壁時計更新速度", progress)
    if progress and positive(progress.seconds_per_update):
        return progress.seconds_per_update, "今回の学習ログ実測", progress
    # Same-arm smoke is preferable to T16 or a different study's throughput.
    if stage != smoke:
        smoke_log, _ = worker_files(smoke, job["name"])
        measured = read_stage1_progress(smoke_log)
        if measured and positive(measured.seconds_per_update):
            return measured.seconds_per_update, "同条件smokeの学習ログ実測", progress
    own = read(stage / job["name"] / "verified.json")
    if positive(own.get("wall_seconds")) and stage1_complete(own, job, target):
        return own["wall_seconds"] / target, "同条件の壁時計実測", progress
    rate, source = original_stage1_rate(baseline, job["dataset"])
    if rate is None:
        rate, source = fallback.get(job["dataset"]), "過去E1の処理速度"
    if positive(rate):
        source += "・同64窓/updateからの暫定値（T32は未実測、速度保証なし）"
    return rate, source, progress


def semantic_duration(receipts, finished, baseline, dataset, feature):
    values = [row["wall_seconds"] for key, row in receipts.items() if key in finished
              and row.get("dataset") == dataset and row.get("feature") == feature
              and positive(row.get("wall_seconds"))]
    if values:
        return statistics.median(values), "今回検証済みのz/h別壁時計実測", True
    row = read(baseline / f"{dataset}_E1_b12_skip_mem_base_{feature}/verified.json")
    if ((baseline / "_SUCCESS").is_file()
            and semantic_complete(row, dataset, "E1_b12_skip_mem_base", feature)
            and positive(row.get("wall_seconds"))):
        return row["wall_seconds"], "既存mem_baseの同読み出し壁時計実測", True
    return 2.05 * 3600, "過去Semanticの暫定値", feature == "z"


def reuse_detail(proof, checkpoint=None):
    result = "既存成果物の検証済み再利用（追加実行0・残時間から除外）"
    if checkpoint:
        result += f" | checkpoint実体: {checkpoint}"
    result += f" | 証明: {proof.get('receipt', proof.get('path', '?'))}"
    marker = proof.get("success_marker")
    if not marker and proof.get("receipt"):
        marker = absolute(proof["receipt"]).parent.parent / "_SUCCESS"
    return result + f" | 完了印: {marker}"


def snapshot(root, gpu_count, now):
    root = Path(root)
    pipeline = read(root / "pipeline.json")
    conditions = tuple(pipeline.get("conditions", CONDITIONS))
    datasets = tuple(pipeline.get("datasets", DEFAULT_DATASETS))
    steps, smoke_steps = pipeline.get("steps", DEFAULT_STEPS), pipeline.get("smoke_steps", DEFAULT_SMOKE_STEPS)
    tag = pipeline.get("tag", root.name.removeprefix("sequence_length_") if root.name.startswith("sequence_length_") else STAMP)
    roots = {key: absolute(pipeline.get(field, root.parent / f"{stem}_{tag}")) for key, field, stem in (
        ("smoke", "smoke_root", "stage1_sequence_length_smoke"),
        ("full", "stage1_root", "stage1_sequence_length_full"),
        ("semantic", "semantic_root", "stage2_sequence_length_semantic"))}
    baseline = {key: absolute(pipeline.get(field, default)) for key, field, default in (
        ("full", "baseline_stage1_root", DEFAULT_BASELINE_STAGE1_ROOT),
        ("semantic", "baseline_semantic_root", DEFAULT_BASELINE_SEMANTIC_ROOT))}
    live, phase = running(root), read(root / "status.json").get("phase")
    slots = max(1, int(gpu_count))
    lines, counts, durations_by_phase, unknown = [], [], [], []
    verified_all = True
    fallback = training_proxies()
    for stage_name, target in (("smoke", smoke_steps), ("full", steps)):
        stage = roots[stage_name]
        plan = read(stage / "plan.json", [])
        planned = plan if isinstance(plan, list) else plan.get("jobs", [])
        lookup = {job["name"]: job for job in planned}
        jobs = [lookup.get(f"{ds}_{c}_w1", dict(name=f"{ds}_{c}_w1", dataset=ds, condition=c,
                checkpoint=str(stage / f"{ds}_{c}_w1/checkpoints/step_{target:08d}.pt")))
                for c in conditions for ds in datasets]
        completed, reused, durations = 0, 0, []
        for job in jobs:
            name, ds, condition = job["name"], job["dataset"], job["condition"]
            row = read(stage / name / "verified.json")
            proof = job.get("reused_from", row.get("reused_from"))
            prefix = f"  Stage 1 {stage_name} {ds.upper()} | {condition} {label(condition)} | "
            if stage1_complete(row, job, target):
                completed += 1
                reused += bool(proof)
                lines.append(prefix + (reuse_detail(proof, job["checkpoint"]) if proof else "完了（checkpoint・receipt確認済み）"))
                continue
            logfile, status = worker_files(stage, name)
            rate, source, progress = rate_estimate(stage, job, target, now, smoke=roots["smoke"],
                                                  baseline=baseline["full"], fallback=fallback)
            update = progress.step if progress else 0
            detail = f"{update:,}/{target:,}更新"
            if progress and progress.loss is not None:
                detail += f" loss={progress.loss:.5g}"
            if proof:
                detail += " | 再利用の証明・成果物が未確認（再学習は自動開始しない）"
                unknown.append(f"{stage_name} {name} 再利用照合")
            elif condition == CONDITIONS[0] and not planned:
                detail += " | T16対照の再利用は照合待ち（未確定）"
            if live and phase == stage_name and status.get("gpu") is not None:
                detail += f" | GPU {status['gpu']} {status.get('phase', '')}"
            stale = live and phase == stage_name and progress and now - logfile.stat().st_mtime > 600
            if proof or stale or update >= target:
                durations.append(0.)
                if not proof:
                    reason = "ログ更新停止" if stale else "最終checkpoint・receipt検証待ち"
                    detail += f" | {reason}、ETA再計測待ち"
                    unknown.append(f"{stage_name} {name} {reason}")
            elif positive(rate):
                remaining = (target - update) * rate
                durations.append(remaining)
                detail += f" | 概算残り{remaining / 3600:.2f}時間（{source}）"
            else:
                durations.append(0.)
                detail += " | 速度未計測"
                unknown.append(f"{stage_name} {name} の速度")
            line = last_line(logfile)
            if line:
                detail += " | 最新log: " + line[-200:]
            lines.append(prefix + detail)
        counts.append(f"Stage 1 {stage_name} {completed}/{len(jobs)}（再利用{reused}、未完了{len(jobs)-completed}）")
        success = (stage / "_SUCCESS").is_file()
        verified_all &= completed == len(jobs) and success
        if completed == len(jobs) and not success:
            unknown.append(f"Stage 1 {stage_name} 全体完了印待ち")
        durations_by_phase.append(durations)
    semantic = roots["semantic"]
    jobs = [(ds, c, f) for c in conditions for ds in datasets for f in ("z", "h")]
    receipts = {f"{ds}_{c}_{f}": read(semantic / f"{ds}_{c}_{f}/verified.json") for ds,c,f in jobs}
    finished = {f"{ds}_{c}_{f}" for ds,c,f in jobs if semantic_complete(receipts[f"{ds}_{c}_{f}"], ds,c,f)}
    durations, reused = [], 0
    for ds, condition, feature in jobs:
        name = f"{ds}_{condition}_{feature}"
        row = receipts[name]
        prefix = f"  Semantic {ds.upper()} | {condition} {label(condition)} | {feature}"
        if feature == "h":
            prefix += "＋同一head履歴reset"
        if name in finished:
            proof = row.get("reused_from")
            reused += bool(proof)
            lines.append(prefix + " | " + (reuse_detail(proof) if proof else "完了（head・report・履歴成果物確認済み）"))
            continue
        logfile, status = worker_files(semantic, name)
        duration, source, includes_history = semantic_duration(receipts, finished, baseline["semantic"], ds, feature)
        remaining = duration
        detail = "待機"
        if live and phase == "semantic" and status and status.get("phase") not in ("complete", "completed"):
            detail = f"GPU {status.get('gpu', '?')} {status.get('phase', '実行中')}"
            if positive(status.get("started_at")) and status["started_at"] <= now:
                remaining -= now - status["started_at"]
            if remaining <= 0:
                remaining = 0
                detail += " | 参考所要時間を超過、全工程ETA再計測待ち"
                unknown.append(f"{name} 参考時間超過")
        if row.get("reused_from"):
            remaining = 0
            detail += " | 再利用成果物・証明の再照合待ち"
            unknown.append(f"{name} 再利用照合")
        elif remaining > 0:
            detail += f" | 概算残り{remaining / 3600:.2f}時間（{source}）"
        if feature == "h" and not includes_history:
            unknown.append(f"{name} の履歴reset全所要時間")
            detail += " | 履歴resetは未計測"
        line = last_line(logfile)
        if line:
            detail += " | 最新log: " + line[-200:]
            section = tqdm_remaining_seconds(line)
            if section is not None:
                detail += f"（表示区間のみ残り{section / 60:.1f}分）"
        durations.append(remaining)
        lines.append(prefix + " | " + detail)
    counts.append(f"Semantic z/h・履歴 {len(finished)}/{len(jobs)}（再利用{reused}、未完了{len(jobs)-len(finished)}）")
    success = (semantic / "_SUCCESS").is_file()
    verified_all &= len(finished) == len(jobs) and success
    if len(finished) == len(jobs) and not success:
        unknown.append("Semantic全体完了印待ち")
    durations_by_phase.append(durations)
    done = verified_all and (root / "_SUCCESS").is_file()
    lines.insert(0, "sequence length | " + "、".join(counts) + f"｜{'完了' if done else '実行中' if live else '未起動または停止中'}")
    if done:
        lines.append(f"  結果: {semantic / 'summary.json'}")
        return lines, True
    if verified_all:
        unknown.append("親pipelineの完了印待ち")
    seconds = sum(queue_time(values, slots) for values in durations_by_phase)
    if live and seconds > 0:
        finish = datetime.fromtimestamp(now + seconds, JST)
        lines.append(f"  見積可能分の残り約{seconds / 3600:.1f}時間、終了目安 {finish:%m/%d %H:%M} JST")
    elif seconds > 0:
        lines.append(f"  起動・GPU確保後の参考所要時間は約{seconds / 3600:.1f}時間（現在は実行を確認できません）")
    if unknown:
        lines.append("  全体終了時刻は未確定。未計測・照合待ち: " + " / ".join(dict.fromkeys(unknown)))
    lines.append(f"  独立ジョブは最大{slots} GPUで並列。対象: smoke→追加Stage 1→z/h Semantic・h履歴reset。"
                 "GPU/容量待ち・起動時照合は別。T16再利用確定時は新規Stage 1が2条件。")
    lines.append("  未完了cacheは保全。checkpoint・receipt・各工程と親の成功印が揃うまで全体完了とは表示しません。")
    return lines, False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_PIPELINE)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--parent-pid", type=int)
    args = parser.parse_args(argv)
    if not 1 <= args.interval <= 60:
        parser.error("Use --interval in [1,60]")
    while True:
        if args.parent_pid is not None and os.getppid() != args.parent_pid:
            return 0
        now = time.time()
        lines, done = snapshot(args.root, len(args.gpus), now)
        print(f"{datetime.fromtimestamp(now, JST):%m/%d %H:%M JST} " + "\n".join(lines), flush=True)
        if done or not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
