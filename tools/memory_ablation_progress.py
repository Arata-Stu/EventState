"""Read-only progress for matched observation-mask/Cross training and z/h probes."""

import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from tools.common_depth_parallel import parse_gpus
from tools.encoder_only_semantic_progress import last_line
from tools.memory_ablation_conditions import (
    CONDITIONS, DEFAULT_DATASETS, DEFAULT_STEPS, DEFAULT_SMOKE_STEPS, DEFAULT_SMOKE_ROOT,
    DEFAULT_STAGE1_ROOT, DEFAULT_SEMANTIC_ROOT, STAMP, label,
)
from tools.progress_eta import tqdm_remaining_seconds
from tools.stage1_progress import read_stage1_progress

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_PIPELINE = PROJECT / f"outputs/memory_ablation_{STAMP}"
JST = timezone(timedelta(hours=9))
OBSERVATIONS = {}


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def running(root):
    try:
        with (Path(root) / ".lock").open() as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except OSError:
        pass
    return False


def queue_time(durations, slots):
    loads = [0.] * max(1, slots)
    for value in durations:
        loads[loads.index(min(loads))] += max(0., value)
    return max(loads)


def training_proxies():
    records = read(PROJECT / "docs/evaluation_records/20261123_stage1_placement_train_loss.json")
    result = {}
    for row in records.get("results", []):
        ds = row.get("dataset")
        if row.get("condition") == "E1" and ds in ("dsec", "m3ed") and positive(row.get("samples_per_second")):
            result[ds] = (8 if ds == "dsec" else 4) / row["samples_per_second"]
    return result


def latest_dispatch(root):
    return max((Path(root) / "logs").glob("dispatch-*"), key=lambda p: p.stat().st_mtime, default=None)


def _absolute(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def snapshot(root, gpu_count, now, *, datasets=DEFAULT_DATASETS, steps=DEFAULT_STEPS,
             smoke_steps=DEFAULT_SMOKE_STEPS):
    root = Path(root)
    pipeline = read(root / "pipeline.json")
    datasets = tuple(pipeline.get("datasets", datasets))
    steps, smoke_steps = pipeline.get("steps", steps), pipeline.get("smoke_steps", smoke_steps)
    tag = root.name.removeprefix("memory_ablation_") if root.name.startswith("memory_ablation_") else STAMP
    roots = {
        "smoke": _absolute(pipeline.get("smoke_root", root.parent / f"stage1_memory_ablation_smoke_{tag}")),
        "full": _absolute(pipeline.get("stage1_root", root.parent / f"stage1_memory_ablation_full_{tag}")),
        "semantic": _absolute(pipeline.get("semantic_root", root.parent / f"stage2_memory_ablation_semantic_{tag}")),
    }
    active_phase = read(root / "status.json").get("phase")
    live = running(root)
    proxies = training_proxies()
    stage_durations, unknown, counts, lines = [], [], [], []
    all_verified = True
    for phase, target in (("smoke", smoke_steps), ("full", steps)):
        stage = roots[phase]
        plan = read(stage / "plan.json", [])
        jobs = plan if isinstance(plan, list) else plan.get("jobs", [])
        if not jobs:
            jobs = [dict(name=f"{ds}_{c}_w1", dataset=ds, condition=c, label=label(c), steps=target,
                         checkpoint=str(stage / f"{ds}_{c}_w1/checkpoints/step_{target:08d}.pt"))
                    for c in CONDITIONS for ds in datasets]
        dispatch = latest_dispatch(stage)
        receipts = {j["name"]: read(stage / j["name"] / "verified.json") for j in jobs}
        finished = set()
        for j in jobs:
            receipt = receipts[j["name"]]
            checkpoint = Path(j.get("checkpoint", stage / j["name"] / f"checkpoints/step_{target:08d}.pt"))
            if (receipt.get("condition") == j["condition"] and receipt.get("dataset") == j["dataset"]
                    and receipt.get("global_step", receipt.get("steps")) == target
                    and checkpoint.is_file() and checkpoint.stat().st_size > 0):
                finished.add(j["name"])
        counts.append(f"Stage 1 {phase} {len(finished)}/{len(jobs)}")
        all_verified &= len(finished) == len(jobs) and (stage / "_SUCCESS").is_file()
        durations = []
        for j in jobs:
            name, ds, condition = j["name"], j["dataset"], j["condition"]
            prefix = f"  Stage 1 {phase} {ds.upper()} | {condition} {label(condition)} | "
            if name in finished:
                lines.append(prefix + "完了")
                durations.append(0.)
                continue
            status = read(dispatch / f"{name}.status.json") if dispatch else {}
            logfile = dispatch / f"{name}.log" if dispatch else stage / "logs" / f"{name}.log"
            progress = read_stage1_progress(logfile)
            update, loss = (progress.step, progress.loss) if progress else (0, None)
            rate = None
            observations = OBSERVATIONS.setdefault(str(logfile), deque(maxlen=10))
            if progress and (not observations or observations[-1][1] != update):
                observations.append((now, update))
            if len(observations) >= 2 and observations[-1][1] > observations[0][1]:
                rate = (observations[-1][0] - observations[0][0]) / (observations[-1][1] - observations[0][1])
            measured = [v["wall_seconds"] / target for v in receipts.values()
                        if v.get("dataset") == ds and v.get("condition") == condition and positive(v.get("wall_seconds"))]
            source = "今回の壁時計更新速度" if positive(rate) else "過去E1の処理速度による暫定値"
            if not positive(rate):
                rate = statistics.median(measured) if measured else proxies.get(ds)
                if measured:
                    source = "今回完了ジョブの壁時計実測"
            detail = f"{update:,}/{target:,}更新"
            if loss is not None:
                detail += f" loss={loss:.5g}"
            if status.get("gpu") is not None:
                detail += f" | GPU {status['gpu']}"
            if live and phase == active_phase and progress and now - logfile.stat().st_mtime > 600:
                unknown.append(f"{phase} {name}（ログ更新停止）")
                detail += " | 更新速度を再計測中"
                durations.append(0.)
            elif positive(rate) and update < target:
                seconds = (target - update) * rate
                durations.append(seconds)
                detail += f" | 概算残り{seconds / 3600:.2f}時間（{source}）"
            elif update >= target:
                unknown.append(f"{phase} {name}（最終checkpoint検証待ち）")
                durations.append(0.)
                detail += " | 更新終了、最終検証待ち"
            else:
                durations.append(0.)
                unknown.append(f"{phase} {name}")
                detail += " | 時間未計測"
            lines.append(prefix + detail)
        stage_durations.append(durations)

    semantic = roots["semantic"]
    summary = read(semantic / "summary.json")
    dispatch = latest_dispatch(semantic)
    jobs = [(ds, c, f) for c in CONDITIONS for ds in datasets for f in ("z", "h")]
    receipts = {}
    for ds, c, feature in jobs:
        name = f"{ds}_{c}_{feature}"
        receipts[name] = read(semantic / name / "verified.json")
    # The summary is a convenience artifact; it must never resurrect a deleted
    # or invalid per-worker receipt when reporting completion.
    finished = set()
    for ds, c, feature in jobs:
        name = f"{ds}_{c}_{feature}"
        row = receipts[name]
        history = row.get("history")
        if isinstance(history, dict) and "evaluation" in history:
            history = history["evaluation"]
        if not isinstance(history, dict) and row.get("history_path"):
            history = read(row["history_path"]).get("evaluation", {})
        if (row.get("dataset") == ds and row.get("condition") == c and row.get("feature") == feature
                and all(Path(row.get(key, "__missing_study_artifact__")).is_file() for key in ("head", "report"))
                and set(row.get("mIoU", {})) == {"all", "p00_20", "p20_40", "p40_60", "p60_80", "p80_100"}
                and (feature == "h" and isinstance(history, dict) and history.get("state_policy") == "reset_each_window"
                     and Path(row.get("history_path", "__missing_history_artifact__")).is_file()
                     or feature == "z" and row.get("encoder_only") is True)):
            finished.add(name)
    counts.append(f"Semantic z/h・履歴 {len(finished)}/{len(jobs)}")
    all_verified &= len(finished) == len(jobs) and (semantic / "_SUCCESS").is_file()
    durations = []
    for ds, c, feature in jobs:
        name = f"{ds}_{c}_{feature}"
        prefix = f"  Semantic {ds.upper()} | {c} {label(c)} | {feature}"
        if feature == "h":
            prefix += "＋履歴reset"
        if name in finished:
            lines.append(prefix + " | 完了")
            durations.append(0.)
            continue
        measured = [v["wall_seconds"] for k, v in receipts.items()
                    if k in finished and v.get("dataset") == ds and v.get("feature") == feature
                    and positive(v.get("wall_seconds"))]
        duration = statistics.median(measured) if measured else {"dsec": 1.08, "m3ed": 2.05}[ds] * 3600
        source = "今回のz/h別壁時計実測" if measured else "過去Semanticからの暫定値"
        status = read(dispatch / f"{name}.status.json") if dispatch else {}
        start = status.get("started_at")
        if live and active_phase == "semantic" and positive(start):
            remaining = duration - max(0, now - start)
            if remaining <= 0:
                unknown.append(f"{name}（参考時間超過）")
                remaining = 0
            detail = f"GPU {status.get('gpu', '?')} | {status.get('phase', '実行中')}"
            line = last_line(dispatch / f"{name}.log")
            if line:
                detail += " | " + line[-180:]
                seconds = tqdm_remaining_seconds(line)
                if seconds is not None:
                    detail += f"（表示区間のみ残り{seconds / 60:.1f}分）"
        else:
            remaining = duration
            detail = "待機"
        durations.append(remaining)
        detail += f" | 概算{remaining / 3600:.2f}時間（{source}）"
        if feature == "h" and not measured:
            unknown.append(f"{ds.upper()} h履歴resetの全所要時間")
            detail += "、履歴resetは未計測"
        lines.append(prefix + " | " + detail)
    stage_durations.append(durations)
    done = all_verified and (root / "_SUCCESS").is_file()
    title = "mask×Cross | " + "、".join(counts) + f"｜{'完了' if done else '実行中' if live else '未起動または停止中'}"
    lines.insert(0, title)
    if done:
        lines.append(f"  結果: {semantic / 'summary.json'}")
        return lines, True
    stage1_seconds = sum(queue_time(v, gpu_count) for v in stage_durations[:2])
    if stage1_seconds > 0:
        if live:
            finish = datetime.fromtimestamp(now + stage1_seconds, JST)
            lines.append(f"  Stage 1見積可能分の残り約{stage1_seconds / 3600:.1f}時間、終了目安 {finish:%m/%d %H:%M} JST")
        else:
            lines.append(f"  起動・GPU確保後のStage 1参考所要時間は約{stage1_seconds / 3600:.1f}時間（現在は実行を確認できません）")
    seconds = sum(queue_time(v, gpu_count) for v in stage_durations)
    if unknown:
        lines.append(f"  見積可能分は約{seconds / 3600:.1f}時間。全体終了時刻は未確定: " + " / ".join(dict.fromkeys(unknown)))
    elif seconds > 0:
        if live:
            finish = datetime.fromtimestamp(now + seconds, JST)
            lines.append(f"  全体概算残り約{seconds / 3600:.1f}時間、終了見込み {finish:%m/%d %H:%M} JST")
        else:
            lines.append(f"  起動・GPU確保後の参考所要時間は約{seconds / 3600:.1f}時間（現在は実行を確認できません）")
    lines.append(f"  並列上限{gpu_count} GPU。GPU/容量待ち・起動時照合は別。mask/Crossの追加計算は今回の実測から更新。")
    return lines, False


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_PIPELINE)
    p.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    p.add_argument("--datasets", nargs="+", choices=("m3ed", "dsec"), default=DEFAULT_DATASETS)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--smoke-steps", type=int, default=DEFAULT_SMOKE_STEPS)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--parent-pid", type=int)
    a = p.parse_args(argv)
    if not 1 <= a.interval <= 60 or min(a.steps, a.smoke_steps) < 1:
        p.error("Positive step counts and interval in [1,60] are required")
    while True:
        if a.parent_pid is not None and os.getppid() != a.parent_pid:
            return 0
        now = time.time()
        lines, done = snapshot(a.root, len(a.gpus), now, datasets=a.datasets, steps=a.steps, smoke_steps=a.smoke_steps)
        print(f"{datetime.fromtimestamp(now, JST):%m/%d %H:%M JST} " + "\n".join(lines), flush=True)
        if done or not a.watch:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
