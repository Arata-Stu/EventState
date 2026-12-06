"""Lightweight progress and qualified wall-time estimates for encoder-only probes."""

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import math
from pathlib import Path
import statistics
import sys
import time

from tools.b3_skip_progress import launch_and_follow
from tools.common_depth_parallel import parse_gpus
from tools.progress_eta import tqdm_remaining_seconds


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT / "outputs/stage2_encoder_only_semantic_20261206"
LOG = PROJECT / "outputs/encoder_only_semantic_20261206.log"
LABELS = {
    "E1": "E1 Encoder＋LSTM（h蒸留）・Patchwise LSTM（12層後）",
    "E1_convlstm": "E1_convlstm E1 Encoder＋LSTM（h蒸留）・ConvLSTM",
    "E2": "E2 Encoder＋LSTM（z+h蒸留）・Patchwise LSTM（12層後）",
    "E1_b12_skip": "E1_b12_skip E1 Encoder＋LSTM（h蒸留）・12層後1個スキップ",
}
# The nearby h-only placement runs recorded in session_handoff.md on 2026-11-30.
# These are proxies, including their Semantic protocol, not z measurements.
HISTORICAL_SECONDS = {"dsec": 1.08 * 3600, "m3ed": 2.05 * 3600}
JST = timezone(timedelta(hours=9))


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def last_line(path):
    try:
        with Path(path).open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 16384))
            return next((s.strip() for s in reversed(
                stream.read().decode(errors="replace").splitlines()) if s.strip()), "")
    except OSError:
        return ""


def running(root):
    try:
        with (root / ".lock").open() as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except OSError:
        pass
    return False


def _positive(value):
    return (type(value) in (int, float) and math.isfinite(value) and value > 0)


def snapshot(root, gpu_count, now):
    root = Path(root)
    plan = read(root / "plan.json")
    jobs = plan.get("jobs") or [
        {"name": f"{ds}_{condition}", "dataset": ds, "condition": condition, "label": label}
        for ds in ("dsec", "m3ed") for condition, label in LABELS.items()]
    summary = read(root / "summary.json")
    results = summary.get("encoder_only_z", {})
    receipts = {job["name"]: read(root / job["name"] / "verified.json") for job in jobs}
    receipts.update({key: row for key, row in results.items() if key in receipts})
    expected = {job["name"] for job in jobs}
    complete = {key for key, row in receipts.items() if row.get("readout") == "encoder_only_z"
                and row.get("feature") == "z" and row.get("encoder_only") is True}
    done = (root / "_SUCCESS").is_file() and complete == expected
    times = {}
    for ds in ("dsec", "m3ed"):
        measured = [row["wall_seconds"] for row in receipts.values()
                    if row.get("dataset") == ds and _positive(row.get("wall_seconds"))]
        times[ds] = (statistics.median(measured), "今回完了したzジョブの実測") if measured else (
            HISTORICAL_SECONDS[ds], "近いh条件の過去実測（zの暫定値）")
    dispatch = max((root / "logs").glob("dispatch-*"),
                   key=lambda p: p.stat().st_mtime, default=None)
    active_durations, queued, unknown = [], [], []
    live = running(root)
    lines = [f"encoder-only z Semantic {len(complete)}/{len(jobs)}件"
             f"｜{'完了' if done else '実行中' if live else '未起動または停止中'}"]
    for job in jobs:
        name, ds = job["name"], job["dataset"]
        label = job.get("label", LABELS.get(job.get("condition"), job.get("condition", name)))
        if name in complete:
            lines.append(f"  {ds.upper()} | {name} {label} | 完了")
            continue
        status = read(dispatch / f"{name}.status.json") if dispatch else {}
        line = last_line(dispatch / f"{name}.log") if dispatch else ""
        duration, evidence = times[ds]
        if live and status and status.get("phase") not in ("complete", "completed"):
            start = status.get("started_at")
            remaining = duration - (now - start) if _positive(start) and start <= now else duration
            phase = status.get("phase", "開始待ち")
            gpu = status.get("gpu", "?")
            detail = f"GPU {gpu} | {phase}"
            if remaining <= 0:
                unknown.append(name)
                remaining = 0
                detail += " | 参考所要時間を超過、全工程ETAは再計測待ち"
            else:
                detail += f" | 概算残り{remaining / 3600:.2f}時間（{evidence}）"
            active_durations.append(remaining)
            if line:
                phase_eta = tqdm_remaining_seconds(line)
                detail += f" | {line[-220:]}"
                if phase_eta is not None:
                    detail += f"（表示中の区間のみ残り{phase_eta / 60:.1f}分）"
        else:
            detail = f"待機 | 約{duration / 3600:.2f}時間／件（{evidence}）"
            queued.append(duration)
        lines.append(f"  {ds.upper()} | {name} {label} | {detail}")
    if done:
        lines.append(f"  結果: {root / 'summary.json'}")
    else:
        slots = max(gpu_count, len(active_durations), 1)
        loads = list(active_durations) + [0.] * (slots - len(active_durations))
        for seconds in queued:
            slot = loads.index(min(loads))
            loads[slot] += seconds
        seconds = max(loads, default=0.)
        if unknown:
            lines.append("  全体の終了見込みは再計測待ち: " + ", ".join(unknown))
        elif seconds > 0:
            finish = datetime.fromtimestamp(now + seconds, JST)
            lines.append(f"  概算残り{seconds / 3600:.1f}時間、終了見込み {finish:%m/%d %H:%M} JST"
                         f"（並列上限{gpu_count} GPUを使える場合）")
        lines.append("  対象: 特徴抽出・Semantic開発学習/refit・評価。"
                     "GPU/容量待ち・起動前照合は別。h過去実測はzの暫定予測です。")
    return lines, done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=parse_gpus, default=parse_gpus("0,1,2"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true")
    mode.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--parent-pid", type=int)
    args = parser.parse_args(argv)
    if args.interval < 1:
        parser.error("--interval must be positive")
    if args.follow:
        if args.output.resolve() != DEFAULT_OUTPUT:
            parser.error("--follow uses the default output; use the Python launcher for custom paths")
        return launch_and_follow(["bash", "tools/run_encoder_only_semantic.sh", ",".join(args.gpus)], LOG)
    while True:
        if args.parent_pid is not None:
            import os
            if os.getppid() != args.parent_pid:
                return 0
        now = time.time()
        lines, done = snapshot(args.output, len(args.gpus), now)
        print(f"{datetime.fromtimestamp(now, JST):%m/%d %H:%M JST} " + "\n".join(lines), flush=True)
        if done or not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
