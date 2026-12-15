"""Matched memory policies on the archived M3ED clock, without instance tracking."""
from __future__ import annotations

from collections import defaultdict, deque
from itertools import islice
import math

from event_state.activity_reporting import validate_activity_source
from event_state.evaluation.semantic_joint_evaluation import (
    COUNT_FIELDS, SEMANTIC_FIELDS, confusion, semantic_metrics,
)
from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics, NUM_CLASSES
from tools.eval_sequence_activity_gate import UCITY, UCITY_ROI
from tools.render_sequence_retention_episode import checked_mask, read

_CSV_COUNTS = (*COUNT_FIELDS, "car_predicted_pixels", "car_union_pixels", "classes_with_union")


def _metrics(matrix):
    result = semantic_metrics(matrix)
    support = result["supports"]
    result.update(car_predicted_pixels=support["car_predicted"], car_union_pixels=support["car_union"],
                  classes_with_union=sum(v > 0 for v in support["union"]))
    return result


def _pool_bins(bins, policies):
    """Only combine whole (k,k+1] bins. Never average recall or IoU across frames."""
    group = {key: sum(part[key] for part in bins)
             for key in ("frames", "evaluated_frames", "gt_available_frames", "gt_missing_frames")}
    group["metrics"] = {}
    for policy in policies:
        matrices = [part["metrics"][policy]["confusion"] for part in bins]
        matrix = [[sum(m[i][j] for m in matrices) for j in range(NUM_CLASSES)] for i in range(NUM_CLASSES)]
        group["metrics"][policy] = {"confusion": matrix}
    return group


def _diagnostics(values, policies, fields):
    if set(values) != set(policies) or any(set(v) != set(fields) for v in values.values()):
        raise ValueError("Expected the same memory diagnostics for every policy")
    if any(v is not None and not math.isfinite(v) for item in values.values() for v in item.values()):
        raise ValueError("Nonfinite memory diagnostic")
    return values


def _report(accumulator, diagnostics, fields):
    report = accumulator.summary()
    bins = report["elapsed_bins"]
    groups = report["groups"]
    intervals = {"hold_5_20": bins[5:20]}
    if len(bins) > 40:
        intervals["late_40_end"] = bins[40:]
    for key, parts in intervals.items():
        groups[key] = _pool_bins(parts, accumulator.keys)
        diagnostics[key] = [row for part in parts for row in diagnostics[part["bin"]]]

    def enrich(group, rows):
        if len(rows) != group["frames"]:
            raise ValueError("Memory diagnostics and predictions cover different timestamps")
        group["metrics"] = {k: _metrics(m["confusion"]) for k, m in group["metrics"].items()}
        group["diagnostics"] = {policy: {} for policy in accumulator.keys}
        group["diagnostic_frames"] = {policy: {} for policy in accumulator.keys}
        for policy in accumulator.keys:
            for field in fields:
                values = [row[policy][field] for row in rows if row[policy][field] is not None]
                group["diagnostics"][policy][field] = math.fsum(values) / len(values) if values else None
                group["diagnostic_frames"][policy][field] = len(values)

    for key, group in groups.items():
        enrich(group, diagnostics[key])
    for part in bins:
        enrich(part, diagnostics[part["bin"]])
    report["focus_intervals"] = "Within Q1: hold_5_20=(5,20] s, late_40_end=(40,end] s if available"
    report["diagnostic_aggregation"] = (
        "Mean over native input windows with a defined value, including unlabeled windows. "
        "See diagnostic_frames for the per-field sample counts."
    )
    return report


def evaluate(scene, backend, activity, progress, table, *, render_d5=None):
    """Use one pass for both scoring and optional D5 video. No mask archive is required."""
    reports = {}
    frames = _score(scene, backend, activity, progress, table, reports, capture=render_d5 is not None)
    if render_d5 is None:
        deque(frames, maxlen=0)  # Exhaust the replay without retaining any frames.
    else:
        render_d5(frames)
    if not reports:
        raise ValueError("D5 video did not consume the entire scored replay")
    return reports


def _score(scene, backend, activity, progress, table, reports, *, capture):
    """Replay all inputs from sequence start. Only the archived display interval is scored."""
    from event_state.dense.source import prepared_frames

    sequence = scene["sequence"]
    validate_activity_source(activity, sequence, read(backend.prepared_root / sequence / "metadata.json"))
    policies, fields = tuple(backend.policies), tuple(backend.diagnostic_fields)
    columns = (*_CSV_COUNTS, *SEMANTIC_FIELDS, *fields)
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate CSV metric or diagnostic field")
    scopes = {"image": (None, "diagnostics")}
    if sequence == UCITY:
        scopes["fixed_car_roi"] = (UCITY_ROI, "roi_diagnostics")
    accumulators = {key: EpisodeMetrics(policies, scene) for key in scopes}
    diagnostics = {key: defaultdict(list) for key in scopes}
    table.writerow(["source_timestamp_us", "window_start_us", "elapsed_since_onset_s", "phase",
                    "event_count", "gt_available",
                    *(f"{scope}_{policy}_{name}" for scope in scopes for policy in policies for name in columns)])

    stamps, warmup = scene["timestamps_us"], scene["warmup_frames_before_start"]
    stream = prepared_frames(backend.prepared_root, sequence, backend.cfg, "m3ed")
    for index, frame in enumerate(progress.inputs(islice(stream, progress.total)), start=1):
        stamp, start = frame["timestamp"], frame["previous_timestamp"]
        row = activity.lookup(sequence, stamp)
        if frame["sequence_name"] != sequence or any(
                row[k] != frame[k] for k in ("previous_timestamp", "event_count")):
            raise ValueError(f"Prepared input differs from the activity manifest at {sequence}/{stamp}")
        display = index > warmup
        if display and stamp != stamps[index - warmup - 1]:
            raise ValueError(f"Native display clock changed at {sequence}/{stamp}")
        if capture and display:
            step = backend.step(frame, predict=True, d5_maps=True)
        else:
            step = backend.step(frame, predict=display)
        if not display:
            continue
        if set(step["predictions"]) != set(policies):
            raise ValueError("Every policy must predict on the same native clock")
        predictions = {p: checked_mask(step["predictions"][p], backend.frame_size) for p in policies}
        target = backend.ground_truth(sequence, stamp)
        if target is not None:
            target = checked_mask(target, backend.frame_size, target=True)
        values = []
        for scope, (bounds, diagnostic_key) in scopes.items():
            if diagnostic_key not in step:
                raise ValueError(f"Missing {scope} diagnostics at {sequence}/{stamp}")
            stats = _diagnostics(step[diagnostic_key], policies, fields)
            matrices = {} if target is None else {p: confusion(predictions[p], target, bounds) for p in policies}
            valid = sum(map(sum, matrices[policies[0]])) if matrices else 0
            record = accumulators[scope].update(stamp, start, confusions=matrices,
                disagreements={}, valid_pixels=valid, gt_available=target is not None)
            diagnostics[scope]["all"].append(stats)
            diagnostics[scope][record["phase"]].append(stats)
            if record["phase"] == "q1":
                diagnostics[scope][record["q1_elapsed_bin"]].append(stats)
            for policy in policies:
                computed = _metrics(record["metrics"][policy]["confusion"])
                values.extend(computed[name] for name in (*_CSV_COUNTS, *SEMANTIC_FIELDS))
                values.extend(stats[policy][field] for field in fields)
        table.writerow([stamp, start, record["elapsed_since_onset_s"], record["phase"],
                        row["event_count"], target is not None, *values])
        if capture:
            yield frame, target, predictions, step["d5_maps"]
    if progress.completed != progress.total:
        raise ValueError("Prepared stream ended before the full warmup and episode were consumed")
    reports.update({key: _report(value, diagnostics[key], fields) for key, value in accumulators.items()})
    reports["image"]["diagnostic_region"] = "Full-image patch average"
    if "fixed_car_roi" in reports:
        reports["fixed_car_roi"].update(
            roi_bounds=list(UCITY_ROI),
            diagnostic_region="Patch average weighted by the number of patch pixels within the fixed ROI",
        )


def summary_lines(scopes, labels):
    """Human-readable percentages. Missing support must never look like zero error."""
    def percent(value):
        return "N/A" if value is None else f"{100 * value:.3f}%"

    full = scopes["image"]["groups"]
    focus = scopes.get("fixed_car_roi", scopes["image"])["groups"]
    region = "固定車体ROI" if "fixed_car_roi" in scopes else "全画面"
    lines = []
    for policy in full["q1"]["metrics"]:
        q1 = full["q1"]["metrics"][policy]
        hold = focus["hold_5_20"]["metrics"][policy]
        recovery = focus["recovery"]["metrics"][policy]
        stats = focus["hold_5_20"].get("diagnostics", {}).get(policy, {})
        usage = ""
        if stats.get("past_weight") is not None:
            usage += f"、過去の寄与 {percent(stats['past_weight'])}"
        if stats.get("teacher_cosine") is not None:
            usage += f"、教師cos {stats['teacher_cosine']:.4f}"
        late = ""
        if "late_40_end" in focus:
            value = focus["late_40_end"]["metrics"][policy]["car_false_positive_rate"]
            late = f"40秒後〜Q1終了 車偽陽性率 {percent(value)}、"
        lines.append(
            f"{policy} {labels[policy]} | 全画面Q1 mIoU {percent(q1['mIoU'])}、車IoU {percent(q1['car_IoU'])}"
            f" | {region} 5〜20秒 車再現率 {percent(hold['car_recall'])}、車→道路 {percent(hold['car_to_road_fraction'])}{usage}"
            f" | {late}回復時 車偽陽性率 {percent(recovery['car_false_positive_rate'])}"
        )
    return lines
