"""Recover two archived natural Q1 scenes without using predictions or GT scores."""

from bisect import bisect_left
from itertools import groupby
import math

from event_state.evaluation.comparison_timing import validate_scene

SEQUENCES = ("car_urban_day_ucity_small_loop", "car_urban_day_rittenhouse")


def _integer(value):
    return type(value) is int and value >= 0


def _validate_identity(selection, identity, entry):
    if identity is None:
        return
    expected = selection.get("e1_reference", {}).get("activity_manifest_sha256")
    cuts = {row["percentile"]: row["event_rate_hz"] for row in identity.get("cutpoints", [])}
    if (not isinstance(expected, str) or identity.get("manifest_sha256") != expected
            or identity.get("source_contract", {}).get("dataset") != "m3ed"
            or cuts.get(20) != entry["q1_upper_events_per_s"]):
        raise ValueError("Activity manifest digest, dataset, or p20 threshold differs from archived selection")


def make_scene(selection, records, sequence, *, activity_identity=None):
    """Verify the complete timeline and recover its longest interior Q1 episode.

    ``records`` must contain every native input window of this sequence. Supply
    the validated ActivityIndex identity to bind the scene to its source manifest;
    ``select_scenes`` below always performs that check.
    """
    if (sequence not in SEQUENCES or selection.get("source") != "full_sequence_review_20261118"
            or selection.get("task") != "semantic" or selection.get("selection", {}).get("group") != "p00_20"
            or selection["selection"].get("minimum_continuous_seconds") != 10):
        raise ValueError("Expected the archived M3ED Semantic Q1 scene selection")
    entries = [row for row in selection["sequences"] if row["dataset"] == "m3ed" and row["sequence"] == sequence]
    if len(entries) != 1:
        raise ValueError("Expected exactly one archived selection for the requested sequence")
    entry, = entries
    _validate_identity(selection, activity_identity, entry)
    records = list(records)
    if not records or len(records) != entry["frames"]:
        raise ValueError("Expected the complete native input timeline for the archived sequence")
    previous = records[0]["previous_timestamp"]
    threshold = entry["q1_upper_events_per_s"]
    for row in records:
        if (row.get("sequence") != sequence or not _integer(row.get("timestamp"))
                or not _integer(row.get("previous_timestamp")) or row["previous_timestamp"] != previous
                or row["timestamp"] <= previous or row.get("window_us") != row["timestamp"] - previous):
            raise ValueError("Invalid or discontinuous complete native input timeline")
        previous = row["timestamp"]
        rate = row.get("event_rate_hz")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
            raise ValueError("Invalid native event rate")
        if (rate <= threshold) != (row.get("group") == "p00_20"):
            raise ValueError("Q1 assignment disagrees with archived event-rate threshold")
    episodes = []
    for low, rows in groupby(enumerate(records), key=lambda item: item[1]["group"] == "p00_20"):
        if not low:
            continue
        rows = list(rows)
        first, last = rows[0][0], rows[-1][0]
        start, end = records[first]["previous_timestamp"], records[last]["timestamp"]
        if first > 0 and last < len(records) - 1 and end - start >= 10_000_000:
            episodes.append((start, end, len(rows)))
    if not episodes:
        raise ValueError("No interior Q1 episode of at least ten seconds")
    # Chronological iteration makes duration ties choose the earliest episode.
    onset, low_end, low_frames = max(episodes, key=lambda row: row[1] - row[0])
    archived = [row for row in entry["episodes"] if (row["start_us"], row["end_us"]) == (onset, low_end)]
    if (len(archived) != 1 or archived[0].get("interior") is not True
            or archived[0].get("frames") != low_frames
            or round(archived[0]["duration_s"] * 1_000_000) != low_end - onset):
        raise ValueError("Longest interior Q1 duration or frame count differs from archive")
    clip = entry["clip"]
    stamps = [row["timestamp"] for row in records]
    if (clip["q1_source_start_us"], clip["q1_source_end_us"]) != (onset, low_end):
        raise ValueError("Longest interior episode differs from archived clip")
    start = stamps[0] + round(clip["from_video_s"] * 1_000_000)
    end = stamps[0] + round(clip["to_video_s"] * 1_000_000)
    if (start, end) != (onset - 5_000_000, low_end + 5_000_000):
        raise ValueError("Archived clip must include exactly five seconds before and after Q1")
    first, stop = bisect_left(stamps, start), bisect_left(stamps, end)
    if (first >= len(stamps) or stop >= len(stamps) or stamps[first] != start or stamps[stop] != end):
        raise ValueError("Clip boundaries must coincide with native input timestamps")
    windows = records[first + 1:stop + 1]
    duration = end - start
    short = "ucity_small_loop" if "ucity" in sequence else "rittenhouse"
    scene = dict(id=f"m3ed_semantic_{short}_sequence_retention", sequence=sequence,
        kind="archived longest interior Q1 with onset reset", start_us=start, end_us=end,
        duration_us=duration, frames=stop-first, timestamps_us=stamps[first:stop],
        window_start_us=[row["previous_timestamp"] for row in records[first:stop]],
        terminal_hold_us=end-stamps[stop-1], warmup_frames_before_start=first,
        q1_start_us=onset, q1_end_us=low_end, q1_duration_us=low_end-onset, q1_frames=low_frames,
        reset_input_us=stamps[bisect_left(stamps, onset)+1],
        low_fraction=sum(row["window_us"] for row in windows if row["group"] == "p00_20")/duration,
        high_fraction=sum(row["window_us"] for row in windows if row["group"] == "p80_100")/duration,
        activity_manifest_sha256=activity_identity.get("manifest_sha256") if activity_identity else None,
        selection_uses="archived input event activity only; no predictions or GT scores",
        intervention="reset once immediately before first Q1 input; keep state thereafter",
        metric_scope="scene/car-class pixels; no instance tracking or same-object retention claim")
    validate_scene(scene)
    return scene


def select_scenes(selection, activity_index):
    """Bind both complete scene timelines to a validated ActivityIndex manifest."""
    identity = activity_index.identity
    return [make_scene(selection, (activity_index.lookup(sequence, timestamp)
                for timestamp in activity_index.timestamps(sequence)), sequence, activity_identity=identity)
            for sequence in SEQUENCES]


__all__ = ["SEQUENCES", "make_scene", "select_scenes"]
