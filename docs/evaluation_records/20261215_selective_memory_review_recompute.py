"""Recheck the two received Stage 1 clips and report paired feature diagnostics.

Run with python3 -B -S <this file> /path/to/selective_memory_review_20261215
Requires ffprobe. Input is the complete review folder. Output is JSON on stdout.
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import fmean, median
import subprocess
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows, prefix=""):
    fields = ("E0_cos E1_cos M1_pre_cos M1_cos M1_delta M1_past M1_write "
              "M2_pre_cos M2_cos M2_delta M2_past M2_write").split()
    gap = [r[prefix+"M2_cos"] - r[prefix+"E1_cos"] for r in rows]
    return dict(
        frames=len(rows), first_video_s=rows[0]["video_time_s"], last_video_s=rows[-1]["video_time_s"],
        mean={k: round(fmean(r[prefix+k] for r in rows), 8) for k in fields},
        mean_M2_minus_E1=round(fmean(gap), 8), median_M2_minus_E1=round(median(gap), 8),
        M2_gt_E1=sum(x > 0 for x in gap), M2_lt_E1=sum(x < 0 for x in gap),
        M2_gt_pre=sum(r[prefix+"M2_delta"] > 0 for r in rows),
        M2_lt_pre=sum(r[prefix+"M2_delta"] < 0 for r in rows),
    )


def run_containing(rows, check, at):
    return next(group for group in runs(rows, check) if group[0]["video_time_s"] <= at <= group[-1]["video_time_s"])


def runs(rows, check):
    for matches, group in itertools.groupby(rows, key=check):
        if matches:
            yield list(group)


def analyze(root, records):
    review = read(root/"summary.json")
    plan = read(root/"plan.json")
    canonical = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest() == review["plan_sha256"]
    assert (root/"_SUCCESS").is_file()
    stage1 = read(records/"20261215_stage1_selective_memory_full_summary_received.json")
    timing = read(records/"20261209_sequence_retention_plan_received.json")
    assert plan["entries"] == {r["condition"]: r for r in stage1.values()}
    assert set(review["episodes"]) == {x["sequence"] for x in plan["scenes"]} == {x["sequence"] for x in timing["scenes"]}
    assert all(r["training_summary"]["successful_updates"] == 99999 for r in stage1.values())
    result = dict(
        dataset="M3ED common train3 / two selected public validation episodes", seed_from_config=0,
        stage1_summary=plan["summary"], successful_updates=99999, conditions=review["conditions"],
        server_root="/home/iASL/Arata_repo/EventState/outputs/selective_memory_review_20261215",
        plan_sha256=review["plan_sha256"], summary_file_sha256=digest(root/"summary.json"),
        metric="Mean same-position cosine to RGB teacher in 384D before PCA. Delta = post minus pre within model.",
        intervals="Video time in seconds. First and last reported timestamps inclusive. Q1 onset boundary at 5 s.",
        episodes={},
    )
    for sc in plan["scenes"]:
        seq = sc["sequence"]
        old = next(x for x in timing["scenes"] if x["sequence"] == seq)
        for k in ("timestamps_us", "window_start_us", "q1_start_us", "q1_end_us"):
            assert sc[k] == old[k]
        ep = review["episodes"][seq]
        directory = root/ep["directory"]
        assert directory.resolve().is_relative_to(root.resolve())
        assert any(read(p)["run"] == result["server_root"] + "/" + ep["directory"]
                   for p in (root/"logs").glob(f"*/{seq}.result.json"))
        assert (directory/"_SUCCESS").is_file() and ep["missing_rgb_frames"] == 0
        manifest = read(directory/"manifest.json")
        assert manifest["plan_sha256"] == review["plan_sha256"]
        for name, sha in manifest["files"].items():
            assert Path(name).name == name
            assert digest(directory/name) == sha
        assert read(directory/"metrics.json") == {k:v for k,v in ep.items() if k!="directory"}
        with (directory/"frames.csv").open() as f:
            rows = [{k: v if k in {"phase","activity_group"} else float(v) for k,v in row.items()}
                    for row in csv.DictReader(f)]
        pts = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "packet=pts_time", "-of", "csv=p=0", str(directory/"comparison.mp4")], text=True)
        assert sorted(round(float(t)*1e6) for t in pts.splitlines()) == [
            t-sc["start_us"] for t in sc["timestamps_us"] + [sc["end_us"]]]
        assert len(rows) == sc["frames"]
        for t, row in zip(sc["timestamps_us"], rows):
            assert row["source_timestamp_us"] == t and row["window_us"] == 40000
            assert row["video_time_s"] == (t-sc["start_us"])/1e6
            assert row["relative_s"] == (t-sc["q1_start_us"])/1e6
            assert row["phase"] == ("before" if t <= sc["q1_start_us"] else "low" if t <= sc["q1_end_us"] else "recovery")
            assert row["reference_rgb_available"] == 1
            for p in (["", "roi_"] if ep["roi"] else [""]):
                for m in ("M1","M2"):
                    assert abs(row[p+m+"_cos"]-row[p+m+"_pre_cos"]-row[p+m+"_delta"]) < 1e-8
        groups = {"all":rows}
        for name in ("before","low","recovery","Q1","Q2","Q3","Q4","Q5"):
            groups[name] = [r for r in rows if name in (r["phase"], r["activity_group"])]
        assert all(r["activity_group"] == "Q1" for r in groups["low"])
        groups["hold_5_20"] = [r for r in groups["low"] if 5 < r["relative_s"] <= 20]
        groups["late_40_end"] = [r for r in groups["low"] if r["relative_s"] > 40]
        for name, group in groups.items():
            expected = ep["groups"][name]
            assert expected["frames"] == len(group)
            if group:
                for field, mean in expected["mean"].items():
                    assert abs(fmean(r[field] for r in group)-mean) < 1e-12
            else:
                assert expected["mean"] is None
        groups["Q2_to_Q5"] = [r for r in rows if r["activity_group"] != "Q1"]
        data = dict(
            directory=ep["directory"], verified_sha256=manifest["files"], timing=ep["timing"],
            warmup_frames=sc["warmup_frames_before_start"], state=ep["state"],
            q1_start_us=sc["q1_start_us"], q1_end_us=sc["q1_end_us"],
            teacher=ep["teacher"]["sequences"][seq], roi_xyxy=ep["roi"],
            pca_fraction=sum(read(directory/"projection.json")["explained_fraction"]),
            full_frame={k:summarize(v) for k,v in groups.items() if v},
        )
        if ep["roi"]:
            roi = {k: summarize(groups[k], "roi_") for k in ("all","low","hold_5_20","late_40_end","recovery")}
            worst = min(rows, key=lambda r: r["roi_M2_delta"])
            roi["min_delta"] = summarize([worst], "roi_")
            roi["negative_run_at_min"] = summarize(run_containing(rows, lambda r: r["roi_M2_delta"]<0,
                                                                worst["video_time_s"]), "roi_")
            roi["longest_no_write"] = summarize(max(runs(rows, lambda r: r["roi_M2_write"]==0), key=len), "roi_")
            for t in (20, 28.56, 29.12, 29.16, 29.84, 30.08, 52.04, 52.08, 52.12):
                roi[f"at_{t:.2f}s"] = summarize([r for r in rows if r["video_time_s"]==t], "roi_")
            data["fixed_roi"] = roi
        else:
            data["negative_run_from_recovery"] = summarize(list(itertools.takewhile(
                lambda r: r["M2_delta"] < 0, groups["recovery"])))
        result["episodes"][seq] = data
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    print(json.dumps(analyze(Path(sys.argv[1]), Path(__file__).resolve().parent), ensure_ascii=False, indent=2))
