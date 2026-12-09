#!/usr/bin/env python3
"""Render receipt-bound same-h-head branch contributions on native input clocks."""
import argparse
from contextlib import ExitStack, closing
import csv
import fcntl
from itertools import chain
import json
import math
import os
from pathlib import Path
import stat
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_timing import ffmpeg_executable, validate_scene, verify_video_timestamps
from event_state.evaluation.full_video import encode_native_video
from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics
from tools.render_sequence_retention_episode import (
    InputProgress, checked_mask, read, save, source_assets, validate_model_inputs,
)

STUDY = "sequence_branch_attribution"
CONDITIONS = ("E1_b12_skip_seq16", "E1_b12_skip_seq32")
POLICIES = ("keep", "onset_reset")
TERMS = ("z", "memory", "bias", "total_fp32", "rounding", "amp", "actual")
REGIONS = ("all_valid", "gt_car", "roi_valid", "roi_car")


def replay_attributions(backends, frames, records, scene):
    """Never skip an input; branch once and clear only incoming recurrent state."""
    if not isinstance(backends, dict) or not backends:
        raise ValueError("Expected attribution backends")
    stamps = scene["timestamps_us"]
    reset_stamp, onset = scene["reset_input_us"], scene["q1_start_us"]
    if not stamps or any(b <= a for a, b in zip(stamps, stamps[1:])) or not onset < reset_stamp <= stamps[-1]:
        raise ValueError("Invalid attribution display clock or reset boundary")
    for backend in backends.values():
        backend.reset()
    branches, displayed, previous_end = None, 0, None
    for index, (frame, row) in enumerate(zip(frames, records), start=1):
        stamp, previous = frame["timestamp"], frame["previous_timestamp"]
        if (frame["sequence_name"] != scene["sequence"] or row["sequence"] != scene["sequence"]
                or frame["frame_index"] != index or stamp <= previous
                or previous_end is not None and previous != previous_end
                or row["window_us"] != stamp-previous
                or any(frame[key] != row[key] for key in ("timestamp", "previous_timestamp", "event_count"))):
            raise ValueError("Attribution input and activity clocks differ")
        previous_end = stamp
        if branches is None and stamp >= reset_stamp:
            if stamp != reset_stamp or previous != onset:
                raise ValueError("Missing the exact onset-reset input")
            branches = {c: backend.fork_without_history() for c, backend in backends.items()}
        if stamp > stamps[displayed]:
            raise ValueError("Missing a native attribution display input")
        display, result = stamp == stamps[displayed], {}
        for condition, backend in backends.items():
            kept = backend.step(frame, predict=display)
            reset = kept if branches is None else branches[condition].step(frame, predict=display)
            if display:
                if kept is None or reset is None:
                    raise ValueError("Attribution backend omitted a displayed input")
                result[condition] = dict(keep=kept, onset_reset=reset)
        if display:
            yield frame, row, result
            displayed += 1
            if displayed == len(stamps):
                return
    raise ValueError("Attribution replay ended before the final native display input")


def fixed_roi(scene, plan):
    """The archived posthoc UCity ROI stays separate from full-frame support."""
    configured = plan.get("fixed_rois", {})
    value = configured.get(scene["sequence"])
    if value is None:
        return None
    from event_state.evaluation.sequence_retention_metrics import validate_roi
    return validate_roi(value, 640, 352)


def region_masks(target, shape, roi):
    import numpy as np
    valid = target != 255 if target is not None else np.zeros(shape, dtype=bool)
    car = valid & (target == 8) if target is not None else valid.copy()
    region = np.zeros(shape, dtype=bool)
    if roi is not None:
        x0, y0, x1, y1 = roi
        region[y0:y1, x0:x1] = True
    return dict(all_valid=valid, gt_car=car, roi_valid=valid & region, roi_car=car & region)


def frame_region_stats(attribution, target, masks, heatmap_limit):
    import numpy as np
    margins = attribution["margins"]
    if set(margins) != set(TERMS):
        raise ValueError("Unexpected attribution terms")
    shape = next(iter(masks.values())).shape
    checked = {}
    for term in TERMS:
        value = np.asarray(margins[term], dtype=np.float32)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Attribution term is nonfinite or has another native geometry")
        checked[term] = value
    prediction = checked_mask(attribution["predictions"]["actual"], shape)
    result = {}
    for region, mask in masks.items():
        support = int(mask.sum())
        car = mask & (target == 8) if target is not None else mask & False
        car_gt = int(car.sum())
        car_tp, car_road = int((prediction[car] == 8).sum()), int((prediction[car] == 5).sum())
        sums = {term: float(checked[term][mask].sum(dtype=np.float64)) for term in TERMS}
        result[region] = dict(support=support, sums=sums,
            means={term: value/support if support else None for term, value in sums.items()},
            car_gt=car_gt, car_tp=car_tp, car_to_road=car_road,
            car_recall=car_tp/car_gt if car_gt else None,
            car_to_road_fraction=car_road/car_gt if car_gt else None,
            heatmap_clipped={term: int((np.abs(checked[term][mask]) > heatmap_limit).sum())
                             for term in ("z", "memory")})
    return result


class BranchMetrics:
    """Pixel-support-weighted contribution sums, not averages of frame means."""
    def __init__(self, scene):
        self.scene, self.position = scene, 0
        self.groups = {name: self.empty() for name in ("all", "prefix", "q1", "recovery")}
        self.bins = {n: self.empty() for n in range((scene["q1_end_us"]-scene["q1_start_us"]+999999)//1000000)}
        self.validation = {}

    @staticmethod
    def empty():
        return dict(frames=0, regions={region: dict(series={}) for region in REGIONS})

    def update(self, stamp, series):
        if self.position >= len(self.scene["timestamps_us"]) or stamp != self.scene["timestamps_us"][self.position]:
            raise ValueError("Contribution aggregation requires every native input in order")
        phase = "prefix" if stamp <= self.scene["q1_start_us"] else "q1" if stamp <= self.scene["q1_end_us"] else "recovery"
        groups = [self.groups["all"], self.groups[phase]]
        if phase == "q1":
            groups.append(self.bins[(stamp-self.scene["q1_start_us"]-1)//1000000])
        for group in groups:
            group["frames"] += 1
            for key, values in series.items():
                for region, row in values["regions"].items():
                    entry = group["regions"][region]["series"].setdefault(key, dict(support=0,
                        sums={term: 0. for term in TERMS}, car_gt=0, car_tp=0, car_to_road=0,
                        heatmap_clipped={term: 0 for term in ("z", "memory")}))
                    for name in ("support", "car_gt", "car_tp", "car_to_road"):
                        entry[name] += row[name]
                    for term in TERMS:
                        entry["sums"][term] += row["sums"][term]
                    for term in ("z", "memory"):
                        entry["heatmap_clipped"][term] += row["heatmap_clipped"][term]
        for key, values in series.items():
            for name, value in values["validation"].items():
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("Numerical reconstruction diagnostics must be finite scalars")
                item = self.validation.setdefault(key, {}).setdefault(name, dict(max=None, sum=0., frames=0))
                item["max"] = value if item["max"] is None else max(item["max"], value)
                item["sum"] += value; item["frames"] += 1
        self.position += 1

    @staticmethod
    def finish_group(group):
        value = json.loads(json.dumps(group))
        for region in value["regions"].values():
            for item in region["series"].values():
                count, car_gt = item["support"], item["car_gt"]
                item["means"] = {k: v/count if count else None for k, v in item["sums"].items()}
                item["car_recall"] = item["car_tp"]/car_gt if car_gt else None
                item["car_to_road_fraction"] = item["car_to_road"]/car_gt if car_gt else None
        return value

    def summary(self):
        if self.position != len(self.scene["timestamps_us"]):
            raise ValueError("Contribution aggregation did not receive every display input")
        return dict(format_version=1, status="complete", expected_frames=self.position, processed_frames=self.position,
            margin="car logit minus road logit, positive supports car relative to road",
            aggregation="sum signed pixel margins then divide by total valid region support; never average frame means",
            regions=list(REGIONS), terms=list(TERMS), policies=list(POLICIES),
            gt_semantics="InternImage pseudo labels; fixed ROI is not instance tracking",
            groups={k: self.finish_group(v) for k, v in self.groups.items()},
            elapsed_bins=[dict(bin=n, start_s=n, end_s=min(n+1,(self.scene["q1_end_us"]-self.scene["q1_start_us"])/1e6),
                               **self.finish_group(v)) for n, v in self.bins.items()],
            numerical_validation={key: {name: dict(max_over_frames=v["max"],
                mean_over_frames=v["sum"]/v["frames"], frames=v["frames"]) for name,v in values.items()}
                for key, values in self.validation.items()})


class AttributionArchive:
    """Native-grid float32 terms and exact actual class masks, no dense feature cache."""
    def __init__(self, path, scene, shape, *, models, roi):
        import h5py
        import numpy as np
        self.file = h5py.File(path, "x")
        self.scene, self.shape, self.position = scene, tuple(shape), 0
        self.grid = tuple(v//16 for v in shape)
        n = len(scene["timestamps_us"])
        self.file.attrs.update(study=STUDY, format_version=1, complete=False,
            scene_json=json.dumps(scene, ensure_ascii=False), models_json=json.dumps(models, ensure_ascii=False),
            roi_json=json.dumps(roi),
            token_terms_note="Native 1/16 pre-upsampling float32 car-road terms. AMP token maps do not reproduce FP16 dense interpolation rounding exactly; dense errors are recorded in CSV/JSON.",
            memory_note="alpha*u is a recurrent output containing current input and past state, not internal cell c and not pure past memory")
        for name, dtype in (("timestamps_us", "i8"), ("window_start_us", "i8"), ("gt_available", "bool")):
            self.file.create_dataset(name, (n,), dtype=dtype, compression="gzip", compression_opts=1)
        pixels = dict(shape=(n,*self.shape), dtype="u1", chunks=(1,*self.shape), compression="gzip", compression_opts=1, shuffle=True)
        self.file.create_dataset("target", fillvalue=np.uint8(255), **pixels)
        for condition in CONDITIONS:
            for policy in POLICIES:
                self.file.create_dataset(f"predictions/{condition}/{policy}", **pixels)
                for term in TERMS:
                    self.file.create_dataset(f"token_terms/{condition}/{policy}/{term}",
                        shape=(n,*self.grid), dtype="f4", chunks=(1,*self.grid),
                        compression="gzip", compression_opts=1, shuffle=True)

    def append(self, stamp, row, values, target):
        import numpy as np
        if self.position >= len(self.scene["timestamps_us"]) or stamp != self.scene["timestamps_us"][self.position]:
            raise ValueError("Attribution archive requires every native input exactly once")
        if set(values) != set(CONDITIONS) or any(set(values[c]) != set(POLICIES) for c in CONDITIONS):
            raise ValueError("Missing attribution model or matched history policy")
        i = self.position
        self.file["timestamps_us"][i] = stamp
        self.file["window_start_us"][i] = int(row["previous_timestamp"])
        self.file["gt_available"][i] = target is not None
        self.file["target"][i] = np.full(self.shape, 255, dtype=np.uint8) if target is None else checked_mask(target,self.shape,target=True)
        for condition in CONDITIONS:
            for policy in POLICIES:
                result = values[condition][policy]
                self.file[f"predictions/{condition}/{policy}"][i] = checked_mask(result["predictions"]["actual"], self.shape)
                if set(result["token_terms"]) != set(TERMS):
                    raise ValueError("Attribution archive lacks a native-grid term")
                for term in TERMS:
                    value = np.asarray(result["token_terms"][term], dtype=np.float32)
                    if value.shape != self.grid or not np.isfinite(value).all():
                        raise ValueError("Attribution archive native-grid term is nonfinite or misaligned")
                    self.file[f"token_terms/{condition}/{policy}/{term}"][i] = value
        self.position += 1

    def finish(self):
        if self.position != len(self.scene["timestamps_us"]):
            raise ValueError("Incomplete attribution archive")
        self.file.attrs["complete"] = True
        self.file.flush()

    def close(self):
        self.file.close()


def bound_assets(plan):
    """Recheck original outputs as well as the model/head receipts."""
    assets = source_assets(plan)
    source_plan = str(Path(plan["source_review_plan"]).resolve())
    if sha256_file(source_plan) != plan["source_review_plan_sha256"]:
        raise ValueError("Original retention review plan changed")
    assets[source_plan] = plan["source_review_plan_sha256"]
    for source in plan.get("source_runs", {}).values():
        directory = Path(source["run"])
        if not (directory/"_SUCCESS").is_file():
            raise ValueError("Original retention episode lost its completion marker")
        values = {str(directory/"manifest.json"): source["manifest_sha256"]}
        values.update({str(directory/name): digest for name,digest in source["files"].items()})
        for filename, digest in values.items():
            if sha256_file(filename) != digest:
                raise ValueError(f"Original retention artifact changed: {filename}")
            assets[filename] = digest
    return assets


class ReferenceArchive:
    """Compare actual inference to received masks, without inventing an error cutoff."""
    def __init__(self, plan, scene, shape):
        import h5py
        source = plan.get("source_runs", {}).get(scene["id"])
        if source is None:
            raise ValueError("Attribution requires the completed source retention episode")
        self.file = h5py.File(Path(source["run"])/"predictions.h5", "r")
        self.scene, self.shape, self.position = scene, tuple(shape), 0
        if not bool(self.file.attrs.get("complete", False)) or self.file["target"].shape != (len(scene["timestamps_us"]),*self.shape):
            self.close()
            raise ValueError("Original retention archive is incomplete or has different geometry")

    def compare(self, stamp, row, values, target):
        import numpy as np
        i = self.position
        if (i >= len(self.scene["timestamps_us"]) or stamp != self.scene["timestamps_us"][i]
                or int(self.file["timestamps_us"][i]) != stamp
                or int(self.file["window_start_us"][i]) != int(row["previous_timestamp"])
                or bool(self.file["gt_available"][i]) != (target is not None)):
            raise ValueError("Original retention archive clock/support differs")
        if target is not None and not np.array_equal(self.file["target"][i], target):
            raise ValueError("Original retention archive target pixels differ")
        for condition in CONDITIONS:
            for policy in POLICIES:
                readout = "h_keep" if policy == "keep" else "h_onset_reset"
                source = self.file[f"predictions/{condition}/{readout}"][i]
                actual = values[condition][policy]["predictions"]["actual"]
                if source.shape != self.shape or source.dtype.kind not in "iu":
                    raise ValueError("Original retention prediction geometry differs")
                different = int((source != actual).sum())
                values[condition][policy]["validation"].update(
                    source_reference_different_pixels=different,
                    source_reference_total_pixels=int(source.size),
                    source_reference_disagreement=different/int(source.size))
        self.position += 1

    def finish(self):
        if self.position != len(self.scene["timestamps_us"]):
            raise ValueError("Original retention archive comparison ended early")

    def close(self):
        self.file.close()


def csv_columns(validation_names):
    columns = ["source_timestamp_us", "video_time_s", "window_start_us", "elapsed_since_onset_s",
        "reset_before_this_input", "event_count", "window_us", "event_rate_hz", "activity_group", "gt_available", "rgb_available"]
    for condition in CONDITIONS:
        for policy in POLICIES:
            key = f"{condition}_{policy}"
            columns += [f"{key}_alpha"]
            for region in REGIONS:
                columns += [f"{key}_{region}_support"]
                columns += [f"{key}_{region}_{term}_mean" for term in TERMS]
                columns += [f"{key}_{region}_{name}" for name in ("car_gt","car_tp","car_to_road","car_recall","car_to_road_fraction")]
            columns += [f"{key}_validation_{name}" for name in validation_names]
    return columns


def canvases(backends, frames, records, scene, panel, archive, table, branches, semantic, progress, roi, heatmap_limit, reference=None):
    import numpy as np
    from tools.render_activity_comparison import event_frame, rgb_frame
    first = backends[CONDITIONS[0]]
    validation_names = None
    for frame, row, values in replay_attributions(backends, progress.inputs(frames), records, scene):
        stamp = int(row["timestamp"])
        progress.completed = max(progress.completed, int(frame["frame_index"]))
        progress.report("rendering native episode")
        target = first.ground_truth(scene["sequence"], stamp)
        target = checked_mask(target, first.frame_size, target=True) if target is not None else None
        for condition in CONDITIONS[1:]:
            compared = backends[condition].ground_truth(scene["sequence"], stamp)
            if (compared is None) != (target is None) or target is not None and not np.array_equal(target,checked_mask(compared,first.frame_size,target=True)):
                raise ValueError("Attribution models have different reference targets")
        masks = region_masks(target, first.frame_size, roi)
        if reference is not None:
            reference.compare(stamp,row,values,target)
        archive.append(stamp, row, values, target)
        stats, matrices, disagreements = {}, {}, {}
        valid = masks["all_valid"]
        for condition in CONDITIONS:
            for policy in POLICIES:
                result = values[condition][policy]
                if result["validation"].get("reconstruction_matches_actual") is not True:
                    raise ValueError("Actual h prediction was not reconstructed by the numerical decomposition")
                if validation_names is None:
                    validation_names = tuple(sorted(result["validation"]))
                    table.writerow(csv_columns(validation_names))
                if set(result["validation"]) != set(validation_names):
                    raise ValueError("Attribution numerical diagnostic schema changed")
                key = f"{condition}_{policy}"
                stats[key] = dict(regions=frame_region_stats(result,target,masks,heatmap_limit),validation=result["validation"])
                prediction = result["predictions"]["actual"]
                matrix = np.bincount((target[valid].astype(np.int64)*11+prediction[valid]).ravel(),minlength=121).reshape(11,11).tolist() if target is not None else [[0]*11 for _ in range(11)]
                readout = "h_keep" if policy == "keep" else "h_onset_reset"
                matrices[f"{condition}_{readout}"] = matrix
            disagreements[condition] = int((values[condition]["keep"]["predictions"]["actual"][valid] != values[condition]["onset_reset"]["predictions"]["actual"][valid]).sum())
        branches.update(stamp, stats)
        semantic_frame = semantic.update(stamp, int(row["previous_timestamp"]),confusions=matrices,
            disagreements=disagreements,valid_pixels=int(valid.sum()),gt_available=target is not None)
        rgb = rgb_frame("m3ed","semantic",first.cfg,first.prepared_root,scene["sequence"],stamp,missing_ok=True)
        flat = [stamp,(stamp-scene["start_us"])/1e6,row["previous_timestamp"],(stamp-scene["q1_start_us"])/1e6,
                stamp==scene["reset_input_us"],row["event_count"],row["window_us"],row["event_rate_hz"],row["group"],target is not None,rgb is not None]
        for condition in CONDITIONS:
            for policy in POLICIES:
                key = f"{condition}_{policy}"
                flat.append(float(values[condition][policy]["alpha"]))
                for region in REGIONS:
                    item = stats[key]["regions"][region]
                    flat += [item["support"]]+[item["means"][term] for term in TERMS]
                    flat += [item[name] for name in ("car_gt","car_tp","car_to_road","car_recall","car_to_road_fraction")]
                flat += [values[condition][policy]["validation"][name] for name in validation_names]
        table.writerow(flat)
        yield panel.draw(rgb=rgb,events=event_frame(frame["events"],"m3ed","semantic"),target=target,
            attributions=values,metrics=semantic_frame["metrics"],timestamp=stamp,row=row)
    if progress.completed != progress.total:
        raise ValueError("Attribution replay did not consume the complete native prefix and episode")


def render(args):
    from event_state.activity_quantiles import ActivityIndex
    from event_state.activity_reporting import validate_activity_source
    from event_state.dense.source import prepared_frames
    from event_state.evaluation.sequence_branch_attribution import BranchAttributionBackend
    from event_state.evaluation.sequence_branch_panels import BranchPanels
    from tools.render_activity_comparison import cjk_font
    plan_path = args.plan.expanduser().resolve(strict=True)
    plan_sha, plan = sha256_file(plan_path), read(plan_path)
    if plan.get("study") != STUDY or set(plan.get("models",{})) != set(CONDITIONS):
        raise ValueError("Expected a same-h-head branch-attribution plan")
    matches = [s for s in plan["scenes"] if s["id"] == args.episode]
    if len(matches) != 1:
        raise ValueError("Expected one selected attribution episode")
    scene = matches[0]
    stamps = validate_scene(scene)
    if args.output.is_symlink() or args.output.exists():
        raise FileExistsError(f"Preserving existing attribution output: {args.output}")
    output = args.output.expanduser().resolve()
    if args.parent_lock_fd is not None:
        if not stat.S_ISREG(os.fstat(args.parent_lock_fd).st_mode) or not os.path.samestat(os.fstat(args.parent_lock_fd),(plan_path.parent/".lock").stat()):
            raise ValueError("Attribution worker received another parent's lock")
        fcntl.flock(args.parent_lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.device == "cuda":
        from tools.run_temporal_downstream import idle_gpus
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES","")
        if not gpu.isdecimal() or idle_gpus((gpu,)) != (gpu,):
            raise RuntimeError(f"Assigned physical GPU is busy or unavailable: {gpu}")
    assets = bound_assets(plan)
    activity = ActivityIndex.load(plan["activity_manifest"])
    if activity.identity["manifest_sha256"] != plan["activity_manifest_sha256"]:
        raise ValueError("Attribution activity manifest changed")
    records = [activity.lookup(scene["sequence"],t) for t in activity.timestamps(scene["sequence"])]
    record_stamps = {r["timestamp"] for r in records}
    if not records or any(t not in record_stamps for t in stamps):
        raise ValueError("Attribution activity timeline lacks displayed inputs")
    roi = fixed_roi(scene,plan)
    heatmap_limit = float(plan.get("heatmap_limit",8.0))
    if not math.isfinite(heatmap_limit) or heatmap_limit <= 0:
        raise ValueError("Invalid shared heatmap scale")
    output.parent.mkdir(parents=True,exist_ok=True)
    staging = output.parent/("."+output.name+".partial-"+uuid4().hex)
    staging.mkdir()
    progress = InputProgress(scene,args.worker_status)
    progress.report("initializing same-head attribution",force=True,partial=str(staging))
    try:
        with ExitStack() as stack:
            backends = {}
            for condition in CONDITIONS:
                backend = BranchAttributionBackend(plan["models"][condition],plan["project_root"],data_root=plan["data_root"],device=args.device)
                stack.callback(backend.close)
                if tuple(backend.frame_size) != (352,640):
                    raise ValueError("Expected native M3ED 352x640 attribution geometry")
                backends[condition] = backend
            first = backends[CONDITIONS[0]]
            validate_model_inputs(backends)
            validate_activity_source(activity,scene["sequence"],read(first.prepared_root/scene["sequence"]/"metadata.json"))
            identities = {c:b.identity for c,b in backends.items()}
            panel = BranchPanels(scene,records,[c["event_rate_hz"] for c in activity.identity["cutpoints"]],
                cjk_font(args.font),CONDITIONS,first.frame_size,heatmap_limit=heatmap_limit,roi=roi)
            branches = BranchMetrics(scene)
            semantic = EpisodeMetrics(tuple(f"{c}_h_{p}" for c in CONDITIONS for p in POLICIES),scene)
            frames = prepared_frames(first.prepared_root,scene["sequence"],first.cfg,"m3ed")
            video = staging/"comparison.mp4"
            reference = ReferenceArchive(plan,scene,first.frame_size)
            stack.callback(reference.close)
            with closing(AttributionArchive(staging/"attribution.h5",scene,first.frame_size,models=identities,roi=roi)) as archive:
                with (staging/"frames.csv").open("x",newline="",encoding="utf-8") as stream:
                    canv = canvases(backends,frames,records,scene,panel,archive,csv.writer(stream),branches,semantic,progress,roi,heatmap_limit,reference)
                    first_canvas = next(canv)
                    encode_native_video(ffmpeg_executable(),video,stamps,scene["end_us"],first_canvas.size,
                        (c.tobytes() for c in chain((first_canvas,),canv)))
                archive.finish()
                reference.finish()
            progress.report("verifying branch video and archive",force=True)
            summary = branches.summary()
            summary.update(study=STUDY,episode_id=scene["id"],roi=roi,semantic=semantic.summary(),
                heatmap_limit=heatmap_limit,prediction_archive="attribution.h5",natural_low_activity_onset_evaluated=True,
                automatic_object_tracking=False,token_archive_scope="pre-upsampling float32 margins; dense AMP interpolation residual is summarized separately")
            save(staging/"metrics.json",summary)
            timing = verify_video_timestamps(video,stamps,scene["end_us"])
        if sha256_file(plan_path) != plan_sha or bound_assets(plan) != assets:
            raise ValueError("Attribution sources changed during inference")
        files = {name:sha256_file(staging/name) for name in ("comparison.mp4","frames.csv","metrics.json","attribution.h5")}
        save(staging/"manifest.json",dict(study=STUDY,version=1,episode_id=scene["id"],scene=scene,plan_sha256=plan_sha,
            models=identities,files=files,timing=timing,heatmap_limit=heatmap_limit,roi=roi,
            state_policy="continuous from sequence start; matched h/c reset once before reset_input_us",
            label_scope="InternImage pseudo labels; fixed ROI not instance tracking; recurrent branch not pure past memory"))
        (staging/"_SUCCESS").write_text("All native inputs, same-head branch reconstructions, exact masks and timestamps verified.\n")
        if output.exists():
            raise FileExistsError(f"Attribution output appeared; preserving both attempts: {output}")
        staging.rename(output)
        progress.report("completed",force=True)
        if args.worker_result:
            save(args.worker_result,dict(episode_id=scene["id"],run=str(output)))
        print(f"Completed branch attribution: {output/'comparison.mp4'}",flush=True)
    except BaseException as error:
        if staging.exists():
            save(staging/"_FAILED.json",dict(error=type(error).__name__,message=str(error),partial=str(staging)))
        progress.report("failed; partial attribution preserved",force=True,partial=str(staging))
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--episode",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--worker-status",type=Path)
    p.add_argument("--worker-result",type=Path)
    p.add_argument("--parent-lock-fd",type=int)
    p.add_argument("--font",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    return p


if __name__ == "__main__":
    render(parser().parse_args())
