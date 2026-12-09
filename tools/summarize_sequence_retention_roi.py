#!/usr/bin/env python3
"""Recompute fixed-ROI scene/car-class pixel metrics from lossless predictions.

No model or GPU is used. A fixed image rectangle is not an object trajectory;
the output does not measure same-object retention or tracking accuracy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics, NUM_CLASSES, IGNORE_INDEX, validate_roi


def resolve_predictions(review_root, episode):
    root=Path(review_root).expanduser().resolve(strict=True)
    if not episode or Path(episode).name!=episode or episode in (".",".."):
        raise ValueError("Episode must be a single scene ID or sequence directory name")
    locations=[root/"runs"/episode,root/episode]
    manifests=[path for location in locations if location.is_dir() for path in location.glob("**/manifest.json")]
    if not manifests:
        manifests=list(root.glob("**/manifest.json"))
    candidates=[]
    plan_sha=_sha(root/"plan.json") if (root/"plan.json").is_file() else None
    for manifest_path in manifests:
        try:
            manifest=json.loads(manifest_path.read_text())
        except (OSError,ValueError):
            continue
        if (manifest.get("episode_id")!=episode and manifest.get("scene",{}).get("sequence")!=episode
                or not (manifest_path.parent/"_SUCCESS").is_file()):
            continue
        source=manifest_path.parent/"predictions.h5"
        if (manifest.get("study")!="sequence_retention_review" or manifest.get("version")!=1
                or plan_sha is not None and manifest.get("plan_sha256")!=plan_sha
                or not source.is_file() or manifest.get("files",{}).get("predictions.h5")!=_sha(source)):
            raise ValueError("Completed review manifest or lossless prediction hash differs from its sources")
        candidates.append(source)
    if len(candidates)!=1:
        raise ValueError(f"Expected one completed, verified predictions.h5 for {episode}; found {len(candidates)}. "
                         "Use a completed render directory as --review-root to disambiguate multiple attempts.")
    result=candidates[0].resolve(strict=True)
    if not result.is_relative_to(root):
        raise ValueError("Prediction file must remain inside the requested review root")
    return result


def _sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def summarize_h5(path,roi):
    """Read one native frame at a time; optional dependencies load only here."""
    import h5py
    import numpy as np

    path=Path(path).expanduser().resolve(strict=True)
    before=path.stat()
    with h5py.File(path,"r") as source:
        scene=json.loads(source.attrs["scene_json"])
        timestamps=[int(v) for v in source["timestamps_us"][:]]
        starts=[int(v) for v in source["window_start_us"][:]]
        available=[bool(v) for v in source["gt_available"][:]]
        target=source["target"]
        if (target.ndim!=3 or target.dtype!=np.dtype("uint8") or target.shape[0]!=len(timestamps)
                or source["timestamps_us"].dtype.kind not in "iu" or source["window_start_us"].dtype.kind not in "iu"
                or source["gt_available"].dtype!=np.dtype("bool")
                or timestamps!=scene["timestamps_us"] or len(starts)!=len(timestamps) or len(available)!=len(timestamps)):
            raise ValueError("Prediction target, GT availability, or native timeline has a different shape")
        x0,y0,x1,y1=validate_roi(roi,target.shape[2],target.shape[1])
        predictions={}
        for condition,group in source["predictions"].items():
            if set(group)!={"z","h_keep","h_onset_reset"}:
                raise ValueError("Each condition needs z, h_keep and h_onset_reset predictions")
            for readout,array in group.items():
                if array.dtype!=np.dtype("uint8") or array.shape!=target.shape:
                    raise ValueError("Prediction shape or dtype differs from native target")
                predictions[condition+"_"+readout]=array
        if len(predictions)!=6:
            raise ValueError("Expected both conditions and all six lossless prediction readouts")
        metrics=EpisodeMetrics(predictions,scene)
        for index,(timestamp,start,has_gt) in enumerate(zip(timestamps,starts,available)):
            label=target[index,y0:y1,x0:x1]
            invalid=(label!=IGNORE_INDEX)&(label>=NUM_CLASSES)
            if np.any(invalid) or not has_gt and np.any(label!=IGNORE_INDEX):
                raise ValueError("Unexpected 11-class label or non-ignored target on missing-GT frame")
            valid=label!=IGNORE_INDEX
            masks={key:array[index,y0:y1,x0:x1] for key,array in predictions.items()}
            if any(np.any(mask>=NUM_CLASSES) for mask in masks.values()):
                raise ValueError("Prediction must contain only native class IDs 0..10")
            confusions={key:np.bincount(NUM_CLASSES*label[valid].astype(np.int64)+mask[valid],
                          minlength=NUM_CLASSES**2).reshape(NUM_CLASSES,NUM_CLASSES).tolist()
                        for key,mask in masks.items()}
            disagreements={condition:int(np.count_nonzero(valid & (masks[condition+"_h_keep"]!=masks[condition+"_h_onset_reset"])))
                           for condition in metrics.conditions}
            metrics.update(timestamp,start,confusions=confusions,disagreements=disagreements,
                           valid_pixels=int(np.count_nonzero(valid)),gt_available=has_gt)
        report=metrics.summary()
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("Prediction file changed while fixed-ROI metrics were computed")
    source_sha=_sha(path)
    final=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(final.st_size,final.st_mtime_ns):
        raise ValueError("Prediction file changed while its provenance digest was computed")
    report.update(roi=dict(x0=x0,y0=y0,x1=x1,y1=y1,coordinate_space="native semantic image pixels",
        convention="half-open [x0,x1) by [y0,y1), fixed across frames; no tracking"),
        source_predictions=str(path),source_predictions_sha256=source_sha,scene=scene)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root",type=Path,required=True)
    parser.add_argument("--episode",required=True)
    parser.add_argument("--roi",type=int,nargs=4,required=True,metavar=("X0","Y0","X1","Y1"))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(argv)
    path=resolve_predictions(args.review_root,args.episode)
    destination=args.output or path.with_name("roi_"+"_".join(map(str,args.roi))+".json")
    destination=destination.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Preserving an existing ROI report: {destination}; choose another --output")
    report=summarize_h5(path,args.roi)
    with destination.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(f"Fixed-ROI scene/car-class pixel metrics: {destination}")
    print("This fixed rectangle does not track an object or measure same-object retention time.")
    return 0


if __name__=="__main__":
    sys.exit(main())
