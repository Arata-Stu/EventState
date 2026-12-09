"""Small CPU numerical/archive/media fixtures; execute on the learning server only."""
from contextlib import ExitStack, closing
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
import pytest

from tools import render_sequence_branch_episode as renderer
from tools.render_sequence_retention_episode import PredictionArchive, READOUTS


def scene():
    return dict(id="fixture",sequence="car_urban_day_ucity_small_loop",kind="natural Q1",
        timestamps_us=[40000,80000,120000],start_us=40000,end_us=160000,duration_us=120000,
        frames=3,terminal_hold_us=40000,warmup_frames_before_start=0,
        q1_start_us=40000,q1_end_us=120000,reset_input_us=80000)


def row(stamp):
    return dict(sequence=scene()["sequence"],timestamp=stamp,previous_timestamp=stamp-40000,
        event_count=5,window_us=40000,event_rate_hz=125.,group="p00_20")


def attributed(shape=(32,48), value=8):
    scalars=dict(z=1.,memory=1.,bias=.25,total_fp32=2.25,rounding=.01,amp=-.02,actual=2.24)
    terms={name:np.full(shape,v,dtype=np.float32) for name,v in scalars.items()}
    return dict(margins=terms,token_terms={k:np.full((shape[0]//16,shape[1]//16),v,np.float32) for k,v in scalars.items()},
        predictions={k:np.full(shape,value,dtype=np.uint8) for k in ("actual","fp32","reconstructed","z_same_head")},
        validation=dict(reconstruction_matches_actual=True,numeric_reconstruction_max_abs=0.,
            numeric_reconstruction_argmax_disagreement=0.,native_h_identity_max_abs=0.,
            fp32_reconstruction_max_abs=0.,fp32_reconstruction_mean_abs=0.,fp32_reconstruction_argmax_disagreement=0.,
            feature_rounding_logits_max_abs=.01,amp_logits_max_abs=.02,actual_vs_fp32_argmax_disagreement=0.),alpha=-.75)


def values(shape=(32,48), value=8):
    return {c:{p:attributed(shape,value) for p in renderer.POLICIES} for c in renderer.CONDITIONS}


def test_region_support_missing_labels_and_signed_means_are_not_clipped():
    target=np.asarray([[8,5],[255,8]],dtype=np.uint8)
    masks=renderer.region_masks(target,target.shape,(0,0,1,2))
    attribution=attributed((2,2));attribution["margins"]["z"][:]=[[20,-10],[500,-4]]
    attribution["margins"]["total_fp32"][:]=attribution["margins"]["z"]+1.25
    attribution["margins"]["actual"][:]=attribution["margins"]["total_fp32"]-.01
    result=renderer.frame_region_stats(attribution,target,masks,8.)
    assert result["all_valid"]["support"]==3
    assert result["all_valid"]["means"]["z"]==2.
    assert result["gt_car"]["means"]["z"]==8.
    assert result["roi_valid"]["support"]==result["roi_car"]["support"]==1
    assert result["roi_car"]["means"]["z"]==20.
    absent=renderer.frame_region_stats(attribution,None,renderer.region_masks(None,target.shape,None),8.)
    assert all(v["support"]==0 and all(m is None for m in v["means"].values()) for v in absent.values())


def test_summary_weights_pixel_support_instead_of_averaging_frame_means():
    selected=scene();metrics=renderer.BranchMetrics(selected)
    for index,stamp in enumerate(selected["timestamps_us"]):
        support=(1,3,0)[index];mean=(10,0,0)[index]
        regions={r:dict(support=support,sums={t:mean*support for t in renderer.TERMS},
            car_gt=support,car_tp=support,car_to_road=0,heatmap_clipped=dict(z=0,memory=0)) for r in renderer.REGIONS}
        metrics.update(stamp,{"model_keep":dict(regions=regions,validation=dict(check=True))})
    result=metrics.summary()
    assert result["groups"]["all"]["regions"]["gt_car"]["series"]["model_keep"]["means"]["z"]==2.5
    assert result["groups"]["q1"]["regions"]["gt_car"]["series"]["model_keep"]["support"]==3
    assert result["numerical_validation"]["model_keep"]["check"]["mean_over_frames"]==1.


def test_archive_preserves_native_float32_terms_and_exact_masks(tmp_path):
    path=tmp_path/"attribution.h5";selected=scene();data=values()
    target=np.full((32,48),8,dtype=np.uint8)
    with closing(renderer.AttributionArchive(path,selected,target.shape,models={},roi=None)) as archive:
        for n,stamp in enumerate(selected["timestamps_us"]):
            archive.append(stamp,row(stamp),data,None if n==1 else target)
        archive.finish()
    with h5py.File(path,"r") as stored:
        assert bool(stored.attrs["complete"])
        assert stored["timestamps_us"][:].tolist()==selected["timestamps_us"]
        assert stored["gt_available"][:].tolist()==[True,False,True]
        assert np.all(stored["target"][1]==255)
        for c in renderer.CONDITIONS:
            for p in renderer.POLICIES:
                assert stored[f"predictions/{c}/{p}"].dtype==np.dtype("u1")
                for term in renderer.TERMS:
                    item=stored[f"token_terms/{c}/{p}/{term}"]
                    assert item.shape==(3,2,3) and item.dtype==np.dtype("f4")
                    np.testing.assert_array_equal(item[:],np.stack([data[c][p]["token_terms"][term]]*3))


def original_archive(path, selected, shape=(352,640)):
    path.mkdir()
    with closing(PredictionArchive(path/"predictions.h5",selected,shape,models={})) as archive:
        data={c:{r:np.full(shape,8,dtype=np.uint8) for r in READOUTS} for c in renderer.CONDITIONS}
        for stamp in selected["timestamps_us"]:
            target=None if stamp==120000 else np.full(shape,8,dtype=np.uint8)
            archive.append(stamp,row(stamp),data,target)
        archive.finish()


def test_reference_archive_checks_native_gt_but_reports_prediction_differences(tmp_path):
    selected=scene();directory=tmp_path/"original"
    original_archive(directory,selected,(32,48))
    plan=dict(source_runs={selected["id"]:dict(run=str(directory))})
    with closing(renderer.ReferenceArchive(plan,selected,(32,48))) as reference:
        data=values();data[renderer.CONDITIONS[0]]["keep"]["predictions"]["actual"][0,0]=5
        target=np.full((32,48),8,dtype=np.uint8)
        reference.compare(40000,row(40000),data,target)
        diagnostic=data[renderer.CONDITIONS[0]]["keep"]["validation"]
        assert diagnostic["source_reference_different_pixels"]==1
        assert diagnostic["source_reference_total_pixels"]==32*48
        assert diagnostic["source_reference_disagreement"]==1/(32*48)
        bad=target.copy();bad[0,0]=5
        with pytest.raises(ValueError,match="target pixels"):
            reference.compare(80000,row(80000),values(),bad)


def setup_render(tmp_path):
    selected=scene();prepared=tmp_path/"prepared"
    (prepared/selected["sequence"]).mkdir(parents=True)
    (prepared/selected["sequence"]/"metadata.json").write_text("{}")
    original=tmp_path/"original";original_archive(original,selected)
    plan=dict(study=renderer.STUDY,models={c:{"h":dict(condition=c),"z":dict(condition=c)} for c in renderer.CONDITIONS},
        scenes=[selected],activity_manifest="activity.json",activity_manifest_sha256="activity-id",data_root=str(tmp_path),
        project_root=str(tmp_path),source_summary="summary.json",source_summary_sha256="unused",
        source_runs={selected["id"]:dict(run=str(original))},fixed_rois={selected["sequence"]:[330,245,390,305]},heatmap_limit=8.)
    path=tmp_path/"plan.json";path.write_text(json.dumps(plan))
    args=SimpleNamespace(plan=path,episode=selected["id"],output=tmp_path/"render-run",
        worker_status=tmp_path/"status.json",worker_result=tmp_path/"result.json",parent_lock_fd=None,font=None,device="cpu")
    records=[row(t) for t in selected["timestamps_us"]]
    frames=[dict(timestamp=r["timestamp"],previous_timestamp=r["previous_timestamp"],sequence_name=selected["sequence"],
        frame_index=i+1,events=None,event_count=5) for i,r in enumerate(records)]
    activity=SimpleNamespace(identity=dict(manifest_sha256="activity-id",cutpoints=[dict(event_rate_hz=v) for v in (1,2,3,4)]),
        timestamps=lambda sequence:selected["timestamps_us"],lookup=lambda sequence,stamp:row(stamp))
    class Backend:
        frame_size=(352,640)
        prepared_root=prepared
        cfg=SimpleNamespace(dataset=SimpleNamespace(representation=SimpleNamespace(normalize_mean=[0.]*3,normalize_std=[1.]*3)))
        def __init__(self,receipts,project_root,**kwargs):self.identity=dict(condition=receipts["h"]["condition"])
        def ground_truth(self,sequence,stamp):return None if stamp==120000 else np.full(self.frame_size,8,dtype=np.uint8)
        def close(self):pass
    class Panels:
        def __init__(self,*args,**kwargs):pass
        def draw(self,**kwargs):return Image.new("RGB",(6,6),"blue")
    def replay(backends,frames,records,scene):
        for frame,r in zip(frames,records):yield frame,r,values((352,640))
    patches=[patch("event_state.activity_quantiles.ActivityIndex.load",return_value=activity),
        patch("event_state.activity_reporting.validate_activity_source"),
        patch("event_state.dense.source.prepared_frames",return_value=iter(frames)),
        patch("event_state.evaluation.sequence_branch_attribution.BranchAttributionBackend",Backend),
        patch("event_state.evaluation.sequence_branch_panels.BranchPanels",Panels),
        patch("tools.render_activity_comparison.cjk_font",return_value="unused-font"),
        patch("tools.render_activity_comparison.rgb_frame",return_value=np.zeros((352,640,3),dtype=np.uint8)),
        patch("tools.render_activity_comparison.event_frame",return_value=np.zeros((352,640,3),dtype=np.uint8)),
        patch.object(renderer,"replay_attributions",side_effect=replay),patch.object(renderer,"bound_assets",return_value={}),
        patch.object(renderer,"ffmpeg_executable",return_value="unused-ffmpeg"),
        patch.object(renderer,"verify_video_timestamps",return_value=dict(verified=True,original_frames=3))]
    return args,patches


def test_complete_render_atomically_publishes_every_native_diagnostic(tmp_path):
    args,patches=setup_render(tmp_path)
    def encode(executable,output,timestamps,end,size,frames):
        assert len(list(frames))==3
        assert not args.output.exists()
        Path(output).write_bytes(b"synthetic-video")
    with ExitStack() as stack:
        for context in patches:stack.enter_context(context)
        stack.enter_context(patch.object(renderer,"encode_native_video",side_effect=encode))
        renderer.render(args)
    assert (args.output/"_SUCCESS").is_file()
    manifest=renderer.read(args.output/"manifest.json")
    assert set(manifest["files"])=={"comparison.mp4","frames.csv","metrics.json","attribution.h5"}
    assert all(renderer.sha256_file(args.output/name)==digest for name,digest in manifest["files"].items())
    summary=renderer.read(args.output/"metrics.json")
    assert summary["episode_id"]==scene()["id"] and summary["processed_frames"]==3
    with (args.output/"frames.csv").open() as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==3 and rows[1]["reset_before_this_input"]=="True"
    assert rows[2]["E1_b12_skip_seq16_keep_gt_car_z_mean"]==""
    assert rows[0]["E1_b12_skip_seq16_keep_gt_car_z_mean"]=="1.0"
    assert rows[0]["E1_b12_skip_seq32_onset_reset_validation_source_reference_disagreement"]=="0.0"


def test_failed_video_preserves_partial_and_never_publishes_success(tmp_path):
    args,patches=setup_render(tmp_path)
    def encode(*args):raise RuntimeError("synthetic encoding failure")
    with ExitStack() as stack:
        for context in patches:stack.enter_context(context)
        stack.enter_context(patch.object(renderer,"encode_native_video",side_effect=encode))
        with pytest.raises(RuntimeError,match="synthetic encoding"):
            renderer.render(args)
    assert not args.output.exists()
    partial=list(args.output.parent.glob(".render-run.partial-*"))
    assert len(partial)==1 and (partial[0]/"_FAILED.json").is_file()
    assert not (partial[0]/"_SUCCESS").exists()
