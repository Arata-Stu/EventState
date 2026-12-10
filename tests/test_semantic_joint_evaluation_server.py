"""Tiny CPU fixtures for joint inference/metrics; learning-server execution only."""
from contextlib import closing
import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from event_state.activity_quantiles import canonical_sha256
from event_state.evaluation import semantic_joint_evaluation as evaluation
from event_state.segmentation.head import EventStateSegmentationHead
from tools import eval_m3ed_semantic_joint as worker
from tools.semantic_joint_protocol import make_arms


def selected(sequence="fixture",episode_id="fixture_episode"):
    return dict(id=episode_id,sequence=sequence,timestamps_us=[40000,80000,120000],
        start_us=40000,end_us=160000,duration_us=120000,frames=3,terminal_hold_us=40000,
        warmup_frames_before_start=0,q1_start_us=40000,q1_end_us=80000,reset_input_us=80000)


def test_natural_roi_recovery_measures_false_car_persistence_without_car_gt():
    scene=selected();meter=evaluation.NaturalEpisodeMetrics(scene,"fixture","keep",roi=(0,0,1,1))
    predicted=np.full((2,2),8,dtype=np.uint8)
    for stamp in scene["timestamps_us"]:
        target=np.full((2,2),8 if stamp<=80000 else 5,dtype=np.uint8)
        meter.update(stamp,stamp-40000,dict(continuous=predicted,onset_reset=predicted),target)
    result=meter.summary();key="fixture_h_keep"
    recovery=result["roi"]["groups"]["recovery"]["metrics"][key]
    assert recovery["car_gt_pixels"]==0 and recovery["car_recall"] is None
    assert recovery["noncar_gt_pixels"]==1 and recovery["car_false_positive_rate"]==1.
    assert result["full_frame"]["groups"]["q1"]["metrics"][key]["car_recall"]==1.


class TinyRecurrent(nn.Module):
    def forward(self,z,state=None):
        value=z if state is None else z+.7*state
        return value,value


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor(1.))
        self.temporal_model=nn.Module();self.temporal_model.after_blocks=(12,)
        self.temporal_model.stages=nn.ModuleList([TinyRecurrent()]);self.temporal_model.skip_scale=nn.Parameter(torch.tensor(1.))
        self.event_encoder=SimpleNamespace(patch_size=16);self.calls=0
    def forward(self,events,state=None):
        self.calls+=1
        z=(events.mean()*self.weight).expand(1,1,22*40,384)
        u,carried=self.temporal_model.stages[0](z,None if state is None else state[0])
        return dict(z=z,h=z+self.temporal_model.skip_scale*u,state=(carried,))


def frame(index):
    return dict(sequence_name="fixture",timestamp=index*40000,previous_timestamp=(index-1)*40000,
        frame_index=index,event_count=5,events=torch.full((3,360,640),.2))


def backend_payload(tmp_path):
    model=TinyModel();head=EventStateSegmentationHead(in_channels=384,num_classes=11,output_size=(352,640),head_type="linear")
    with torch.no_grad():
        head.classifier.weight.zero_();head.classifier.bias.fill_(-10)
        head.classifier.weight[8,0,0,0]=1.;head.classifier.bias[8]=-.45;head.classifier.bias[5]=0.
    payload=dict(config=dict(dataset=dict(representation=dict(normalize_mean=[0.]*3,normalize_std=[1.]*3)),model=dict(event_encoder={})),
        model=model.state_dict(),head=head.state_dict(),head_config=dict(head_type="linear",in_channels=384,num_classes=11,label_size=[352,640]))
    plan=dict(paths=dict(prepared_root=str(tmp_path),target_root=str(tmp_path)),project_root=str(tmp_path),split=dict(validation=["fixture"]))
    return payload,plan


def test_shared_encoder_reset_matches_native_and_each_policy_has_its_own_history(tmp_path,monkeypatch):
    import event_state.segmentation.joint_training as training
    monkeypatch.setattr(training,"build_joint_model",lambda cfg,device:TinyModel().to(device))
    payload,plan=backend_payload(tmp_path)
    with closing(evaluation.JointSemanticBackend(payload,plan,"keep",device="cpu")) as backend:
        first=backend.step(frame(1))
        assert np.all(first["continuous"]==5) and np.all(first["frame_reset"]==5)
        assert backend.model.calls==2  # one main encoder plus one equivalence audit, once per sequence
        second=backend.step(frame(2),onset_active=True,reset_onset=True)
        assert backend.model.calls==3
        assert np.all(second["continuous"]==8) and np.all(second["frame_reset"]==5)
        assert np.all(second["onset_reset"]==5)
        third=backend.step(frame(3),onset_active=True)
        assert np.all(third["onset_reset"]==8)
        assert not torch.equal(backend.state[0],backend.onset_state)
        with pytest.raises(ValueError,match="contiguous"):
            backend.step(frame(5))


def test_reset_trained_backend_never_carries_state_between_native_windows(tmp_path,monkeypatch):
    import event_state.segmentation.joint_training as training
    monkeypatch.setattr(training,"build_joint_model",lambda cfg,device:TinyModel().to(device))
    payload,plan=backend_payload(tmp_path)
    with closing(evaluation.JointSemanticBackend(payload,plan,"reset",device="cpu")) as backend:
        for index in range(1,4):
            result=backend.step(frame(index))
            assert set(result)=={"frame_reset"} and np.all(result["frame_reset"]==5)
            assert backend.state is None and backend.onset_state is None
        assert backend.model.calls==3


class Index:
    groups=evaluation.GROUPS[1:]
    identity=dict(source_contract=dict(dataset="m3ed"),reference=dict(sequences=["train"]),manifest_sha256="fixture")
    def __init__(self,sequences):
        self.rows={(s,t):dict(sequence=s,timestamp=t,previous_timestamp=t-40000,event_count=5,window_us=40000,
            event_rate_hz=125.,group="p00_20") for s in sequences for t in (40000,80000,120000)}
    def timestamps(self,sequence):return tuple(sorted(t for s,t in self.rows if s==sequence))
    def lookup(self,sequence,stamp):return self.rows[sequence,stamp]


def test_full_metrics_target_digest_matches_int64_source_and_supports_zero_classes():
    index=Index(["fixture"]);keys=[("fixture",40000),("fixture",120000)]
    meter=evaluation.FullValidationMetrics(index,keys,"fixture E1 Encoder＋LSTM",("continuous","frame_reset"))
    target=np.asarray([[8,8],[5,255]],dtype=np.uint8);good=np.asarray([[8,5],[8,0]],dtype=np.uint8)
    for sequence,stamp in keys:meter.update(sequence,stamp,dict(continuous=good,frame_reset=good),target)
    report=meter.summary()
    a=report["policies"]["continuous"];b=report["policies"]["frame_reset"]
    assert a["activity_evaluation"]["samples_targets_sha256"]==b["activity_evaluation"]["samples_targets_sha256"]
    raw=target.astype(np.int64);digest=hashlib.sha256(str(raw.shape).encode()+raw.tobytes()).hexdigest()
    expected=hashlib.sha256(json.dumps([[s,t,digest] for s,t in keys],separators=(",",":")).encode()).hexdigest()
    assert report["support"]["samples_targets_sha256"]==expected
    assert a["groups"]["all"]["frames"]==2 and a["groups"]["all"]["car_recall"]==.5
    assert a["groups"]["all"]["car_false_positive_rate"]==1.
    assert a["groups"]["p80_100"]["mIoU"] is None
    assert a["groups"]["all"]["class_IoU_by_name"]["car"]==pytest.approx(1/3)
    assert a["groups"]["all"]["car_precision"]==.5
    assert all(v is None for v in a["groups"]["p80_100"]["class_IoU_by_name"].values())


@pytest.mark.parametrize("condition", ("keep", "ce_keep", "ce_reset", "weighted_keep", "weighted_reset"))
def test_complete_evaluation_processes_unlabeled_inputs_and_exact_episode_support(tmp_path,monkeypatch,condition):
    import event_state.dense.source as source
    import event_state.activity_reporting as reporting
    sequences=["seq_a","seq_b"];index=Index(sequences)
    keep=condition.endswith("keep")
    scenes=[selected(s,"episode_"+s) for s in sequences]
    for s in sequences:
        (tmp_path/s).mkdir();(tmp_path/s/"metadata.json").write_text("{}")
    targets={s:{40000:np.full((2,2),8,np.uint8),120000:np.full((2,2),5,np.uint8)} for s in sequences}
    class Targets:
        def labeled_timestamps(self,s):return frozenset(targets[s])
        def get(self,s,t):return targets[s].get(t)
    class Backend:
        prepared_root=tmp_path;cfg=None;targets=Targets()
        def __init__(self):self.calls=[]
        def reset(self):pass
        def step(self,frame,**kwargs):
            self.calls.append((frame["sequence_name"],frame["timestamp"],kwargs))
            prediction=np.full((2,2),8,np.uint8)
            return dict(frame_reset=prediction,**({"continuous":prediction} if keep else {}),
                **({"onset_reset":prediction} if kwargs["onset_active"] else {}))
    def prepared(root,sequence,cfg,dataset):
        for i,t in enumerate(index.timestamps(sequence),1):
            yield dict(sequence_name=sequence,frame_index=i,timestamp=t,previous_timestamp=t-40000,event_count=5)
    monkeypatch.setattr(source,"prepared_frames",prepared);monkeypatch.setattr(reporting,"validate_activity_source",lambda *args:None)
    keys=[(s,t) for s in sequences for t in targets[s]]
    digest={s:{t:hashlib.sha256(str(v.astype(np.int64).shape).encode()+v.astype(np.int64).tobytes()).hexdigest() for t,v in targets[s].items()} for s in sequences}
    hashes=dict(samples_sha256=canonical_sha256(sorted(keys)),
        samples_targets_sha256=hashlib.sha256(json.dumps(sorted([[s,t,digest[s][t]] for s,t in keys]),separators=(",",":")).encode()).hexdigest(),
        activity_assignments_sha256=canonical_sha256([[s,t,125.,"p00_20"] for s,t in sorted(keys)]),
        validity_support_sha256=canonical_sha256([[s,t,4] for s,t in sorted(keys)]))
    arm=(dict(condition_id="fixture",label="E1 Encoder＋LSTM") if condition=="keep" else
         dict(make_arms(True)[condition],condition_id="fixture"))
    plan=dict(split=dict(validation=sequences),arms={condition:arm},
        scenes=scenes,fixed_rois={s:[0,0,1,1] for s in sequences},source=dict(receipt=dict(comparison_hashes=hashes)))
    stream=io.StringIO();backend=Backend();progress=worker.Progress(None,6,"fixture")
    result=worker.evaluate(plan,condition,backend,index,progress,csv.DictWriter(stream,fieldnames=worker.columns(condition)))
    rows=list(csv.DictReader(io.StringIO(stream.getvalue())))
    assert result["native_inputs_total"]==6 and result["scored_frames"]==4 and len(rows)==6
    assert [v[1] for v in backend.calls]==[40000,80000,120000]*2
    assert rows[1]["gt_available"]=="False" and rows[1]["frame_reset_full_frame_mIoU"]==""
    assert rows[1]["onset_reset_before_this_input"]==str(keep)
    requested=("continuous","frame_reset") if keep else ("frame_reset",)
    assert set(result["full_validation"]["policies"])==set(requested)
    for policy in requested:
        for group in evaluation.GROUPS:
            metrics=result["full_validation"]["policies"][policy]["groups"][group]
            assert set(metrics["class_IoU_by_name"])==set(evaluation.CLASS_NAMES)
    for episode in result["episodes"].values():
        assert episode["full_frame"]["processed_frames"]==3
        key="fixture_h_keep" if keep else "fixture_h_frame_reset"
        assert episode["roi"]["groups"]["recovery"]["metrics"][key]["car_false_positive_rate"]==1.
