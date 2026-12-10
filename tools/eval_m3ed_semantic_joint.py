#!/usr/bin/env python3
"""Evaluate fixed-final joint Semantic checkpoints over every native val input."""
import argparse
from collections import deque
from contextlib import closing
import csv
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from event_state.dense.protocol import sha256_file
from event_state.evaluation.semantic_joint_evaluation import (
    COUNT_FIELDS, SEMANTIC_FIELDS, FullValidationMetrics, JointSemanticBackend,
    NaturalEpisodeMetrics, policies, semantic_metrics, validate_payload,
)
from tools.semantic_joint_protocol import (
    CLASS_NAMES, WORKER_CONDITIONS, arm_policy, read, save, validate_plan, verify_plan_files,
)

JST=timezone(timedelta(hours=9))


class Progress:
    def __init__(self,path,total,label):
        self.path,self.total,self.label=path,total,label
        self.completed=0;self.phase=None;self.next_report=0.;self.samples=deque(maxlen=10)
    def report(self,phase,*,force=False,**extra):
        now=time.time()
        if phase!=self.phase:self.phase=phase;self.samples.clear();self.next_report=0.
        if not force and now<self.next_report:return
        self.next_report=now+30
        data=dict(phase=phase,pid=os.getpid(),gpu=os.environ.get("CUDA_VISIBLE_DEVICES",""),
            completed_inputs=self.completed,total_inputs=self.total,remaining_cache_bytes=0,condition_label=self.label,**extra)
        if phase=="full validation native inference":
            self.samples.append((now,self.completed))
            started,count=self.samples[0]
            if self.completed>count:
                seconds=max(0.,(self.total-self.completed)*(now-started)/(self.completed-count))
                data["remaining_seconds"]=seconds
        if self.path:save(self.path,data)
        suffix="残り時間を計測中（初期照合・最終書出しは別）"
        if "remaining_seconds" in data:
            seconds=data["remaining_seconds"];end=datetime.fromtimestamp(now+seconds,JST)
            suffix=f"現在工程の概算残り{seconds/3600:.2f}時間、終了目安{end:%m/%d %H:%M} JST"
        print(f"[{self.label}] {phase} | 入力{self.completed:,}/{self.total:,} | {suffix}",flush=True)


def columns(condition):
    fields=["condition_id","sequence","source_timestamp_us","window_start_us","frame_index","event_count",
        "event_rate_hz","activity_group","gt_available","episode_id","episode_phase","elapsed_since_onset_s","onset_reset_before_this_input"]
    requested=(*policies(condition),"onset_reset") if "continuous" in policies(condition) else policies(condition)
    for policy in requested:
        for region in ("full_frame","roi"):
            fields.extend(f"{policy}_{region}_{name}" for name in (*SEMANTIC_FIELDS,*COUNT_FIELDS))
    return fields


def episode_phase(scene,stamp):
    if stamp<=scene["q1_start_us"]:return "prefix"
    return "q1" if stamp<=scene["q1_end_us"] else "recovery"


def check_support(full,plan):
    expected=plan["source"]["receipt"]["comparison_hashes"]
    for name,value in full["support"].items():
        if value!=expected[name]:
            raise ValueError(f"Joint evaluation sample/target/activity support differs from the source: {name}")


def evaluate(plan,condition,backend,index,progress,table):
    from event_state.activity_reporting import validate_activity_source
    from event_state.dense.source import prepared_frames
    training_policy=arm_policy(plan,condition)
    requested=policies(training_policy)
    condition_id=plan["arms"][condition]["condition_id"]
    label=condition_id+" "+plan["arms"][condition]["label"]
    sequences=plan["split"]["validation"]
    expected_keys=[]
    native_counts={}
    for sequence in sequences:
        stamps=index.timestamps(sequence)
        available=backend.targets.labeled_timestamps(sequence)
        if not available or not available<=set(stamps):
            raise ValueError("Semantic labels are empty or outside the native activity timeline")
        expected_keys.extend((sequence,stamp) for stamp in sorted(available))
        native_counts[sequence]=len(stamps)
    full=FullValidationMetrics(index,expected_keys,label,requested)
    scenes={scene["sequence"]:scene for scene in plan["scenes"]}
    if len(scenes)!=len(plan["scenes"]) or set(scenes)!=set(sequences):
        raise ValueError("Joint evaluation needs exactly the two archived val episodes")
    episodes={scene["id"]:NaturalEpisodeMetrics(scene,condition_id,training_policy,
        roi=plan.get("fixed_rois",{}).get(sequence)) for sequence,scene in scenes.items()}
    table.writeheader()
    consumed={}
    for sequence in sequences:
        backend.reset()
        timeline=index.timestamps(sequence)
        metadata=read(backend.prepared_root/sequence/"metadata.json")
        validate_activity_source(index,sequence,metadata)
        scene=scenes[sequence]
        selected=set(scene["timestamps_us"])
        count=0
        for frame in prepared_frames(backend.prepared_root,sequence,backend.cfg,"m3ed"):
            stamp,previous=int(frame["timestamp"]),int(frame["previous_timestamp"])
            if count>=len(timeline) or stamp!=timeline[count]:
                raise ValueError("Native prepared validation inputs differ from the complete activity timeline")
            row=index.lookup(sequence,stamp)
            if (row["previous_timestamp"]!=previous or row["event_count"]!=frame["event_count"]
                    or row["window_us"]!=stamp-previous):
                raise ValueError("Native evaluation event clock/count differs from the shared activity manifest")
            target=backend.targets.get(sequence,stamp)
            labeled=target is not None
            in_episode=stamp in selected
            if stamp==scene["reset_input_us"] and previous!=scene["q1_start_us"]:
                raise ValueError("Natural onset-reset does not begin at the exact physical Q1 boundary")
            onset_active=training_policy=="keep" and scene["reset_input_us"]<=stamp<scene["end_us"]
            result=backend.step(frame,predict=labeled or in_episode,onset_active=onset_active,
                reset_onset=onset_active and stamp==scene["reset_input_us"])
            frame_metrics={}
            if labeled:
                frame_metrics=full.update(sequence,stamp,{p:result[p] for p in requested},target)
            episode_metrics=None
            if in_episode:
                if training_policy=="keep" and "onset_reset" not in result:
                    if stamp>=scene["reset_input_us"]:raise ValueError("Missing the active onset-reset prediction")
                    result["onset_reset"]=result["continuous"]
                episode_metrics=episodes[scene["id"]].update(stamp,previous,result,target)
            output=dict(condition_id=condition_id,sequence=sequence,source_timestamp_us=stamp,window_start_us=previous,
                frame_index=int(frame["frame_index"]),event_count=int(frame["event_count"]),
                event_rate_hz=row["event_rate_hz"],activity_group=row["group"],gt_available=labeled,
                episode_id=scene["id"] if in_episode else "",episode_phase=episode_phase(scene,stamp) if in_episode else "",
                elapsed_since_onset_s=(stamp-scene["q1_start_us"])/1e6 if in_episode else "",
                onset_reset_before_this_input=bool(onset_active and stamp==scene["reset_input_us"]))
            for policy,metrics in frame_metrics.items():
                output.update({f"{policy}_full_frame_{name}":metrics[name] for name in (*SEMANTIC_FIELDS,*COUNT_FIELDS)})
            if episode_metrics is not None:
                for policy,metrics in episode_metrics["full_frame"].items():
                    output.update({f"{policy}_full_frame_{name}":metrics[name] for name in (*SEMANTIC_FIELDS,*COUNT_FIELDS)})
                if episode_metrics["roi"] is not None:
                    for policy,metrics in episode_metrics["roi"].items():
                        output.update({f"{policy}_roi_{name}":metrics[name] for name in (*SEMANTIC_FIELDS,*COUNT_FIELDS)})
            table.writerow(output)
            count+=1;progress.completed+=1
            progress.report("full validation native inference",sequence=sequence)
        if count!=native_counts[sequence]:raise ValueError("Validation inference ended before the final native input")
        consumed[sequence]=count
    full_result=full.summary()
    check_support(full_result,plan)
    if progress.completed!=sum(native_counts.values()):raise ValueError("Incomplete full native validation inference")
    return dict(full_validation=full_result,episodes={key:meter.summary() for key,meter in episodes.items()},
        native_inputs=consumed,native_inputs_total=sum(consumed.values()),scored_frames=len(expected_keys))


def render(args):
    import torch
    from event_state.activity_quantiles import ActivityIndex
    plan_path=args.plan.expanduser().resolve(strict=True)
    plan_sha=sha256_file(plan_path);plan=validate_plan(read(plan_path))
    verify_plan_files(plan)
    training_policy=arm_policy(plan,args.condition)
    checkpoint=args.checkpoint.expanduser().resolve(strict=True)
    checkpoint_sha=sha256_file(checkpoint)
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    validate_payload(payload,plan,args.condition,plan_sha)
    if args.output.is_symlink() or args.output.exists():
        raise FileExistsError(f"Preserving existing joint evaluation output: {args.output}")
    output=args.output.expanduser().resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    partial=output.parent/("."+output.name+".partial-"+uuid4().hex)
    partial.mkdir()
    index=ActivityIndex.load(plan["paths"]["activity_manifest"])
    total=sum(len(index.timestamps(s)) for s in plan["split"]["validation"])
    condition_id=plan["arms"][args.condition]["condition_id"]
    progress=Progress(args.worker_status,total,condition_id+" "+plan["arms"][args.condition]["label"])
    progress.report("loading fixed-final joint model and trained head",force=True)
    try:
        with closing(JointSemanticBackend(payload,plan,training_policy,device=args.device)) as backend:
            with (partial/"frames.csv").open("x",newline="",encoding="utf-8") as stream:
                result=evaluate(plan,args.condition,backend,index,progress,
                    csv.DictWriter(stream,fieldnames=columns(args.condition)))
            report=dict(study="semantic_joint_evaluation",version=1,condition=plan["arms"][args.condition],
                condition_key=args.condition,training_policy=training_policy,
                checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,plan_sha256=plan_sha,
                source_checkpoint_sha256=payload["source_checkpoint_sha256"],source_head_sha256=payload["source_head_sha256"],
                training=payload["training"],precision=backend.identity,role="public_validation",dataset="m3ed",seed=0,
                primary_policy="continuous" if training_policy=="keep" else "frame_reset",
                label_source="InternImage pseudo-labels mapped to DSEC-11",split=plan["split"],
                evaluation_objective=dict(class_names=list(CLASS_NAMES),class_weights=None,
                    ignore_index=255,aggregation="sum_confusion_then_ratio",
                    mIoU="equal mean over classes with nonzero union; independent of training weights"),
                fixed_final_checkpoint=True,validation_checkpoint_selection=False,**result)
            save(partial/"report.json",report)
        progress.report("verifying full validation outputs",force=True)
        if sha256_file(plan_path)!=plan_sha or sha256_file(checkpoint)!=checkpoint_sha:
            raise ValueError("Joint evaluation plan or checkpoint changed during inference")
        verify_plan_files(plan)
        files={name:sha256_file(partial/name) for name in ("report.json","frames.csv")}
        save(partial/"manifest.json",dict(study=plan["study"],version=1,phase="evaluation",condition=args.condition,
            plan_sha256=plan_sha,checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,files=files))
        (partial/"_SUCCESS").write_text("All native val inputs, labeled support, activity groups and natural episodes verified.\n")
        if output.exists():raise FileExistsError("Joint evaluation output appeared; preserving both attempts")
        partial.rename(output)
        progress.report("completed",force=True)
        if args.worker_result:save(args.worker_result,dict(output=str(output),manifest=str(output/"manifest.json"),report=str(output/"report.json")))
        print(f"Completed joint Semantic evaluation: {output/'report.json'}",flush=True)
    except BaseException as error:
        if partial.exists():save(partial/"_FAILED.json",dict(error=type(error).__name__,message=str(error),partial=str(partial)))
        progress.report("failed; partial evaluation preserved",force=True)
        raise


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--condition",choices=WORKER_CONDITIONS,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--worker-status",type=Path)
    p.add_argument("--worker-result",type=Path)
    p.add_argument("--device",default="cuda:0")
    return p


if __name__=="__main__":render(parser().parse_args())
