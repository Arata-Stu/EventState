"""Native-stream evaluation for newly jointly adapted M3ED Semantic models.

This is intentionally separate from the immutable frozen-head retention backend.
Numerical dependencies are loaded only when evaluation is run on the server.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from event_state.activity_reporting import ActivityPartition
from event_state.evaluation.sequence_retention_metrics import EpisodeMetrics, metrics_from_confusion, validate_roi
from tools.semantic_joint_protocol import CLASS_NAMES, arm_policy

GROUPS = ("all", "p00_20", "p20_40", "p40_60", "p60_80", "p80_100")
SEMANTIC_FIELDS = ("mIoU", "car_IoU", "car_precision", "car_recall", "car_to_road_fraction", "car_false_positive_rate")
COUNT_FIELDS = ("evaluated_pixels", "car_gt_pixels", "car_true_positive_pixels", "car_to_road_pixels",
                "noncar_gt_pixels", "car_false_positive_pixels")


def policies(condition):
    if condition in ("ce_keep", "weighted_keep"):
        condition = "keep"
    elif condition in ("ce_reset", "weighted_reset"):
        condition = "reset"
    if condition not in ("keep", "reset"):
        raise ValueError("Expected keep or reset joint-training condition")
    return ("continuous", "frame_reset") if condition == "keep" else ("frame_reset",)


def semantic_metrics(matrix):
    result = metrics_from_confusion(matrix)
    support = result["supports"]
    car_gt, tp = support["car_gt"], support["car_true_positive"]
    noncar = result["evaluated_pixels"] - car_gt
    false = support["car_predicted"] - tp
    result.update(car_gt_pixels=car_gt, car_true_positive_pixels=tp,
        car_to_road_pixels=support["car_to_road"], noncar_gt_pixels=noncar,
        car_false_positive_pixels=false, car_false_positive_rate=false/noncar if noncar else None,
        car_precision=tp/support["car_predicted"] if support["car_predicted"] else None)
    # Training class weights never enter evaluation. Keep absent-class IoU as
    # None, matching the existing summed-confusion mIoU definition.
    result["class_names"] = list(CLASS_NAMES)
    result["class_IoU_by_name"] = dict(zip(CLASS_NAMES, result["class_IoU"]))
    result["per_class"] = {
        name: dict(class_id=c, IoU=result["class_IoU"][c],
            precision=matrix[c][c]/support["predicted"][c] if support["predicted"][c] else None,
            recall=matrix[c][c]/support["gt"][c] if support["gt"][c] else None,
            gt_pixels=support["gt"][c], predicted_pixels=support["predicted"][c],
            true_positive_pixels=matrix[c][c], union_pixels=support["union"][c])
        for c, name in enumerate(CLASS_NAMES)
    }
    return result


def confusion(prediction, target, roi=None):
    import numpy as np
    if target is None:
        return [[0]*11 for _ in range(11)]
    labels, guessed = np.asarray(target), np.asarray(prediction)
    if labels.shape != guessed.shape or labels.dtype.kind not in "iu" or guessed.dtype.kind not in "iu":
        raise ValueError("Joint evaluation needs aligned integer masks")
    if ((labels != 255) & ((labels < 0) | (labels >= 11))).any() or ((guessed < 0) | (guessed >= 11)).any():
        raise ValueError("Joint evaluation received an invalid class ID")
    if roi is not None:
        x0,y0,x1,y1 = validate_roi(roi,labels.shape[1],labels.shape[0])
        labels, guessed = labels[y0:y1,x0:x1], guessed[y0:y1,x0:x1]
    valid = labels != 255
    return np.bincount((labels[valid].astype(np.int64)*11+guessed[valid]).ravel(),minlength=121).reshape(11,11).tolist()


def _add(destination, matrix):
    for r in range(11):
        for c in range(11):
            destination[r][c] += matrix[r][c]


class FullValidationMetrics:
    """Identical labeled support and activity assignment for every readout."""
    def __init__(self, index, expected_keys, label, requested_policies):
        self.partition = ActivityPartition(index,dataset="m3ed",expected_keys=expected_keys,condition_label=label)
        self.policies = tuple(requested_policies)
        self.matrices = {p:{g:[[0]*11 for _ in range(11)] for g in GROUPS} for p in self.policies}
        self.sequences = {}
        self.frames = {g:0 for g in GROUPS}
        self.targets = []

    def update(self, sequence, stamp, predictions, target):
        import numpy as np
        if set(predictions) != set(self.policies) or target is None:
            raise ValueError("Labeled full validation requires every matched policy")
        labels = np.asarray(target,dtype=np.int64)
        valid = int(((labels != 255) & (labels >= 0) & (labels < 11)).sum())
        group = self.partition.update(sequence,stamp,valid_pixels=valid)
        self.frames["all"] += 1; self.frames[group] += 1
        target_sha = hashlib.sha256(str(labels.shape).encode()+labels.tobytes()).hexdigest()
        self.targets.append([sequence,stamp,target_sha])
        by_policy = self.sequences.setdefault(sequence,{p:dict(frames=0,confusion=[[0]*11 for _ in range(11)]) for p in self.policies})
        result = {}
        for policy, prediction in predictions.items():
            matrix = confusion(prediction,labels)
            _add(self.matrices[policy]["all"],matrix);_add(self.matrices[policy][group],matrix)
            by_policy[policy]["frames"] += 1;_add(by_policy[policy]["confusion"],matrix)
            result[policy] = semantic_metrics(matrix)
        return result

    def summary(self):
        self.partition.validate_complete()
        result = {}
        target_sha = hashlib.sha256(json.dumps(sorted(self.targets),separators=(",",":")).encode()).hexdigest()
        for policy in self.policies:
            metrics = {g:semantic_metrics(self.matrices[policy][g]) for g in GROUPS}
            activity = self.partition.report(metrics)
            activity["samples_targets_sha256"] = target_sha
            activity["state_policy_by_sequence"] = {s:policy for s in self.sequences}
            result[policy] = dict(groups={g:dict(frames=self.frames[g],**metrics[g]) for g in GROUPS},
                by_sequence={s:dict(frames=v[policy]["frames"],**semantic_metrics(v[policy]["confusion"])) for s,v in self.sequences.items()},
                activity_evaluation=activity)
        return dict(policies=result,support={k:result[self.policies[0]]["activity_evaluation"][k] for k in
            ("samples_sha256","samples_targets_sha256","activity_assignments_sha256","validity_support_sha256")})


def _enrich_episode(value):
    for group in (*value["groups"].values(),*value["elapsed_bins"]):
        group["metrics"] = {key:semantic_metrics(item["confusion"]) for key,item in group["metrics"].items()}
    return value


class NaturalEpisodeMetrics:
    """Natural episode aggregation, including non-car support after ROI motion."""
    def __init__(self, scene, condition_id, condition, roi=None):
        self.scene, self.roi = scene, roi
        self.names = {"continuous":condition_id+"_h_keep","onset_reset":condition_id+"_h_onset_reset"} if condition == "keep" else {"frame_reset":condition_id+"_h_frame_reset"}
        self.full = EpisodeMetrics(tuple(self.names.values()),scene)
        self.region = EpisodeMetrics(tuple(self.names.values()),scene) if roi is not None else None
        if roi is not None:validate_roi(roi,640,352)

    def update(self, stamp, previous, predictions, target):
        import numpy as np
        selected = {self.names[p]:predictions[p] for p in self.names}
        matrices = {k:confusion(v,target) for k,v in selected.items()}
        shape = np.asarray(next(iter(selected.values()))).shape
        valid = np.asarray(target) != 255 if target is not None else np.zeros(shape,dtype=bool)
        disagreements = {}
        if "continuous" in self.names:
            prefix = self.names["continuous"][:-len("_h_keep")]
            disagreements[prefix] = int((predictions["continuous"][valid] != predictions["onset_reset"][valid]).sum())
        self.full.update(stamp,previous,confusions=matrices,disagreements=disagreements,
            valid_pixels=int(valid.sum()),gt_available=target is not None)
        region_result = None
        if self.region is not None:
            x0,y0,x1,y1=self.roi
            region_valid=valid[y0:y1,x0:x1]
            region_matrices = {k:confusion(v,target,self.roi) for k,v in selected.items()}
            region_difference = {}
            if "continuous" in self.names:
                prefix = self.names["continuous"][:-len("_h_keep")]
                a=predictions["continuous"][y0:y1,x0:x1];b=predictions["onset_reset"][y0:y1,x0:x1]
                region_difference[prefix] = int((a[region_valid] != b[region_valid]).sum())
            self.region.update(stamp,previous,confusions=region_matrices,disagreements=region_difference,
                valid_pixels=int(region_valid.sum()),gt_available=target is not None)
            region_result={p:semantic_metrics(region_matrices[k]) for p,k in self.names.items()}
        return dict(full_frame={p:semantic_metrics(matrices[k]) for p,k in self.names.items()},roi=region_result)

    def summary(self):
        return dict(scene=self.scene,policy_keys=self.names,
            full_frame=_enrich_episode(self.full.summary()),
            roi=_enrich_episode(self.region.summary()) if self.region is not None else None,
            roi_bounds=self.roi,
            false_persistence_scope="car false-positive rate on valid noncar GT pixels; fixed ROI and pseudo labels, no tracked-object exit annotation")


def validate_payload(payload, plan, condition, plan_sha256):
    policy = arm_policy(plan, condition)
    arm = plan["arms"][condition]
    if (payload.get("stage") != "full"
            or payload.get("plan_sha256") != plan_sha256
            or payload.get("condition",{}).get("policy") != policy
            or payload.get("condition",{}).get("id") != arm["condition_id"]
            or payload.get("source_checkpoint_sha256") != plan["source"]["backbone_sha256"]
            or payload.get("source_head_sha256") != plan["source"]["head_sha256"]):
        raise ValueError("Joint checkpoint has a different plan, source, condition, or stage")
    if "class_weights" in arm:
        training = payload.get("training", {})
        if (payload.get("condition", {}).get("arm") != condition
                or training.get("class_weights") != arm["class_weights"]
                or training.get("loss_name") != arm["loss_name"]
                or training.get("loss_normalization") != arm["normalization"]):
            raise ValueError("Joint checkpoint has a different class-weight arm or loss objective")
    if payload.get("training",{}).get("successful_updates") != plan["training"]["steps"]:
        raise ValueError("Only the fixed final joint-training checkpoint may be evaluated")
    cfg, head = payload.get("config",{}), payload.get("head_config",{})
    temporal = cfg.get("model",{}).get("temporal",{})
    if (cfg.get("dataset",{}).get("name") != "m3ed"
            or temporal.get("type") != "four_stage_lstm" or temporal.get("after_blocks") != [12]
            or temporal.get("residual_skip") is not True
            or head.get("feature") != "h" or head.get("head_type") != "linear"
            or head.get("in_channels") != 384 or head.get("num_classes") != 11
            or head.get("label_size") != [352,640]):
        raise ValueError("Joint checkpoint changed the audited M3ED final-skip Semantic architecture")
    if not isinstance(payload.get("model"),dict) or not payload["model"] or not isinstance(payload.get("head"),dict) or not payload["head"]:
        raise ValueError("Joint checkpoint must contain both trained model and trained h head")


class JointSemanticBackend:
    """One encoder pass per input; independent final-LSTM state for each policy."""
    frame_size=(352,640)
    def __init__(self, payload, plan, condition, *, device="cuda"):
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from event_state.evaluation.comparison_semantic import SemanticTargets
        from event_state.segmentation.joint_training import build_joint_model, make_head
        self._torch,self._np=torch,np
        self.device=torch.device(device);self.condition=condition
        raw=copy.deepcopy(payload["config"])
        self.cfg=OmegaConf.create(raw)
        self.prepared_root=Path(plan["paths"]["prepared_root"]).resolve()
        self.model=build_joint_model(raw,device=self.device).float()
        self.model.load_state_dict(payload["model"],strict=True)
        self.model.eval().requires_grad_(False)
        temporal=self.model.temporal_model
        if (tuple(temporal.after_blocks) != (12,) or len(temporal.stages) != 1
                or temporal.skip_scale is None or temporal.skip_scale.numel() != 1):
            raise ValueError("Native shared-encoder policy evaluation requires one final residual LSTM")
        config=payload["head_config"]
        self.head=make_head(config,device=self.device).float()
        self.head.load_state_dict(payload["head"],strict=True)
        self.head.eval().requires_grad_(False)
        self.targets=SemanticTargets("m3ed",dict(target_cache_dir=plan["paths"]["target_root"]),self.cfg,
            plan["project_root"],self.prepared_root,self.frame_size,plan["split"]["validation"])
        self.identity=dict(backbone_precision="fp32",feature_rounding="float16 then float32",head_precision="fp16 AMP on CUDA; fp32 CPU fixtures",
            shared_encoder="native final pre-residual z; final LSTM only; first reset equivalence checked per sequence",
            head="new jointly trained h head from checkpoint, no dedicated z head reused",
            baseline_comparison_note="Matches recent retention inference style; original full frozen feature-cache extraction used backbone FP16 AMP, so its full scores are descriptive references")
        self.reset()

    def reset(self):
        self.state=self.onset_state=None
        self._sequence=self._stamp=None;self._index=0;self._checked_secondary=False

    def _reset_feature(self,z):
        temporal=self.model.temporal_model
        value,_=temporal.stages[0](z,None)
        return z+temporal.skip_scale.reshape(())*value

    def _predict(self,h):
        torch=self._torch
        from event_state.models.tokens import tokens_to_map
        feature=tokens_to_map(h[0,0],(22,40)).half().float()[None]
        with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.device.type=="cuda"):
            logits=self.head(feature)
        if not torch.isfinite(logits).all():raise ValueError("Nonfinite joint Semantic prediction")
        return logits.argmax(1)[0].cpu().numpy().astype(self._np.uint8)

    def step(self,frame,*,predict=True,onset_active=False,reset_onset=False):
        torch=self._torch
        sequence=frame["sequence_name"]
        stamp,previous,index=(int(frame[k]) for k in ("timestamp","previous_timestamp","frame_index"))
        if index != self._index+1 or stamp<=previous or self._sequence is not None and (sequence!=self._sequence or previous!=self._stamp):
            raise ValueError("Joint evaluation requires every contiguous native input from sequence start")
        events=frame["events"].float()
        if tuple(events.shape)!=(3,360,640) or not torch.isfinite(events).all() or ((events<0)|(events>1)).any():
            raise ValueError("Expected finite native raw M3ED GEP input in [0,1]")
        value=events[:,4:356].to(self.device)
        mean=value.new_tensor(list(self.cfg.dataset.representation.normalize_mean))[:,None,None]
        std=value.new_tensor(list(self.cfg.dataset.representation.normalize_std))[:,None,None]
        value=((value-mean)/std)[None,None]
        with torch.inference_mode():
            out=self.model(value,state=self.state if self.condition=="keep" else None)
            z,h=out["z"],out["h"]
            if not torch.isfinite(z).all() or not torch.isfinite(h).all():
                raise ValueError("Nonfinite native joint Semantic features")
            self.state=out["state"] if self.condition=="keep" else None
            features={"continuous" if self.condition=="keep" else "frame_reset":h}
            if self.condition=="keep":
                if predict:
                    reset=self._reset_feature(z)
                    if not self._checked_secondary:
                        native=self.model(value,state=None)["h"]
                        if not torch.allclose(reset,native,rtol=1e-6,atol=2e-6):
                            raise ValueError("Shared-encoder reset feature differs from native reset inference")
                        self._checked_secondary=True
                    features["frame_reset"]=reset
                if reset_onset:
                    if not onset_active:raise ValueError("Onset reset outside the selected natural interval")
                    self.onset_state=None
                if onset_active:
                    temporal=self.model.temporal_model
                    recurrent,self.onset_state=temporal.stages[0](z,self.onset_state)
                    features["onset_reset"]=z+temporal.skip_scale.reshape(())*recurrent
                    if not torch.isfinite(features["onset_reset"]).all():
                        raise ValueError("Nonfinite onset-reset joint Semantic features")
            self._sequence,self._stamp,self._index=sequence,stamp,index
            return {p:self._predict(v) for p,v in features.items()} if predict else None

    def close(self):
        self.targets.close();self.state=self.onset_state=None
        self.model=self.head=None


__all__=["policies","semantic_metrics","confusion","FullValidationMetrics","NaturalEpisodeMetrics",
         "validate_payload","JointSemanticBackend","SEMANTIC_FIELDS","COUNT_FIELDS"]
