"""Receipt-bound M3ED z/h inference without requiring deleted feature payloads."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_semantic import SemanticTargets


CONDITIONS=("E1_b12_skip_seq16","E1_b12_skip_seq32")
GROUPS=("all","p00_20","p20_40","p40_60","p60_80","p80_100")
HASHES=("samples_sha256","samples_targets_sha256","activity_assignments_sha256","validity_support_sha256")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _path(value,root):
    path=Path(value).expanduser()
    server=Path("/home/iASL/Arata_repo/EventState")
    if path.is_relative_to(server):
        path=Path(root)/path.relative_to(server)
    return path.resolve() if path.is_absolute() else (Path(root)/path).resolve()


class SequenceRetentionBackend:
    """One checkpoint, two dedicated heads, and an independently forkable h state.

    The caller supplies receipts that passed the sequence-study artifact audit.
    This adapter rechecks the weight/config/report hashes and their h/z support
    identities. It does not infer provenance from a missing feature-cache path.
    """
    frame_size=(352,640)

    def __init__(self,receipts,project_root,*,data_root=None,device="cuda",teacher_checkpoint=None):
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from event_state.dense.common_protocol import audit_common,load_common
        from event_state.segmentation import EventStateSegmentationHead
        from event_state.training import build_model,load_checkpoint,load_checkpoint_config_metadata

        if not isinstance(receipts,dict) or set(receipts)!={"h","z"}:
            raise ValueError("Expected verified h and encoder-only z receipts")
        self.project_root=Path(project_root).expanduser().resolve()
        h,z=receipts["h"],receipts["z"]
        condition=h.get("condition")
        if (condition not in CONDITIONS or z.get("condition")!=condition
                or h.get("dataset")!="m3ed" or z.get("dataset")!="m3ed"
                or h.get("feature")!="h" or z.get("feature")!="z"
                or h.get("backbone_sha256")!=z.get("backbone_sha256")
                or h.get("comparison_hashes")!=z.get("comparison_hashes")
                or h.get("head_recipe")!=z.get("head_recipe")
                or z.get("encoder_only") is not True or z.get("readout")!="encoder_only_z"
                or h.get("encoder_only",False)):
            raise ValueError("Receipt pair has a different model, checkpoint, head protocol, or readout")
        self.dataset,self.condition,self.label="m3ed",condition,h["label"]
        backbone=_path(h.get("backbone",h["checkpoint"]),self.project_root)
        if sha256_file(backbone)!=h["backbone_sha256"]:
            raise ValueError("Retention backbone changed since verified Semantic evaluation")
        raw=copy.deepcopy(load_checkpoint_config_metadata(backbone).config)
        audit_common(raw)
        temporal=raw["model"]["temporal"]
        if (raw["dataset"]["name"]!="m3ed" or raw["dataset"]["representation"]["type"]!="gep_rgb"
                or raw["dataset"].get("event_window_us") is not None
                or float(raw["dataset"].get("event_window_fraction",1))!=1
                or tuple(raw["dataset"][k] for k in ("input_height","input_width"))!=self.frame_size
                or temporal.get("type")!="four_stage_lstm" or temporal.get("after_blocks")!=[12]
                or temporal.get("residual_skip") is not True):
            raise ValueError("Retention comparison requires the audited final-layer residual M3ED model")
        self.cfg=OmegaConf.create(raw)
        if teacher_checkpoint is not None:
            teacher=_path(teacher_checkpoint,self.project_root)
            if not teacher.is_file():raise FileNotFoundError(teacher)
            OmegaConf.update(self.cfg,"teacher.checkpoint",str(teacher),force_add=True)
            OmegaConf.update(self.cfg,"model.event_encoder.checkpoint",str(teacher),force_add=True)
        self.prepared_root=(Path(data_root).expanduser().resolve()/"m3ed_cache/half_dagr" if data_root is not None
                            else _path(self.cfg.dataset.prepared_root,self.project_root))
        self._torch,self._np=torch,np
        self.device=torch.device(device)
        self.model=build_model(self.cfg,device=self.device)
        load_checkpoint(backbone,model=self.model,device=self.device,restore_rng=False)
        self.model.eval().requires_grad_(False)
        self.heads,self.configs,self.reports,self.use_amp={},{},{},{}
        identities={}
        expected_sequences=set(load_common("m3ed")["splits"]["val"])
        for feature,receipt in receipts.items():
            head_path=_path(receipt["head"],self.project_root)
            config_path=head_path.parent/"config.json"
            report_path=_path(receipt["report"],self.project_root)
            if (sha256_file(head_path)!=receipt["head_sha256"]
                    or sha256_file(config_path)!=receipt["head_config_sha256"]
                    or sha256_file(report_path)!=receipt["report_sha256"]):
                raise ValueError("Retention head, configuration, or activity report changed")
            config,report=_read(config_path),_read(report_path)
            if (config.get("feature")!=feature or config.get("in_channels")!=384
                    or config.get("num_classes")!=11 or config.get("head_type")!="linear"
                    or tuple(config.get("label_size",()))!=self.frame_size
                    or config.get("precision")!="fp16" or report.get("feature")!=feature
                    or report.get("role")!="validation"):
                raise ValueError("Retention head differs from the native frozen linear Semantic recipe")
            if feature=="z" and any(source.get(key)!=value for source in (config,report) for key,value in
                    dict(encoder_only=True,readout="encoder_only_z",backbone_sha256=h["backbone_sha256"]).items()):
                raise ValueError("z head does not prove encoder-only inference")
            if feature=="h" and (config.get("encoder_only",False) or report.get("encoder_only",False)):
                raise ValueError("h head cannot use an encoder-only feature cache")
            activity=report["activity_evaluation"]
            if (activity.get("head_sha256")!=receipt["head_sha256"]
                    or set(activity.get("state_policy_by_sequence",{}))!=expected_sequences
                    or set(activity["state_policy_by_sequence"].values())!={"continuous"}
                    or set(activity.get("groups",{}))!=set(GROUPS)
                    or any(activity.get(key)!=receipt["comparison_hashes"][key] for key in HASHES)
                    or {g:activity["groups"][g]["metrics"]["mIoU"] for g in GROUPS}!=receipt["mIoU"]):
                raise ValueError("Retention report lost its verified timeline, scores, or comparison support")
            payload=torch.load(head_path,map_location="cpu",weights_only=True)
            for key in ("feature","in_channels","num_classes","head_type","head_width","label_size",
                        "feature_cache_dir","split_manifest","target_cache_dir","encoder_only","readout","backbone_sha256"):
                if key in payload.get("config",{}) and key in config and payload["config"][key]!=config[key]:
                    raise ValueError(f"Saved head payload/config differ: {key}")
            head=EventStateSegmentationHead(in_channels=384,num_classes=11,width=int(config.get("head_width",192)),
                output_size=self.frame_size,head_type="linear").to(self.device)
            head.load_state_dict(payload["model"],strict=True)
            head.eval().requires_grad_(False)
            self.heads[feature],self.configs[feature],self.reports[feature]=head,config,report
            self.use_amp[feature]=self.device.type=="cuda"
            identities[feature]=dict(head=str(head_path),head_sha256=receipt["head_sha256"],
                config=str(config_path),config_sha256=receipt["head_config_sha256"],
                report=str(report_path),report_sha256=receipt["report_sha256"],
                readout=receipt["readout"],reused_from=receipt.get("reused_from"))
        if (self.reports["h"]["activity_evaluation"]["activity_manifest"]["manifest_sha256"]
                !=self.reports["z"]["activity_evaluation"]["activity_manifest"]["manifest_sha256"]):
            raise ValueError("h/z activity manifests differ")
        self.config=self.configs["h"]
        self.targets=SemanticTargets("m3ed",self.config,self.cfg,self.project_root,
            self.prepared_root,self.frame_size,expected_sequences)
        self.scored_frame_indices={}
        self.identity=dict(task="semantic",dataset="m3ed",condition=condition,condition_label=self.label,
            backbone=str(backbone),backbone_sha256=h["backbone_sha256"],heads=identities,
            prepared_root=str(self.prepared_root),input_size=list(self.frame_size),label_size=list(self.frame_size),
            state_policy="continuous_from_sequence_start",backbone_precision="fp32",
            feature_rounding="float16 then float32, matching frozen feature caches",head_precision="fp16",
            z_execution="encode_event only; no temporal forward",h_execution="native final residual model forward",
            head_batch_size=1,label_source="InternImage pseudo-labels",
            activity_manifest_sha256=self.reports["h"]["activity_evaluation"]["activity_manifest"]["manifest_sha256"])
        self._owns_resources=True
        self.reset()

    def reset(self):
        self.state=None
        self._sequence=self._timestamp=None
        self._frame_index=0

    def fork_without_history(self):
        branch=copy.copy(self)
        branch.state=None
        branch._owns_resources=False
        return branch

    def _prediction(self,tokens,feature,grid):
        torch=self._torch
        from event_state.models.tokens import tokens_to_map
        # Match cache FP16 storage even for CPU fixture inference.
        features=tokens_to_map(tokens,grid).half().float()[None]
        with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.use_amp[feature]):
            logits=self.heads[feature](features)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite Semantic logits; predictions cannot be omitted")
        return logits.argmax(1)[0].cpu().numpy().astype(self._np.uint8)

    def _frame_input(self,frame):
        torch=self._torch
        sequence=frame["sequence_name"]
        stamp,previous,index=(int(frame[k]) for k in ("timestamp","previous_timestamp","frame_index"))
        if index!=self._frame_index+1 or stamp<=previous:
            raise ValueError("Retention inference requires contiguous inputs from sequence start")
        if self._sequence is not None and (sequence!=self._sequence or previous!=self._timestamp):
            raise ValueError("Retention history crossed a sequence or input boundary")
        events=frame["events"].float()
        if tuple(events.shape)!=(3,360,640) or not torch.isfinite(events).all() or ((events<0)|(events>1)).any():
            raise ValueError("Expected finite raw native M3ED GEP RGB input in [0,1]")
        value=events[:,4:356].to(self.device)
        mean=value.new_tensor(list(self.cfg.dataset.representation.normalize_mean))[:,None,None]
        std=value.new_tensor(list(self.cfg.dataset.representation.normalize_std))[:,None,None]
        return ((value-mean)/std)[None], (sequence,stamp,index)

    def step(self,frame,predict=True):
        torch=self._torch
        value, position = self._frame_input(frame)
        with torch.inference_mode():
            outputs=self.model(value[:,None],state=self.state)
            self.state=outputs["state"]
            self._sequence,self._timestamp,self._frame_index=position
            if not predict:return None
            grid=tuple(v//int(self.model.event_encoder.patch_size) for v in value.shape[-2:])
            # Do not assume the z returned by a temporal forward equals the bare
            # encoder readout audited for its independently trained z head.
            encoder_z=self.model.encode_event(value)
            return dict(z=self._prediction(encoder_z[0],"z",grid),
                        h=self._prediction(outputs["h"][0,0],"h",grid))

    def ground_truth(self,sequence,timestamp):
        return self.targets.get(sequence,timestamp)

    gt=ground_truth

    def close(self):
        if getattr(self,"_owns_resources",False):
            self.targets.close()
        self.state=None
        self.model=None
        self.heads=None


__all__=["SequenceRetentionBackend"]
