"""Frozen common Stage 1 checkpoint, read-only, continuous state at every input."""
import torch
from omegaconf import OmegaConf
from event_state.dense.common_protocol import audit_common
from event_state.training import build_model, load_checkpoint, load_checkpoint_config_metadata
from event_state.models.tokens import tokens_to_map


def validate_encoder_only(config, keys):
    """Keep a native, memory-free z readout separate from intermediate-memory z."""
    if set(keys) != {"z"}:
        raise ValueError("Encoder-only extraction requires --features z only")
    temporal = config.get("model", {}).get("temporal", {})
    kind = temporal.get("type")
    if kind == "four_stage_lstm":
        blocks = temporal.get("after_blocks")
        if blocks is None:
            blocks = range(3 * temporal.get("first_stage", 1), 13, 3)
        if tuple(blocks) != (12,):
            raise ValueError("Encoder-only comparison requires a final-layer-only LSTM checkpoint")
    elif kind not in {"identity", "lstm", "convlstm"}:
        raise ValueError("Unsupported temporal checkpoint for encoder-only extraction")


def encoder_only_identity(enabled):
    """Legacy cache identities stay unchanged; stateless z needs an explicit identity."""
    return {"encoder_only": True, "readout": "encoder_only_z"} if enabled else {}


class CommonFeatures:
    def __init__(self, checkpoint, dataset, device, *, stage_readout=False, encoder_only=False):
        raw=load_checkpoint_config_metadata(checkpoint).config
        self.audit=audit_common(raw)
        if encoder_only:
            if stage_readout:
                raise ValueError("Encoder-only z and four-stage readout are separate modes")
            validate_encoder_only(raw, ("z",))
        self.cfg=OmegaConf.create(raw)
        ds=self.cfg.dataset
        if ds.name!=dataset or ds.representation.type!='gep_rgb' or ds.get('event_window_us') is not None or ds.get('event_window_fraction',1)!=1:
            raise ValueError('Expected audited common RGB-interval GEP checkpoint')
        self.device=device
        self.model=build_model(self.cfg,device=device)
        load_checkpoint(checkpoint,model=self.model,device=device,restore_rng=False)
        self.model.eval()
        self.mean,self.std=[torch.tensor(list(v),device=device)[:,None,None] for v in
                            (ds.representation.normalize_mean,ds.representation.normalize_std)]
        self.state=None
        self.stage_readout = stage_readout
        self.encoder_only = encoder_only

    @torch.inference_mode()
    def step(self,image,keys):
        inputs = ((image.to(self.device)-self.mean)/self.std)[None,None]
        grid=tuple(v//16 for v in image.shape[-2:])
        if getattr(self, "encoder_only", False):
            if keys and tuple(keys) != ("z",):
                raise ValueError("Encoder-only readout provides only z")
            self.state = None
            # Invoke the frame encoder directly: neither LSTM nor its projector runs.
            z = self.model.encode_event(inputs[:, 0])
            return {"z": tokens_to_map(z[0], grid).half().cpu().contiguous()} if keys else {}
        if self.stage_readout:
            from event_state.segmentation.stage_readout import stage_feature_map
            if keys and tuple(keys) != ("stages",):
                raise ValueError("The stage readout caches only the four-block feature")
            levels, self.state = self.model.forward_depth_stages(inputs, self.state)
            return {"stages": stage_feature_map(levels, grid)} if keys else {}
        outputs=self.model(inputs,state=self.state)
        self.state=outputs['state']
        return {k:tokens_to_map(outputs[k][0,0],grid).half().cpu().contiguous() for k in keys}
