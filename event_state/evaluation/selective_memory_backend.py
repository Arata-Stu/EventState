"""Synchronized, event-only Stage 1 inference for the four M3ED readouts."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import sha256_file


CONDITIONS = ("E0", "E1", "M1", "M2")


def _contract(condition, raw, step):
    from event_state.training.factory import validate_config

    # validate_config audits the protected split and normalization provenance
    # for a common_stage1 checkpoint. Check the arm-specific recipe as well.
    validate_config(raw)
    ds, model, loss = raw["dataset"], raw["model"], raw["loss"]
    training, teacher = raw["training"], raw["teacher"]
    sampling, temporal = training["sampling"], model["temporal"]
    if (raw["experiment"]["name"] != condition or raw["seed"] != 0
            or step != 99999 or training["max_steps"] != step
            or training["distributed_world_size"] != 1 or ds["sequence_length"] != 32
            or sampling["mode"] != "mixed" or sampling["batching"] != "joined"
            or sampling["random_batch_size"] != 1 or sampling["stream_batch_size"] != 1):
        raise ValueError(f"{condition}: expected the full T32 Stage 1 comparison")
    if (ds.get("common_stage1") is not True or ds["name"] != "m3ed"
            or (ds["input_height"], ds["input_width"]) != (352, 640)
            or ds["representation"]["type"] != "gep_rgb" or ds.get("event_window_us") is not None
            or ds.get("event_window_fraction", 1) != 1 or teacher["type"] != "dinov3_vits16"
            or teacher["patch_size"] != 16 or teacher["embedding_dim"] != 384
            or model["projector"]["input_dim"] != 384 or model["projector"]["output_dim"] != 384):
        raise ValueError(f"{condition}: expected common M3ED GEP and DINOv3 ViT-S/16")

    lstm = condition in ("E1", "M2")
    memory = condition in ("M1", "M2")
    if (temporal["type"] != ("four_stage_lstm" if lstm else "identity")
            or (lstm and (temporal.get("after_blocks") != [12]
                          or not temporal.get("residual_skip")))
            or bool(model.get("selective_memory", {}).get("enabled")) != memory):
        raise ValueError(f"{condition}: temporal or selective memory mismatch")
    if (loss["h_distill"]["enabled"] != (condition != "E0")
            or loss["z_objective"]["type"] != ("direct_dino" if condition == "E0" else "none")
            or loss.get("kind", "dense") != "dense"):
        raise ValueError(f"{condition}: wrong distillation projector")
    return ds, teacher, model["event_encoder"], model["projector"]


class MemoryBackend:
    """Read the same prepared event windows from frame 1, one state per model."""

    def __init__(self, entries, project_root, device="cuda"):
        import torch
        from omegaconf import OmegaConf

        from event_state.training import (
            build_model, load_checkpoint, load_checkpoint_config_metadata,
        )
        from tools.audit_m3ed_teacher_color import no_network

        if set(entries) != set(CONDITIONS):
            raise ValueError("Expected E0, E1, M1 and M2 Stage 1 checkpoints")
        self.project_root = Path(project_root).resolve()
        self.device = torch.device(device)
        self.models = {}
        self.sequences = set(load_common("m3ed")["splits"]["val"])
        reference = None
        for key in CONDITIONS:
            entry = entries[key]
            path = Path(entry["checkpoint"])
            if entry["condition"] != key or sha256_file(path) != entry["checkpoint_sha256"]:
                raise ValueError(f"{key}: checkpoint identity mismatch")
            meta = load_checkpoint_config_metadata(path)
            if not meta.signatures.get("resume"):
                raise ValueError(f"{key}: missing checkpoint training signature")
            contract = _contract(key, meta.config, meta.global_step)
            if reference is None:
                reference = contract
                self.cfg = OmegaConf.create(meta.config)
            elif contract != reference:
                raise ValueError(f"{key}: inputs, normalization or teacher differ from E0")

            # The trained checkpoint contains every student tensor. The original
            # config (including teacher weights) stays intact for MemoryTeacher.
            build = deepcopy(meta.config)
            build["model"]["event_encoder"].update(pretrained_init=False, checkpoint=None)
            with no_network():
                model = build_model(build, device=self.device)
            loaded = load_checkpoint(path, model=model, device=self.device, restore_rng=False,
                                     expected_config=meta.config)
            if not (loaded.global_step == meta.global_step
                    == entry["training_summary"]["successful_updates"]):
                raise ValueError(f"{key}: trained step differs from the summary")
            self.models[key] = model.float().eval().requires_grad_(False)

        self.prepared_root = (self.project_root / self.cfg.dataset.prepared_root).resolve()
        rep = self.cfg.dataset.representation
        self.mean = torch.tensor(list(rep.normalize_mean), dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(list(rep.normalize_std), dtype=torch.float32)[:, None, None]
        self.reset()

    def reset(self):
        self.states = dict.fromkeys(self.models)
        self.position = None

    def step(self, frame, emit=True):
        """Advance all histories, including the prefix preceding the visible clip."""
        import torch

        from event_state.dense.source import input_geometry

        if not self.models:
            raise RuntimeError("Closed memory backend")
        seq, index = frame["sequence_name"], frame["frame_index"]
        previous, stamp = frame["previous_timestamp"], frame["timestamp"]
        contiguous = (index == 1 if self.position is None
                      else self.position == (seq, index - 1, previous))
        if seq not in self.sequences or stamp <= previous or not contiguous:
            raise ValueError("Expected contiguous validation windows starting at frame 1")
        events = frame["events"]
        if (events.shape != (3, 360, 640) or not torch.isfinite(events).all()
                or events.min() < 0 or events.max() > 1):
            raise ValueError("Expected raw M3ED GEP [3,360,640] in [0,1]")
        projected, past, write, states = {}, {}, {}, {}
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            # Match the training loader's CPU FP32 normalization exactly. The
            # gate uses normalized white as a strict threshold for occupancy.
            crop = input_geometry(events.float(), "m3ed")
            value = ((crop - self.mean) / self.std)[None, None].to(self.device)
            for key, model in self.models.items():
                out = model(value, state=self.states[key])
                states[key] = out["state"]
                if not emit:
                    continue
                if key == "E0":
                    projected[key] = model.project_z(out["z"][0, 0])
                elif key == "E1":
                    projected[key] = model.project_h(out["h"][0, 0])
                else:
                    # The candidate is from the same forward pass. In M2 this
                    # preserves the LSTM history when isolating the readout.
                    projected[key] = model.project_h(out["y"][0, 0])
                    projected[key + "_pre"] = model.project_h(out["memory_candidate"][0, 0])
                    write[key] = out["memory_write"][0, 0]
                    past[key] = out["memory_read"][0, 0] * (1 - write[key])

        self.position = seq, index, stamp
        self.states = states
        return (projected, past, write) if emit else None

    def close(self):
        self.models.clear()
        self.reset()
