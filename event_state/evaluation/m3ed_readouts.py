"""Frozen M3ED E0/z and E1/z,h replay, with a same-head no-history control."""
from pathlib import Path
from types import SimpleNamespace

from event_state.activity_quantiles import canonical_sha256
from event_state.dense.common_protocol import audit_common
from event_state.dense.protocol import sha256_file
from event_state.evaluation.comparison_semantic import SemanticTargets, _read, _safe_load
from tools import run_encoder_only_semantic as study


def resolve_sources(project_root):
    """Audit the three fitted heads without loading Torch or relying on scratch caches."""
    output = Path(project_root).expanduser().resolve() / "outputs"
    stage1 = output / "stage1_joined_baseline_full_20261107"
    checkpoints = {}
    for key in ("E0", "E1"):
        path = stage1 / f"m3ed_{key}_w1/checkpoints/step_00099999.pt"
        checkpoints[key] = dict(checkpoint=str(path), backbone_sha256=sha256_file(path))

    refs = study.reference_rows()
    reference = refs["m3ed", "E1"]
    intervals = _read(study.ROOT / "docs/evaluation_records/20261125_semantic_low_activity_intervals.json")
    previous = intervals["e1_reference"]
    if (previous["backbone_sha256"] != checkpoints["E1"]["backbone_sha256"]
            or previous["head_sha256"] != reference["head_sha256"]):
        raise ValueError("E1 differs from the archived full-sequence Semantic review")
    fitted = study.verify_saved(SimpleNamespace(output=output / "stage2_encoder_only_semantic_20261206"),
                                "m3ed", "E1", checkpoints["E1"], reference)
    old_run = output / intervals["source"] / previous["manifest"]
    archived_models = _read(old_run)["models"] if old_run.is_file() else {}
    heads = {}
    for key, feature in (("E0", "z"), ("E1", "h")):
        archive = refs["m3ed", key]
        path = output / "stage2_m3ed_semantic_linear_20261109" / key / feature / "best.pt"
        recipe, config = study.head_recipe("m3ed", feature, path)
        if (sha256_file(path) != archive["head_sha256"] or recipe != fitted["head_recipe"]
                or any(archive[k] != reference[k] for k in (*study.HASHES, "manifest_sha256", "state_policy_by_sequence"))):
            raise ValueError(f"Different {key} Semantic head, recipe or evaluation samples")
        # Older heads can lack a backbone digest. Record that explicitly and
        # check any retained metadata, even if the training caches were pruned.
        evidence = [config["backbone_sha256"]] if config.get("backbone_sha256") else []
        if config.get("feature_cache_dir"):
            cache = study.project_path(config["feature_cache_dir"])
            evidence.extend(_read(p)["checkpoint_sha256"] for p in cache.glob("*/metadata.json"))
        if key in archived_models:
            if archived_models[key]["head_sha256"] != archive["head_sha256"]:
                raise ValueError(f"{key} head differs from the previous full-sequence video")
            evidence.append(archived_models[key]["backbone_sha256"])
        if any(value != checkpoints[key]["backbone_sha256"] for value in evidence):
            raise ValueError(f"{key} Semantic cache does not match Stage 1")
        checkpoints[key]["backbone_evidence"] = (
            "archived_video" if key == "E1" or key in archived_models else
            "head_or_cache" if evidence else "recipe_and_path_only")
        heads[f"{key}_{feature}"] = dict(head=str(path), head_sha256=archive["head_sha256"])
    heads["E1_z"] = {k: fitted[k] for k in ("head", "head_sha256", "report_sha256")}
    return dict(backbones=checkpoints, heads=heads, activity_manifest_sha256=reference["manifest_sha256"],
                samples_sha256=reference["samples_sha256"], sequence_frames=reference["groups"]["all"]["sequence_frames"])


def _input_contract(raw, key, step, root):
    ds, training, loss = raw["dataset"], raw["training"], raw["loss"]
    rep = ds["representation"]
    if key == "E1":
        study.validate_checkpoint(raw, "m3ed", "E1", step)
    else:
        audit_common(raw)
        if (key != "E0" or step != 99999 or training["max_steps"] != step or raw["seed"] != 0
                or raw["model"]["temporal"]["type"] != "identity" or loss["h_distill"]["enabled"]
                or loss["z_objective"]["type"] != "direct_dino" or loss["z_objective"]["weight"] != 1):
            raise ValueError("Expected the frozen E0 encoder with direct z distillation")
    if (training["distributed_world_size"] != 1 or ds["name"] != "m3ed"
            or (ds["input_height"], ds["input_width"]) != (352, 640)
            or rep["type"] != "gep_rgb" or ds.get("event_window", "rgb_interval") != "rgb_interval"
            or ds.get("event_window_us") is not None or ds.get("event_window_fraction", 1) != 1):
        raise ValueError("Expected common M3ED RGB-interval GEP inputs")
    return ((root / (ds.get("prepared_root") or ds["event_cache_dir"])).resolve(),
            rep["normalize_mean"], rep["normalize_std"], rep["percentile"])


def _readouts(models, value, state):
    """Run two encoders once each. Only E1/h continues the sequence."""
    baseline = models["E0"].encode_event(value)
    z = models["E1"].encode_event(value)
    h, next_state = models["E1"].update_state(z, state)
    reset, _ = models["E1"].update_state(z, None)
    return {"E0_z": baseline, "E1_z": z, "E1_h": h, "E1_reset": reset}, next_state


class ReadoutBackend:
    frame_size = (352, 640)
    grid = (22, 40, 384)

    def __init__(self, project_root, sources, device="cuda"):
        import torch
        from omegaconf import OmegaConf
        from event_state.segmentation import DSEC_SEMANTIC_11_CLASSES, EventStateSegmentationHead
        from event_state.training import build_model, load_checkpoint, load_checkpoint_config_metadata

        root = Path(project_root).expanduser().resolve()
        if sources != resolve_sources(root):
            raise ValueError("M3ED checkpoints or Semantic heads changed after planning")
        self.device = torch.device(device)
        self.models, self.heads = {}, {}
        shared = None
        for key, source in sources["backbones"].items():
            path = Path(source["checkpoint"])
            meta = load_checkpoint_config_metadata(path)
            contract = _input_contract(meta.config, key, meta.global_step, root)
            if shared is not None and shared != contract:
                raise ValueError("E0 and E1 input geometry, data or normalization differ")
            shared = contract
            cfg = OmegaConf.create(meta.config)
            # The checkpoint already includes the complete ViT weights.
            OmegaConf.update(cfg, "model.event_encoder.pretrained_init", False)
            OmegaConf.update(cfg, "model.event_encoder.checkpoint", None, force_add=True)
            OmegaConf.update(cfg, "teacher.checkpoint", None, force_add=True)
            model = build_model(cfg, device=self.device)
            load_checkpoint(path, model=model, device=self.device, restore_rng=False)
            self.models[key] = model.eval().requires_grad_(False)
            if key == "E1":
                self.cfg = cfg
        self.prepared_root, mean, std, _ = shared
        self.mean, self.std = [torch.tensor(v, device=self.device).view(3, 1, 1) for v in (mean, std)]

        for key, source in sources["heads"].items():
            payload = _safe_load(source["head"], torch)
            cfg = payload["config"]
            if (cfg["feature"] != key[-1] or tuple(cfg["classes"]) != DSEC_SEMANTIC_11_CLASSES
                    or tuple(cfg["label_size"]) != self.frame_size or cfg["precision"] != "fp16"
                    or cfg["head_type"] != "linear" or cfg["in_channels"] != 384 or cfg["num_classes"] != 11
                    or (key == "E1_z" and (cfg.get("encoder_only") is not True
                        or cfg.get("backbone_sha256") != sources["backbones"]["E1"]["backbone_sha256"]))):
                raise ValueError(f"Unexpected frozen M3ED Semantic configuration for {key}")
            head = EventStateSegmentationHead(in_channels=384, num_classes=11, output_size=self.frame_size,
                                              head_type="linear")
            head.load_state_dict(payload["model"], strict=True)
            self.heads[key] = head.to(self.device).eval().requires_grad_(False)
            if key == "E1_h":
                self.targets = SemanticTargets("m3ed", cfg, self.cfg, root, self.prepared_root,
                                               self.frame_size, sources["sequence_frames"])
        try:
            self.labeled = {seq: self.targets.labeled_timestamps(seq) for seq in sources["sequence_frames"]}
            stamps = sorted((seq, t) for seq, times in self.labeled.items() for t in times)
            if (canonical_sha256(stamps) != sources["samples_sha256"]
                    or {k: len(v) for k, v in self.labeled.items()} != sources["sequence_frames"]):
                raise ValueError("M3ED target timestamps differ from the evaluated set")
        except BaseException:
            self.close()
            raise

    def frames(self, sequence):
        import torch
        from event_state.dense.source import input_geometry, prepared_frames

        if sequence not in self.labeled:
            raise ValueError(f"Not a public M3ED Semantic validation sequence: {sequence}")
        state = None
        for frame in prepared_frames(self.prepared_root, sequence, self.cfg, "m3ed"):
            with torch.inference_mode():
                crop = input_geometry(frame["events"], "m3ed").to(self.device)
                tokens, state = _readouts(self.models, ((crop - self.mean) / self.std)[None], state)
                rows, cols, channels = self.grid
                if any(t.shape != (1, rows * cols, channels) for t in tokens.values()):
                    raise ValueError("Unexpected M3ED patch geometry")
                maps = {key: value.reshape(self.grid).float() for key, value in tokens.items()}
            yield frame, maps

    def predict(self, maps):
        import torch

        if set(maps) != {*self.heads, "E1_reset"}:
            raise ValueError("Expected all three readouts and the same-head reset")
        masks = {}
        with torch.inference_mode():
            for key, raw in maps.items():
                head = self.heads["E1_h" if key == "E1_reset" else key]
                # Replay the frozen feature cache's half-precision round trip.
                features = raw.permute(2, 0, 1).contiguous().half().float()[None]
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                    logits = head(features)
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite Semantic logits for {key}")
                masks[key] = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        return masks

    def target(self, sequence, timestamp):
        if timestamp not in self.labeled[sequence]:
            return None
        label = self.targets.get(sequence, timestamp)
        if label is None:
            raise ValueError(f"Missing pseudo-label at {sequence}/{timestamp}")
        return label

    def expected_gt_frames(self, sequence):
        return len(self.labeled[sequence])

    def close(self):
        self.targets.close()
