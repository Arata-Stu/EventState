"""Read-only, frame-matched M3ED DINO targets for the memory experiments.

The legacy cache declares RGB, but that does not establish the physical
channel order of the prepared PNGs. Only png-rb explicitly swaps channels.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from types import SimpleNamespace

from event_state.dense.common_protocol import load_common
from event_state.evaluation.sequence_retention_backend import _path
from tools import audit_m3ed_teacher_color as audit


TEACHER_SOURCES = ("auto", "cache", "png", "png-rb")
GRID = dict(height=22, width=40, num_patches=880, patch_size=16)


def _model_metadata(args, weights):
    from tools.cache_dinov3_features import build_model_metadata

    with audit.no_network():
        return build_model_metadata(args, str(weights))


class MemoryTeacher:
    """Random access to one frozen teacher, indexed by the prepared event clock."""

    def __init__(self, backend, source="auto"):
        if source not in TEACHER_SOURCES:
            raise ValueError(f"Unknown teacher source: {source}")
        ds, cfg = backend.cfg["dataset"], backend.cfg["teacher"]
        if (ds["name"] != "m3ed" or (ds["input_height"], ds["input_width"]) != (352, 640)
                or cfg["type"] != "dinov3_vits16" or cfg.get("feature") != "x_norm_patchtokens"
                or cfg["patch_size"] != 16 or cfg["embedding_dim"] != 384
                or cfg.get("pretrained", True) is not True or cfg.get("frozen", True) is not True):
            raise ValueError("Expected frozen M3ED DINOv3 ViT-S/16 at 352x640")
        self.source, self.device = source, backend.device
        self.prepared = backend.prepared_root
        self.cache = _path(cfg["cache_dir"], backend.project_root) if cfg.get("cache_dir") else None
        if source == "cache" and self.cache is None:
            raise ValueError("Expected a teacher cache directory")
        if not cfg.get("checkpoint"):
            raise ValueError("Expected a local DINOv3 checkpoint")
        self.weights = _path(cfg["checkpoint"], backend.project_root)
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        self.dtype = cfg.get("cache_dtype", "float16")
        mean, std = list(cfg["image_mean"]), list(cfg["image_std"])
        if (self.dtype not in ("float16", "bfloat16", "float32") or len(mean) != 3 or len(std) != 3
                or not all(math.isfinite(x) for x in mean + std) or min(std) <= 0):
            raise ValueError("Invalid teacher cache dtype or normalization")
        self.input = dict(height=352, width=640, color_space="RGB", value_range=[0.0, 1.0],
                          geometry="deterministic_center_crop_to_aspect_ratio_then_bilinear_resize",
                          normalization_mean=mean, normalization_std=std)
        self.args = SimpleNamespace(model=cfg["type"], backend=cfg.get("backend", "torch_hub"),
                                    source=cfg.get("source", "github"), repository=cfg["repository"],
                                    pretrained=True, embedding_dim=384)
        self.model = _model_metadata(self.args, self.weights)
        digest = self.model["checkpoint"]["sha256"]
        if cfg.get("checkpoint_sha256") and cfg["checkpoint_sha256"] != digest:
            raise ValueError("Teacher checkpoint SHA-256 differs from configuration")
        self._hashes = {self.weights: digest}
        splits = load_common("m3ed")["splits"]
        self._roles = {name: role for role in ("train", "val") for name in splits[role]}
        self._timestamps, self._items, self._streams = {}, {}, {}
        self._teacher = None
        self.identity = dict(source=source, prepared_root=str(self.prepared),
                             cache_dir=str(self.cache) if self.cache else None,
                             checkpoint=str(self.weights), model=self.model, cache_dtype=self.dtype,
                             input=self.input, grid=GRID, physical_rgb_verified=False, sequences={})

    def _metadata(self, path):
        data = path.read_bytes()
        self._hashes[path] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    def _open(self, name):
        if name not in self._roles:
            raise ValueError("Expected a common M3ED train or val sequence")
        prepared_path = self.prepared / name / "metadata.json"
        meta = self._metadata(prepared_path)
        stamps = meta["timestamps"]
        audit.select_frame_indices(stamps, 1)  # Validate the entire prepared clock.
        if (meta.get("dataset") != "M3ED" or meta.get("sequence_name") != name
                or meta.get("frame_count") != len(stamps) or meta.get("event_size") != [360, 640]
                or meta.get("coordinate_space") != "rectified_left_event"
                or meta.get("rgb_alignment") != "rotation_only_rgb_to_left_event"
                or meta.get("downsampling") != "dagr_stateful_signed_event_downsampling"):
            raise ValueError(f"Prepared M3ED identity or geometry mismatch: {name}")
        mode = self.source
        if mode == "auto":
            # A partial or incompatible cache must fail, never silently mix
            # cached and recomputed targets within the sequence.
            mode = "cache" if self.cache and (self.cache / name).exists() else "png"
        info = dict(source=mode, split=self._roles[name], prepared_metadata_sha256=self._hashes[prepared_path],
                    reads=0)
        if mode == "cache":
            cache_path = self.cache / name / "metadata.json"
            audit.validate_cache_metadata(self._metadata(cache_path), sequence_name=name,
                frame_count=len(stamps), expected_input=self.input, expected_grid=GRID,
                expected_model=self.model, cache_dtype=self.dtype)
            info["cache_metadata_sha256"] = self._hashes[cache_path]
        self.identity["sequences"][name] = info
        self._timestamps[name] = stamps
        self._streams[name] = hashlib.sha256()

    def _item(self, frame):
        name, index = frame["sequence_name"], frame["frame_index"]
        if name not in self._timestamps:
            self._open(name)
        stamps = self._timestamps[name]
        if (type(index) is not int or not 0 < index < len(stamps)
                or frame["timestamp"] != stamps[index] or frame["previous_timestamp"] != stamps[index - 1]):
            raise ValueError(f"Event/teacher timestamps differ: {name} frame {index}")
        stamp = stamps[index]
        image = f"{name}/aligned_rgb/{stamp}.png"
        info = self.identity["sequences"][name]
        cached = info["source"] == "cache"
        path = self.cache / name / f"{stamp}.pt" if cached else self.prepared / image
        data = path.read_bytes()
        digest = hashlib.sha256(data).digest()
        if self._items.setdefault(path, digest) != digest:
            raise ValueError(f"Teacher input changed on repeated read: {path}")
        self._streams[name].update(index.to_bytes(8, "big") + digest)
        info.update(reads=info["reads"] + 1, read_stream_sha256=self._streams[name].hexdigest())
        return io.BytesIO(data), image, cached

    def _extract(self, data):
        import torch
        from PIL import Image
        from tools.cache_dinov3_features import (
            PairedSequenceTransform, extract_patch_tokens, load_teacher, load_teacher_image,
        )

        with Image.open(data) as image:
            if image.size != (640, 360):
                raise ValueError("Expected aligned M3ED half-resolution PNG")
        if self._teacher is None:
            loader = audit._offline_loader_args(self.args, torch)
            with audit.no_network():
                teacher = load_teacher(loader, str(self.weights))
                self._teacher = teacher.float().to(self.device).eval().requires_grad_(False)
        mean, std = self.input["normalization_mean"], self.input["normalization_std"]
        swap = self.source == "png-rb"
        # Reverse the statistics too, so the swap precedes normalization.
        data.seek(0)
        x = load_teacher_image(data, transform=PairedSequenceTransform(height=352, width=640),
                               mean=mean[::-1] if swap else mean, std=std[::-1] if swap else std)
        if swap:
            x = x.flip(0)
        with torch.no_grad(), torch.autocast(device_type=torch.device(self.device).type, enabled=False):
            tokens = extract_patch_tokens(self._teacher, x[None].to(self.device))[0]
            return tokens.to(getattr(torch, self.dtype))

    def get(self, frame):
        """Return detached [880,384] float32 targets on the backend device."""
        import torch

        data, image, cached = self._item(frame)
        if cached:
            payload = torch.load(data, map_location="cpu", weights_only=True)
            expected = dict(format_version=2, dataset="M3ED", split="all", sequence_name=frame["sequence_name"],
                            frame_index=frame["frame_index"], timestamp=frame["timestamp"], source_image=image,
                            grid_size=[22, 40], input_size=[352, 640], model_identifier=self.model["identifier"],
                            checkpoint_identifier=self.model["checkpoint"], cache_dtype=self.dtype)
            if not isinstance(payload, dict) or any(payload.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Teacher cache item identity mismatch: {image}")
            tokens = payload.get("patch_tokens")
        else:
            tokens = self._extract(data)
        if (not isinstance(tokens, torch.Tensor) or tuple(tokens.shape) != (880, 384)
                or tokens.dtype != getattr(torch, self.dtype) or not torch.isfinite(tokens).all()
                or (tokens == 0).all(dim=-1).any()):
            raise ValueError(f"Invalid DINOv3 patch tokens: {image}")
        return tokens.detach().to(device=self.device, dtype=torch.float32)

    def verify(self):
        """Recheck checkpoint and sequence metadata before publishing results."""
        for path, digest in self._hashes.items():
            if audit.sha256(path) != digest:
                raise ValueError(f"Teacher metadata or checkpoint changed during experiment: {path}")
