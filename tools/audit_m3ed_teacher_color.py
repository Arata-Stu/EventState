#!/usr/bin/env python3
"""Read-only audit of M3ED prepared PNGs and the DINO targets used by Stage1.

The optional feature comparison identifies the input candidate matching existing
tokens. It does not establish the original HDF5 colour convention, nor measure
the effect on task accuracy. ML dependencies load only after argument parsing.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "outputs/stage1_sequence_length_full_20261208/m3ed_E1_b12_skip_seq32_w1/checkpoints/step_00010000.pt"
DEFAULT_OUTPUT = ROOT / "outputs/m3ed_teacher_color_audit_20261211"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--sequences", nargs="+", help="Subset of the checkpoint's train sequences; defaults to all train sequences")
    p.add_argument("--samples-per-sequence", type=int, default=1)
    p.add_argument("--compare-features", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rmse-tolerance", type=float, default=0.002)
    p.add_argument("--max-rmse-ratio", type=float, default=0.1)
    return p


def select_frame_indices(timestamps, samples_per_sequence):
    if (not isinstance(timestamps, (list, tuple)) or len(timestamps) < 2
            or any(type(v) is not int or v < 0 for v in timestamps)
            or any(b <= a for a, b in zip(timestamps, timestamps[1:]))):
        raise ValueError("Expected at least two strictly increasing integer timestamps")
    available = len(timestamps) - 1
    if type(samples_per_sequence) is not int or not 1 <= samples_per_sequence <= available:
        raise ValueError("Sample count must fit the noninitial prepared frames")
    return [1 + (i + 1) * available // (samples_per_sequence + 1) for i in range(samples_per_sequence)]


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite numeric {name}")
    return float(value)


def classify_feature_matches(as_stored, rb_swapped, *, rmse_tolerance=0.002, max_rmse_ratio=0.1):
    tolerance = _number(rmse_tolerance, "RMSE tolerance")
    ratio = _number(max_rmse_ratio, "maximum RMSE ratio")
    if tolerance <= 0 or not 0 < ratio < 1:
        raise ValueError("Use positive RMSE tolerance and ratio strictly between zero and one")
    for candidate in (as_stored, rb_swapped):
        if not isinstance(candidate, Mapping) or not {"rmse", "mae", "cosine"} <= candidate.keys():
            raise ValueError("Candidate must contain rmse, mae and cosine")
        rmse, mae, cosine = (_number(candidate[k], k) for k in ("rmse", "mae", "cosine"))
        if rmse < 0 or mae < 0 or not -1 <= cosine <= 1:
            raise ValueError("Invalid candidate score range")
    a, b = as_stored["rmse"], rb_swapped["rmse"]
    if a <= tolerance and a < b and a <= ratio * b:
        return "as_stored_png_match"
    if b <= tolerance and b < a and b <= ratio * a:
        return "rb_swapped_png_match"
    if a <= tolerance and b <= tolerance:
        return "both_match_ambiguous"
    return "neither_match_unresolved"


def reserve_output(path):
    path = Path(path).expanduser()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Preserving existing audit output: {path}; choose a new --output")
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def validate_cache_metadata(metadata, *, sequence_name, frame_count, expected_input,
                            expected_grid, expected_model, cache_dtype):
    if not isinstance(metadata, Mapping):
        raise ValueError("Teacher cache metadata must be a mapping")
    expected = dict(format_version=2, dataset="M3ED", split="all", sequence_name=sequence_name,
                    frame_count=frame_count, cache_dtype=cache_dtype)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Teacher cache {key} differs from the checkpoint/sequence")
    for name, contract in (("input", expected_input), ("grid", expected_grid), ("model", expected_model)):
        actual = metadata.get(name)
        if not isinstance(actual, Mapping) or any(actual.get(k) != v for k, v in contract.items()):
            raise ValueError(f"Teacher cache {name} identity differs from the configured extraction")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def no_network():
    """Fail rather than download if model-loading code attempts a connection."""
    with patch.object(socket.socket, "connect", side_effect=RuntimeError("Audit forbids network access/downloads")), \
         patch.object(socket, "create_connection", side_effect=RuntimeError("Audit forbids network access/downloads")):
        yield


def _offline_loader_args(args, torch):
    result = SimpleNamespace(**vars(args))
    if args.backend == "torch_hub" and args.source == "github":
        if ":" not in args.repository:
            raise ValueError("A pinned Torch Hub revision is required for this audit")
        repository, revision = args.repository.rsplit(":", 1)
        pieces = repository.split("/")
        if len(pieces) != 2 or not revision:
            raise ValueError("Expected owner/repository:pinned_revision")
        cached = Path(torch.hub.get_dir()) / ("_".join(pieces) + "_" + revision.replace("/", "_"))
        if not (cached / "hubconf.py").is_file():
            raise FileNotFoundError(f"Pinned local Torch Hub checkout missing: {cached}; no download attempted")
        result.source, result.repository = "local", str(cached.resolve())
    elif args.backend == "torch_hub" and args.source == "local":
        if not (Path(args.repository).expanduser() / "hubconf.py").is_file():
            raise FileNotFoundError(f"Configured local DINO source missing: {args.repository}")
    return result


def run(a, output):
    # These imports intentionally run only on the learning server, never --help.
    import numpy as np
    import torch
    from PIL import Image
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from event_state.data.transforms import PairedSequenceTransform
    from tools.cache_dinov3_features import build_model_metadata, extract_patch_tokens, load_teacher, load_teacher_image

    torch.set_num_threads(a.threads)
    checkpoint = a.checkpoint.expanduser().resolve(strict=True)
    print(f"Reading trusted local checkpoint config (memory-mapped): {checkpoint}", flush=True)
    # The trusted local training checkpoint can contain a large AdamW state.
    # Map its tensor storage instead of faulting every tensor into RAM just to
    # read the resolved config; retain no model/optimizer tensors afterwards.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    cfg, global_step = payload.get("config"), payload.get("global_step")
    if not isinstance(cfg, Mapping):
        raise ValueError("Checkpoint does not contain a resolved mapping config")
    cfg = dict(cfg)
    del payload
    dataset, teacher = cfg["dataset"], cfg["teacher"]
    if dataset.get("name", "").lower() != "m3ed" or teacher.get("type") != "dinov3_vits16":
        raise ValueError("This audit requires the M3ED DINOv3 ViT-S/16 Stage1 checkpoint")
    if not teacher.get("cache_features", True):
        raise ValueError("Checkpoint uses an online teacher; this audit targets actually used cached features")
    prepared = Path(dataset.get("prepared_root") or dataset["root"]).expanduser().resolve(strict=True)
    cache = Path(teacher["cache_dir"]).expanduser().resolve(strict=True)
    train_sequences = dataset.get("train_sequences")
    if not isinstance(train_sequences, (list, tuple)) or not train_sequences:
        raise ValueError("Checkpoint needs explicit Stage1 train sequences")
    sequences = a.sequences or train_sequences
    if len(set(sequences)) != len(sequences) or not set(sequences) <= set(train_sequences):
        raise ValueError("Audit sequences must be a distinct subset of the checkpoint's train sequences")
    weights = Path(teacher["checkpoint"]).expanduser().resolve(strict=True)
    model_args = SimpleNamespace(model=teacher["type"], backend=teacher.get("backend", "torch_hub"),
        source=teacher.get("source", "github"), repository=teacher["repository"],
        pretrained=teacher.get("pretrained", True), embedding_dim=int(teacher.get("embedding_dim", 384)))
    # Build the original configured identity before changing only the *loader*
    # to source=local. The cache's pinned GitHub identity remains unchanged.
    with no_network():
        expected_model = build_model_metadata(model_args, str(weights))
    height, width = int(dataset["input_height"]), int(dataset["input_width"])
    patch_size = int(teacher.get("patch_size", 16))
    if height % patch_size or width % patch_size:
        raise ValueError("Teacher geometry must be divisible by patch size")
    expected_input = dict(height=height, width=width,
        geometry="deterministic_center_crop_to_aspect_ratio_then_bilinear_resize", color_space="RGB",
        value_range=[0.0, 1.0], normalization_mean=list(teacher["image_mean"]),
        normalization_std=list(teacher["image_std"]))
    expected_grid = dict(height=height // patch_size, width=width // patch_size,
        num_patches=(height // patch_size) * (width // patch_size), patch_size=patch_size)
    cache_dtype = str(teacher.get("cache_dtype", "float16"))
    if cache_dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError("Unsupported teacher cache dtype")
    fingerprints = {str(p): sha256(p) for p in (checkpoint, weights)}
    print(f"Checkpoint: {checkpoint}\nPrepared: {prepared}\nTeacher cache: {cache}\nTeacher SHA256: {fingerprints[str(weights)]}", flush=True)
    model = None
    loader_args = None
    if a.compare_features:
        loader_args = _offline_loader_args(model_args, torch)
        print(f"Loading pinned offline DINO source: {loader_args.repository}", flush=True)
        with no_network():
            model = load_teacher(loader_args, str(weights)).float().to(a.device).eval()
    report = dict(study="m3ed_teacher_color_audit", version=1,
        checkpoint=str(checkpoint), global_step=global_step, dataset="M3ED",
        seed=cfg.get("seed"), train_sequences=list(train_sequences), audit_sequences=list(sequences),
        source_loss_config=cfg.get("loss"), source_temporal_config=cfg.get("model", {}).get("temporal"),
        stage1_cached_features_enabled=True, prepared_root=str(prepared), teacher_cache=str(cache),
        checkpoint_config_teacher=teacher, expected_teacher_model=expected_model,
        configured_repository_identity=expected_model["repository_identity"],
        offline_loader_repository=loader_args.repository if loader_args else None,
        device=a.device, torch_threads=a.threads, feature_comparison_requested=a.compare_features,
        thresholds=dict(rmse_tolerance=a.rmse_tolerance, max_rmse_ratio=a.max_rmse_ratio),
        selection="evenly spaced noninitial frame indices within checkpoint train sequences; one sample is the midpoint",
        scope="Sampled train inputs only; does not prove the raw HDF5 channel convention or measure task accuracy impact",
        color_space_metadata_caveat="input.color_space=RGB is a declaration, not validation of the stored pixel order",
        raw_hdf5_compared=False, inputs_modified=False, samples=[])
    transform = PairedSequenceTransform(height=height, width=width)
    total = len(sequences) * a.samples_per_sequence
    started = time.monotonic()
    for sequence in sequences:
        prepared_meta_path = prepared / sequence / "metadata.json"
        cache_meta_path = cache / sequence / "metadata.json"
        prepared_meta, cache_meta = read(prepared_meta_path), read(cache_meta_path)
        if prepared_meta.get("dataset") != "M3ED" or prepared_meta.get("sequence_name") != sequence:
            raise ValueError("Prepared metadata sequence identity mismatch")
        stamps = prepared_meta["timestamps"]
        if prepared_meta.get("frame_count") != len(stamps):
            raise ValueError("Prepared metadata frame count differs from its timestamp list")
        selected = select_frame_indices(stamps, a.samples_per_sequence)
        validate_cache_metadata(cache_meta, sequence_name=sequence, frame_count=len(stamps),
            expected_input=expected_input, expected_grid=expected_grid,
            expected_model=expected_model, cache_dtype=cache_dtype)
        fingerprints.update({str(p): sha256(p) for p in (prepared_meta_path, cache_meta_path)})
        for index in selected:
            stamp = stamps[index]
            image_path = prepared / sequence / "aligned_rgb" / f"{stamp}.png"
            feature_path = cache / sequence / f"{stamp}.pt"
            fingerprints.update({str(p): sha256(p) for p in (image_path, feature_path)})
            tokens = torch.load(feature_path, map_location="cpu", weights_only=True)
            required = dict(format_version=2, dataset="M3ED", split="all", sequence_name=sequence,
                frame_index=index, timestamp=stamp, source_image=image_path.relative_to(prepared).as_posix(),
                grid_size=[height // patch_size, width // patch_size], input_size=[height, width],
                model_identifier=expected_model["identifier"], checkpoint_identifier=expected_model["checkpoint"],
                cache_dtype=cache_dtype)
            if not isinstance(tokens, Mapping) or any(tokens.get(k) != v for k, v in required.items()):
                raise ValueError(f"Cached token source/teacher metadata differs: {feature_path}")
            target = tokens.get("patch_tokens")
            shape = (expected_grid["num_patches"], model_args.embedding_dim)
            if (not isinstance(target, torch.Tensor) or tuple(target.shape) != shape
                    or target.dtype != getattr(torch, cache_dtype) or not bool(torch.isfinite(target).all())):
                raise ValueError(f"Unexpected/nonfinite cached tokens: {feature_path}")
            sample_dir = output / sequence / str(stamp)
            sample_dir.mkdir(parents=True)
            # Save only audit-local candidate PNGs. Never overwrite source PNG/cache.
            with Image.open(image_path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            stored_path, swapped_path = sample_dir / "as_stored.png", sample_dir / "rb_swapped.png"
            Image.fromarray(array).save(stored_path)
            Image.fromarray(array[..., ::-1].copy()).save(swapped_path)
            row = dict(sequence=sequence, frame_index=index, timestamp=stamp,
                prepared_image=str(image_path), prepared_image_sha256=fingerprints[str(image_path)],
                teacher_cache_item=str(feature_path), teacher_cache_item_sha256=fingerprints[str(feature_path)],
                candidate_images=dict(as_stored=str(stored_path), rb_swapped=str(swapped_path)),
                cache_input_declaration=cache_meta["input"], classification="feature_comparison_not_requested")
            if model is not None:
                scores = {}
                for name, path in (("as_stored", stored_path), ("rb_swapped", swapped_path)):
                    image = load_teacher_image(path, transform=transform,
                        mean=teacher["image_mean"], std=teacher["image_std"]).unsqueeze(0).to(a.device)
                    with torch.inference_mode():
                        candidate = extract_patch_tokens(model, image)[0].cpu().to(getattr(torch, cache_dtype)).float()
                    reference = target.float()
                    difference = candidate - reference
                    score = dict(rmse=float(difference.square().mean().sqrt()), mae=float(difference.abs().mean()),
                                 cosine=float(torch.nn.functional.cosine_similarity(candidate, reference, dim=-1).mean()))
                    if not all(math.isfinite(v) for v in score.values()):
                        raise FloatingPointError("Feature comparison produced a nonfinite metric")
                    # Clamp only cosine's final FP32 roundoff, not distances.
                    score["cosine"] = max(-1.0, min(1.0, score["cosine"]))
                    scores[name] = score
                row.update(scores=scores, candidate_dtype_roundtrip=cache_dtype,
                    classification=classify_feature_matches(scores["as_stored"], scores["rb_swapped"],
                        rmse_tolerance=a.rmse_tolerance, max_rmse_ratio=a.max_rmse_ratio))
            report["samples"].append(row)
            elapsed = time.monotonic() - started
            remaining = elapsed / len(report["samples"]) * (total - len(report["samples"]))
            eta = datetime.now(ZoneInfo("Asia/Tokyo")) + timedelta(seconds=remaining)
            print(f"[{len(report['samples'])}/{total}] {sequence} frame={index} t={stamp}: {row['classification']}"
                  f" | current sample stage remaining ~{remaining / 60:.1f} min, ETA {eta:%m/%d %H:%M JST}", flush=True)
            if "scores" in row:
                print(json.dumps(row["scores"], ensure_ascii=False), flush=True)
            save(output / "report.partial.json", report)
    for path, expected in fingerprints.items():
        if sha256(path) != expected:
            raise ValueError(f"Audited input changed during read-only audit: {path}")
    report.update(status="complete", audited_input_sha256=fingerprints,
                  input_hashes_unchanged_after_audit=True, elapsed_seconds=time.monotonic() - started)
    save(output / "report.json", report)
    (output / "_SUCCESS").write_text("Read-only sampled teacher colour audit completed; inspect classifications and scope.\n")
    print(f"Completed read-only audit: {output / 'report.json'}", flush=True)
    return 0


def main(argv=None):
    a = parser().parse_args(argv)
    if type(a.threads) is not int or a.threads < 1 or a.samples_per_sequence < 1:
        raise ValueError("threads and samples-per-sequence must be positive")
    classify_feature_matches(dict(rmse=0., mae=0., cosine=1.), dict(rmse=0., mae=0., cosine=1.),
        rmse_tolerance=a.rmse_tolerance, max_rmse_ratio=a.max_rmse_ratio)
    output = reserve_output(a.output)
    try:
        return run(a, output)
    except BaseException as error:
        save(output / "_FAILED.json", dict(error=type(error).__name__, message=str(error),
            existing_inputs_preserved=True, note="Partial audit outputs retained; choose a new output for retry"))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
