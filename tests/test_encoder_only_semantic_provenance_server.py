"""Server-only sparse-cache fixtures for encoder-only head provenance."""

import json

import h5py
import numpy as np
from PIL import Image
import pytest
import torch

from event_state.segmentation.data import DSECSemanticFeatureDataset
from event_state.segmentation.m3ed import M3EDSemanticFeatureDataset


def provenance():
    return dict(encoder_only=True, readout="encoder_only_z", checkpoint_sha256="a" * 64,
                state_policy="continuous")


def test_dsec_encoder_cache_binds_identity_and_native_padded_grid(tmp_path):
    features = tmp_path / "features/seq"
    labels = tmp_path / "labels/train/seq/11classes"
    features.mkdir(parents=True)
    labels.mkdir(parents=True)
    metadata = dict(provenance(), task="dsec_semantic", features=["z"],
                    input_size=[448, 640], label_size=[440, 640], patch_size=16)
    (features / "metadata.json").write_text(json.dumps(metadata))
    Image.fromarray(np.zeros((440, 640), dtype=np.uint8)).save(labels / "000001.png")
    payload = dict(provenance(), sequence_name="seq", frame_index=1,
                   features={"z": torch.ones(384, 28, 40, dtype=torch.float16)})
    torch.save(payload, features / "000001.pt")
    dataset = DSECSemanticFeatureDataset(feature_cache_dir=features.parent,
        labels_root=tmp_path / "labels", sequences=["seq"], role="train", feature="z")
    assert dataset.readout_provenance == dict(encoder_only=True, readout="encoder_only_z",
                                              backbone_sha256="a" * 64)
    assert dataset[0]["feature"].shape == (384, 28, 40)
    assert dataset[0]["label"].shape == (440, 640)
    torch.save(dict(payload, encoder_only=False), features / "000001.pt")
    with pytest.raises(ValueError, match="Encoder-only Semantic feature mismatch"):
        dataset[0]


def test_m3ed_encoder_cache_binds_identity_and_timestamp(tmp_path):
    features, targets = tmp_path / "features/seq", tmp_path / "targets/seq"
    features.mkdir(parents=True)
    targets.mkdir(parents=True)
    metadata = dict(provenance(), task="m3ed_semantic", features=["z"],
                    label_size=[16, 32], patch_size=16, cached_frame_indices=[1])
    (features / "metadata.json").write_text(json.dumps(metadata))
    payload = dict(provenance(), sequence_name="seq", frame_index=1, timestamp=200,
                   features={"z": torch.ones(384, 1, 2, dtype=torch.float16)})
    torch.save(payload, features / "000001.pt")
    with h5py.File(targets / "targets.h5", "w") as h5:
        h5["semantics_11"] = np.zeros((2, 16, 32), dtype=np.uint8)
        h5["semantics_frame_valid"] = [False, True]
        h5["timestamps"] = [100, 200]
    dataset = M3EDSemanticFeatureDataset(feature_cache_dir=features.parent,
        target_cache_dir=targets.parent, sequences=["seq"], feature="z")
    assert dataset.readout_provenance["encoder_only"] is True
    assert dataset[0]["feature"].shape == (384, 1, 2)
    torch.save(dict(payload, checkpoint_sha256="b" * 64), features / "000001.pt")
    with pytest.raises(ValueError, match="Semantic feature mismatch"):
        dataset[0]


def test_mixed_legacy_and_encoder_only_sequence_metadata_is_rejected(tmp_path):
    for name in ("seq1", "seq2"):
        features, targets = tmp_path / "features" / name, tmp_path / "targets" / name
        features.mkdir(parents=True)
        targets.mkdir(parents=True)
        metadata = dict(task="m3ed_semantic", features=["z"], label_size=[16, 32],
                        patch_size=16, cached_frame_indices=[1])
        if name == "seq2":
            metadata.update(provenance())
        (features / "metadata.json").write_text(json.dumps(metadata))
        torch.save(dict(sequence_name=name, frame_index=1, timestamp=200,
                        features={"z": torch.ones(384, 1, 2, dtype=torch.float16)}), features / "000001.pt")
        with h5py.File(targets / "targets.h5", "w") as h5:
            h5["semantics_11"] = np.zeros((2, 16, 32), dtype=np.uint8)
            h5["semantics_frame_valid"] = [False, True]
            h5["timestamps"] = [100, 200]
    with pytest.raises(ValueError, match="different readout identities"):
        M3EDSemanticFeatureDataset(feature_cache_dir=tmp_path / "features",
            target_cache_dir=tmp_path / "targets", sequences=["seq1", "seq2"], feature="z")
