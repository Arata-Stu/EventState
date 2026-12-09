"""Server-only tiny NumPy/HDF5 ROI fixtures; do not execute on the local Mac."""

import json

import h5py
import numpy as np
import pytest

from tools.summarize_sequence_retention_roi import summarize_h5


def fixture(path):
    scene=dict(timestamps_us=[0,1_000_000,2_000_000],q1_start_us=0,q1_end_us=1_000_000)
    with h5py.File(path,"w") as target:
        target.attrs["scene_json"]=json.dumps(scene)
        target["timestamps_us"]=scene["timestamps_us"]
        target["window_start_us"]=[-1_000_000,0,1_000_000]
        target["elapsed_since_onset_s"]=[0.,1.,2.]
        target["gt_available"]=[True,False,True]
        labels=np.full((3,2,2),255,dtype=np.uint8)
        labels[0]=8;labels[2]=5
        target["target"]=labels
        for condition in ("E1_b12_skip_seq16","E1_b12_skip_seq32"):
            group=target.require_group("predictions/"+condition)
            for mode in ("z","h_keep","h_onset_reset"):
                prediction=np.full((3,2,2),8,dtype=np.uint8)
                if mode=="h_onset_reset":prediction[0]=5
                group[mode]=prediction
    return scene


def test_fixed_roi_reads_lossless_masks_and_preserves_missing_gt_and_timing(tmp_path):
    path=tmp_path/"predictions.h5"
    fixture(path)
    report=summarize_h5(path,[0,0,1,1])
    group=report["groups"]["all"]
    key="E1_b12_skip_seq16_z"
    assert group["frames"]==3 and group["gt_available_frames"]==2
    assert group["metrics"][key]["evaluated_pixels"]==2
    assert group["metrics"][key]["car_IoU"]==.5
    assert group["metrics"][key]["car_recall"]==1
    assert report["elapsed_bins"][0]["metrics"][key]["mIoU"] is None
    assert group["keep_onset_reset_disagreement"]["E1_b12_skip_seq16"]["fraction"]==.5
    assert len(report["source_predictions_sha256"])==64
    assert "no tracking" in report["roi"]["convention"]


def test_missing_gt_must_be_ignore_and_invalid_predictions_are_rejected(tmp_path):
    path=tmp_path/"predictions.h5"
    fixture(path)
    with h5py.File(path,"r+") as value:value["target"][1,0,0]=8
    with pytest.raises(ValueError,match="missing-GT"):
        summarize_h5(path,[0,0,1,1])
    fixture(path)
    with h5py.File(path,"r+") as value:value["predictions/E1_b12_skip_seq16/z"][0,0,0]=255
    with pytest.raises(ValueError,match="class IDs"):
        summarize_h5(path,[0,0,1,1])
