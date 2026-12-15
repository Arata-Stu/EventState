"""Small CPU-only teacher PCA and same-window gate diagnostics, run on the server."""

import json

import numpy as np
import pytest
import torch

from event_state.evaluation.selective_memory_features import (
    MEMORY,
    READOUTS,
    FeatureProjection,
    fit_teacher,
    stats_keys,
)


def inputs():
    # All the variation in these readouts lives outside the first three channels.
    teacher = torch.zeros(880, 384)
    teacher[:, -1] = 1
    student = {name: teacher.clone() for name in READOUTS}
    past = {key: torch.zeros(880) for key in MEMORY}
    write = {key: torch.ones(880) for key in MEMORY}
    return teacher, student, past, write


def test_one_teacher_basis_for_maps_and_frames():
    teacher, student, past, write = inputs()
    generator = torch.Generator().manual_seed(13)
    teacher = torch.randn(teacher.shape, generator=generator)
    fit = json.loads(json.dumps(fit_teacher([teacher]), allow_nan=False))
    assert fit["source"] == "teacher" and fit["percentiles"] == [1, 99]
    axes = np.asarray(fit["axes"])
    assert (axes[np.abs(axes).argmax(axis=0), np.arange(3)] > 0).all()
    projector = FeatureProjection(fit, "cpu")
    for key in student:
        student[key] = teacher * 2
    view, stats = projector.render(teacher, student, past, write)
    assert tuple(stats) == stats_keys()
    reference = view["colors"]["teacher"]
    assert reference.shape == (22, 40, 3) and reference.dtype == np.uint8
    for name in READOUTS:
        assert np.array_equal(reference, view["colors"][name])
        assert view["cosine"][name] == pytest.approx(1.0)
    assert np.ptp(reference) > 100
    student["E0"] = -teacher
    later, _ = projector.render(-teacher, student, past, write)
    assert np.array_equal(later["colors"]["M1"], reference)
    assert not np.array_equal(later["colors"]["E0"], reference)
    assert np.array_equal(later["colors"]["E0"], later["colors"]["teacher"])


def test_diagnostics_use_full_tokens_and_overlap_weights_even_if_pca_hides_change():
    teacher, student, past, write = inputs()
    # A constant reference gives a degenerate PCA. Every colour is neutral.
    projector = FeatureProjection(fit_teacher([teacher]), "cpu")
    student["M1_pre"][:2] = teacher[:2].roll(-1, dims=-1)
    student["M1"][1] *= -1
    past["M1"][:2] = 1
    write["M1"][:2] = 0
    past["M2"][0] = .5
    write["M2"][0] = 0
    roi = (14, 0, 24, 16)  # 2/10 of the ROI in the first patch and 8/10 in the second.
    view, stats = projector.render(teacher, student, past, write, roi)
    assert tuple(stats) == stats_keys(roi)
    assert all((rgb == 128).all() for rgb in view["colors"].values())
    assert all(view[key]["M1"].shape == (22, 40) for key in ("past", "write", "delta"))
    assert view["delta"]["M1"][0, :2].tolist() == [1., -1.]
    assert stats["M1_delta"] == 0
    assert stats["roi_M1_pre_cos"] == 0
    assert stats["roi_M1_cos"] == pytest.approx(-.6)
    assert stats["roi_M1_delta"] == pytest.approx(-.6)
    assert stats["M1_past"] == pytest.approx(2 / 880)
    assert stats["roi_M2_past"] == pytest.approx(.1)
    assert stats["roi_M2_write"] == pytest.approx(.8)
    assert stats["roi_M2_delta"] == 0
    json.dumps(stats, allow_nan=False)


def test_bad_teacher_or_mismatched_grid_fails_closed():
    teacher, student, past, write = inputs()
    with pytest.raises(ValueError):
        fit_teacher([])
    with pytest.raises(ValueError):
        fit_teacher([teacher[:30]])
    with pytest.raises(ValueError):
        fit_teacher([torch.zeros_like(teacher)])
    projector = FeatureProjection(fit_teacher([teacher]), "cpu")
    with pytest.raises(ValueError, match="ROI"):
        projector.render(teacher, student, past, write, (0, 0, 640, 360))
    with pytest.raises(ValueError, match="grid"):
        projector.render(teacher, dict(student, E1=student["E1"][:-1]), past, write)
    write["M2"][15] = .7
    with pytest.raises(ValueError, match="gate"):
        projector.render(teacher, student, past, write)
    write["M2"][15] = 1
    student["M1_pre"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="cosine"):
        projector.render(teacher, student, past, write)
