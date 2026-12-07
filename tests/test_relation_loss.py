"""Numerical and normal-entry-point checks for the additive relation ablation."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from event_state.losses import CosineRelationDistillationLoss, DistillationLoss
from event_state.training.factory import _build_losses, validate_config


def _oracle(prediction, target):
    student = F.normalize(prediction.float(), dim=-1, eps=1e-12)
    teacher = F.normalize(target.detach().float(), dim=-1, eps=1e-12)
    reference = (teacher @ teacher.transpose(-1, -2)).clamp_min(0)
    keep = reference > .1
    return (F.mse_loss((student @ student.transpose(-1, -2)).clamp_min(0) * keep, reference * keep),
            F.mse_loss((teacher @ student.transpose(-1, -2)).clamp_min(0) * keep, reference * keep))


@pytest.mark.parametrize("weights", [(0, 0), (10, 0), (0, 4), (10, 4)])
def test_relation_arms_preserve_base_and_match_spatial_oracle(weights):
    torch.manual_seed(932)
    prediction = torch.randn(2, 3, 5, 4, requires_grad=True)
    target = torch.randn_like(prediction, requires_grad=True)
    intra, cross = weights
    criterion = CosineRelationDistillationLoss(intra_weight=intra, cross_weight=cross, row_chunk_size=2)
    result = criterion.components(prediction, target)
    base = DistillationLoss(1, 1).components(prediction, target)
    expected_intra, expected_cross = _oracle(prediction, target)
    torch.testing.assert_close(result["base"], base["loss"], rtol=0, atol=0)
    torch.testing.assert_close(result["intra"], expected_intra if intra else expected_intra * 0)
    torch.testing.assert_close(result["cross"], expected_cross if cross else expected_cross * 0)
    expected = base["loss"] + intra * expected_intra + cross * expected_cross
    torch.testing.assert_close(result["loss"], expected)
    actual_gradient, = torch.autograd.grad(result["loss"], prediction, retain_graph=True)
    expected_gradient, = torch.autograd.grad(expected, prediction, retain_graph=True)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    result["loss"].backward()
    assert prediction.grad.isfinite().all()
    assert target.grad is None


def test_relation_frames_are_independent_and_zero_weights_skip_gram_work():
    torch.manual_seed(21)
    prediction, teacher = torch.randn(1, 3, 6, 4), torch.randn(1, 3, 6, 4)
    criterion = CosineRelationDistillationLoss(intra_weight=10, cross_weight=4, row_chunk_size=2)
    result = criterion(prediction, teacher)
    each_frame = torch.stack([criterion(prediction[:, t], teacher[:, t]) for t in range(3)]).mean()
    torch.testing.assert_close(result, each_frame)
    with patch("event_state.losses.cosine_relation.relation_components", side_effect=AssertionError("Gram called")):
        baseline = CosineRelationDistillationLoss()(prediction, teacher)
    torch.testing.assert_close(baseline, DistillationLoss(1, 1)(prediction, teacher), rtol=0, atol=0)


def test_smoke_gradient_diagnostics_are_detached_and_do_not_change_backward():
    torch.manual_seed(39)
    prediction = torch.randn(2, 2, 5, 4, requires_grad=True)
    teacher = torch.randn_like(prediction)
    diagnostic = CosineRelationDistillationLoss(intra_weight=10, cross_weight=4,
                                               row_chunk_size=3, gradient_diagnostics=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = diagnostic.components(prediction, teacher)
    assert prediction.grad is None
    for name in ("base", "intra", "cross"):
        metric = result[f"projected_{name}_grad_norm"]
        assert metric.dtype == torch.float32 and not metric.requires_grad
        gradient, = torch.autograd.grad(result[name], prediction, retain_graph=True)
        torch.testing.assert_close(metric, torch.linalg.vector_norm(gradient))
    torch.testing.assert_close(result["projected_weighted_intra_grad_norm"],
                               10 * result["projected_intra_grad_norm"])
    plain = CosineRelationDistillationLoss(intra_weight=10, cross_weight=4, row_chunk_size=3)
    actual, = torch.autograd.grad(result["loss"], prediction)
    expected, = torch.autograd.grad(plain(prediction, teacher), prediction)
    torch.testing.assert_close(actual, expected)
    with torch.no_grad():
        assert not any("grad_norm" in name for name in diagnostic.components(prediction, teacher))
    assert not any("grad_norm" in name for name in plain.components(prediction, teacher))


@pytest.mark.parametrize("values", [dict(intra_weight=-1), dict(cross_weight=float("nan")),
                                   dict(intra_weight=float("inf")), dict(row_chunk_size=0),
                                   dict(row_chunk_size=1.5), dict(gradient_diagnostics="true")])
def test_relation_configuration_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        CosineRelationDistillationLoss(**values)


def test_factory_and_trainer_use_projected_h_without_activity_selection():
    from test_training_runtime import TinySequenceModel, _make_trainer, _trainer_config, _valid_config

    config = _valid_config()
    config["loss"].update(kind="cosine_relation", intra_weight=10, cross_weight=4,
                          gram_row_chunk_size=2, relation_gradient_diagnostics=True)
    validate_config(config)
    h_loss, z_loss = _build_losses(config)
    assert isinstance(h_loss, CosineRelationDistillationLoss)
    assert type(z_loss) is DistillationLoss
    config["dataset"]["activity_mask"] = True
    with pytest.raises(ValueError, match="activity_mask=false"):
        validate_config(config)
    config["dataset"]["activity_mask"] = False
    config["loss"]["z_objective"]["type"] = "direct_dino"
    with pytest.raises(ValueError, match="requires h distillation"):
        validate_config(config)
    with pytest.raises(ValueError, match="mask=None"):
        h_loss(torch.randn(1, 2, 4), torch.randn(1, 2, 4), mask=torch.ones(1, 2))

    model = TinySequenceModel()
    trainer = _make_trainer(model, _trainer_config(h_enabled=True, z_type="none"))
    trainer.h_distillation_loss = h_loss
    batch = {"events": torch.randn(1, 3, 3, 16, 16),
             "teacher_features": torch.randn(1, 3, 1, 4)}
    result = trainer._forward_objectives(batch)
    expected = h_loss(result["h_prediction"], batch["teacher_features"])
    torch.testing.assert_close(result["loss"], expected)
    result["loss"].backward()
    assert model.h_projector.weight.grad.isfinite().all()
    assert model.temporal_model.weight.grad.isfinite().all()
    assert model.event_encoder.weight.grad.isfinite().all()
    assert model.z_projector.weight.grad is None
