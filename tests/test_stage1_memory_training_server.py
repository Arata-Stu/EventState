"""CPU integration checks for the Stage 1 trainer on the training host."""

import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from event_state.losses import DistillationLoss
from event_state.models.selective_memory import SUPERVISION
from event_state.training.data import CyclingDataIterator
from event_state.training.distributed import NullLogger, ProjectedStudent
from event_state.training.engine import EventStateTrainer
from event_state.training.memory_supervision import memory_gate_loss
from event_state.training.optim import WarmupCosineScheduler, build_optimizer
from test_stage1_selective_memory_server import build_student


def test_gate_labels_use_prewrite_memory_and_detached_online_projection():
    a, b = [1., 0.], [0., 1.]
    teacher = torch.tensor([[a, a, a, b, b]]).unsqueeze(2).requires_grad_()
    project = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        project.weight.copy_(torch.eye(2))
    logits = torch.zeros(1, 5, 1, 2, requires_grad=True)
    outputs = dict(
        memory_logits=logits,
        memory_read=torch.full((1, 5, 1), .5),
        memory_write=torch.zeros(1, 5, 1),
        memory_candidate=torch.tensor([[b, b, a, b, b]]).unsqueeze(2).requires_grad_(),
        memory_previous=torch.tensor([[a, a, b, a, b]]).unsqueeze(2).requires_grad_(),
    )
    loss, metrics = memory_gate_loss(
        outputs, teacher, project, read_weight=2., write_weight=1., **SUPERVISION
    )
    assert loss.item() == pytest.approx(3 * math.log(2))
    assert metrics["memory_supervised_fraction"].item() == .75
    assert metrics["memory_past_weight"].item() == .5
    loss.backward()
    # t0 is excluded. Read saved at t1, write current at t2. At t3,
    # an unstable teacher suppresses the write. t4 is an ambiguous tie.
    expected = torch.tensor([[0, 0], [-2, 1], [2, -1], [2, 1], [0, 0]]) / 6
    torch.testing.assert_close(logits.grad[0, :, 0], expected)
    assert project.weight.grad is teacher.grad is None
    assert outputs["memory_candidate"].grad is outputs["memory_previous"].grad is None


@pytest.mark.parametrize("length", [1, 4])
def test_gate_loss_without_support_preserves_zero_gradient(length):
    tokens = torch.ones(1, length, 2, 3)
    logits = torch.randn(1, length, 2, 2, requires_grad=True)
    outputs = dict(memory_logits=logits, memory_candidate=tokens, memory_previous=tokens,
                   memory_read=logits[..., 0], memory_write=logits[..., 1])
    loss, metrics = memory_gate_loss(
        outputs, tokens, nn.Identity(), read_weight=1., write_weight=1., **SUPERVISION
    )
    loss.backward()
    assert loss.item() == metrics["memory_supervised_fraction"].item() == 0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def _trainer(root, with_lstm):
    torch.manual_seed(284)
    model = build_student(with_lstm)
    config = dict(
        output=dict(directory=str(root)), seed=0,
        teacher=dict(cache_features=True),
        model=dict(temporal=dict(detach_state_every=None), selective_memory=dict(enabled=True)),
        loss=dict(h_distill=dict(enabled=True), z_objective=dict(type="none"),
                  memory=dict(read_weight=1., write_weight=1., **SUPERVISION)),
        training=dict(precision="fp32", max_steps=2, validation_enabled=False, checkpoint_every=1,
                      log_every=1, sampling=dict(mode="mixed", batching="joined")),
    )
    optimizer = build_optimizer(model, dict(lr=.001))
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=2)

    def loader(name):
        return DataLoader([
            dict(events=torch.rand(4, 3, 4, 4), teacher_features=torch.randn(4, 4, 3),
                 sequence_name=name, is_sequence_start=i == 0, is_sequence_end=i == 1)
            for i in range(2)
        ], batch_size=1)

    return EventStateTrainer(
        model=model, teacher=None, train_loader=loader("random"), stream_loader=loader("stream"),
        validation_loader=loader("val"), optimizer=optimizer, scheduler=scheduler,
        h_distillation_loss=DistillationLoss(), z_distillation_loss=DistillationLoss(),
        config=config, checkpoint_config=config, device=torch.device("cpu"), logger=NullLogger(),
    )


@pytest.mark.parametrize("with_lstm", [False, True], ids=["M1", "M2"])
def test_joined_step_and_resume_keep_only_the_event_stream_state(tmp_path, with_lstm):
    trainer = _trainer(tmp_path / "run", with_lstm)
    random = CyclingDataIterator(trainer.train_loader, seed=0)
    stream = CyclingDataIterator(trainer.stream_loader, seed=10000)
    metrics = trainer.train_optimizer_step(random, stream)
    assert metrics["loss"] == pytest.approx(metrics["y_distill_loss"] + metrics["memory_gate_loss"])
    assert metrics["memory_past_weight"] == pytest.approx(.5 * 3 / 4)
    assert metrics["frames_per_update"] == 8 and trainer.global_step == 1
    for name in ("selective_memory", "event_encoder", "h_projector"):
        assert 0 < metrics[f"grad_norm/{name}"] < math.inf
    if with_lstm:
        assert 0 < metrics["grad_norm/temporal"] < math.inf
        assert 0 < metrics["grad_norm/lstm"] < math.inf
        assert metrics["skip_alpha"] == trainer.model.temporal_model.skip_scale.item()
        assert trainer.model.temporal_model.stages[0].lstm.weight_ih_l0.grad.abs().sum() > 0
    assert all(p.grad is None for p in trainer.model.z_projector.parameters())
    assert list(trainer._stream_state_bank) == ["stream"]
    first_state = trainer._stream_state_bank["stream"]
    assert not first_state[1][0].requires_grad
    path = trainer._save(tmp_path / "step1.pt", trainer._training_data_state(random, stream))
    trainer.train_optimizer_step(random, stream)

    resumed = _trainer(tmp_path / "resume", with_lstm)
    resumed.resume(path)
    torch.testing.assert_close(resumed._restored_data_state["stream_state_bank"]["stream"], first_state)
    resumed.fit()
    assert resumed.global_step == 2 and resumed.input_frames_seen == 16
    torch.testing.assert_close(resumed.model.state_dict(), trainer.model.state_dict())
    torch.testing.assert_close(resumed._stream_state_bank, trainer._stream_state_bank)
    validation = resumed.validate()
    assert math.isfinite(validation["val/memory_gate_loss"])
    assert math.isfinite(validation["val/y_projected_cosine"])


def test_zero_initialized_skip_exercises_lstm_weights_after_first_update(tmp_path):
    trainer = _trainer(tmp_path, True)
    with torch.no_grad():
        trainer.model.temporal_model.skip_scale.zero_()
    random = CyclingDataIterator(trainer.train_loader, seed=0)
    stream = CyclingDataIterator(trainer.stream_loader, seed=10000)
    first = trainer.train_optimizer_step(random, stream)
    assert first["grad_norm/temporal"] > 0 and first["grad_norm/lstm"] == 0
    assert first["skip_alpha"] != 0
    second = trainer.train_optimizer_step(random, stream)
    assert second["grad_norm/lstm"] > 0


@pytest.mark.parametrize("wrapped", [False, True])
def test_detach_and_projected_wrapper_keep_gate_supervision_and_causality(tmp_path, wrapped):
    trainer = _trainer(tmp_path, False)
    batch = next(iter(trainer.train_loader))
    baseline = trainer._forward_objectives(batch)
    if wrapped:
        trainer.ddp = ProjectedStudent(trainer.model, h_enabled=True, z_enabled=False)
    else:
        trainer.config["model"]["temporal"]["detach_state_every"] = 2
    result = trainer._forward_objectives(batch)
    torch.testing.assert_close(result["loss"], baseline["loss"])
    torch.testing.assert_close(result["memory_metrics"], baseline["memory_metrics"])
    changed = trainer._forward_objectives(dict(batch, teacher_features=-batch["teacher_features"]))
    for key in ("h", "state"):
        torch.testing.assert_close(result[key], changed[key])
    result["loss"].backward()
    assert trainer.model.selective_memory.controller.gates[-1].bias.grad.abs().sum() > 0
