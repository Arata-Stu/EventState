"""Numerical Stage 1 probe fixtures; execute on the server, never on the Mac."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf

from event_state.losses import DistillationLoss
from event_state.models.temporal.lstm import PatchwiseLSTM
from event_state.training.engine import EventStateTrainer
from event_state.training.optim import WarmupCosineScheduler, build_optimizer
from event_state.training import sequence_memory_probe as probe


class MiniStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_encoder = nn.Linear(3, 4)
        self.temporal_model = PatchwiseLSTM(4, 4, 4)
        self.h_projector = nn.Linear(4, 4)
        self.z_projector = nn.Linear(4, 4)

    def forward_sequence(self, events, state=None):
        z = self.event_encoder(events.mean(dim=(-2, -1)))[:, :, None]
        h, state = self.temporal_model(z, state)
        return dict(z=z, h=h, state=state)

    def project_h(self, value):
        return self.h_projector(value)

    def project_z(self, value):
        return self.z_projector(value)


class BatchIterator:
    epoch = 0

    def __init__(self, name):
        self.name, self.count = name, 0

    def __next__(self):
        start = self.count * 5
        self.count += 1
        return dict(events=torch.ones(1, 5, 3, 2, 2) * .13,
                    teacher_features=torch.ones(1, 5, 1, 4) * .27,
                    timestamps=torch.arange(start + 1, start + 6)[None],
                    frame_indices=torch.arange(start + 1, start + 6)[None],
                    event_counts=torch.ones(1, 5, dtype=torch.long),
                    sequence_name=[self.name], is_sequence_start=torch.tensor([start == 0]))


@pytest.mark.parametrize("batching", ["joined", "separate"])
def test_native_stage1_step_runs_actual_backward_and_adamw_with_state_carry(batching, tmp_path):
    torch.manual_seed(41)
    model = MiniStudent()
    cfg = OmegaConf.create(dict(
        output=dict(directory=str(tmp_path)), teacher=dict(cache_features=True),
        dataset=dict(activity_mask=False), model=dict(temporal=dict(detach_state_every=None)),
        loss=dict(h_distill=dict(enabled=True), z_objective=dict(type="none", weight=0)),
        training=dict(precision="fp32", gradient_accumulation=1, gradient_clip=1,
                      sampling=dict(batching=batching, random_weight=1, stream_weight=1))))
    optimizer = build_optimizer(model, dict(type="adamw", lr=.001, weight_decay=.01))
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=10)
    trainer = EventStateTrainer(model=model, teacher=None, train_loader=None, stream_loader=None,
        validation_loader=None, optimizer=optimizer, scheduler=scheduler,
        h_distillation_loss=DistillationLoss(cosine_weight=1, mse_weight=1),
        z_distillation_loss=DistillationLoss(cosine_weight=1, mse_weight=1),
        config=cfg, checkpoint_config=cfg, device=torch.device("cpu"), logger=SimpleNamespace())
    random_iter, stream_iter = BatchIterator("random"), BatchIterator("stream")
    for _ in range(2):
        metrics = trainer.train_optimizer_step(random_iter, stream_iter)
        assert metrics["grad_norm/event_encoder"] > 0
        assert metrics["grad_norm/temporal"] > 0
        assert metrics["optimizer_step_skipped"] == 0
        assert metrics["frames_per_update"] == 10
    assert trainer.global_step == trainer.optimizer_attempts == 2
    assert trainer.input_frames_seen == 20
    assert trainer._stream_state_bank
    hidden, cell = trainer._stream_state_bank["stream"]
    assert hidden.grad_fn is None and cell.grad_fn is None
    assert hidden.norm() > 0
    probe.assert_actual_update(probe.optimizer_state_evidence(optimizer, model), 2)


def test_production_lstm_full_gradient_reaches_first_window_but_detach32_does_not():
    def run(cutoff):
        model = PatchwiseLSTM(1, 1, 1, detach_state_every=cutoff)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.lstm.weight_ih_l0[2, 0] = .2
            model.lstm.bias_ih_l0[1] = 5  # retain a measurable first-window path
            model.output_projection.weight.fill_(1)
        values = torch.zeros(1, 65, 1, 1, requires_grad=True)
        with torch.no_grad():
            values[0, 0, 0, 0] = 1
        output, _ = model(values)
        output[:, -1].sum().backward()
        return values.grad
    assert run(None)[0, 0].abs().sum() > 0
    assert run(32)[0, 0].count_nonzero() == 0


def test_observed_cpu_payload_hashes_actual_teacher_and_events_without_retaining_tensors():
    iterator = probe.ObservedIterator(BatchIterator("train"), "stream")
    batch = next(iterator)
    record = iterator.records[0]
    assert record["events_sha256"] == probe.cpu_payload_sha256(batch["events"])
    assert record["teacher_sha256"] == probe.cpu_payload_sha256(batch["teacher_features"])
    altered = batch["teacher_features"].clone()
    altered.flatten()[0] += 1
    assert record["teacher_sha256"] != probe.cpu_payload_sha256(altered)
    assert not any(isinstance(x, torch.Tensor) for x in record.values())


@pytest.mark.parametrize("error,expected", [
    (torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate"), True),
    (RuntimeError("CUDA out of memory. Tried to allocate"), True),
    (RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED"), False),
    (RuntimeError("DefaultCPUAllocator: not enough memory"), False),
    (MemoryError("not enough memory"), False),
    (ValueError("cached teacher mismatch"), False),
])
def test_oom_classification_is_cuda_specific(error, expected):
    assert probe.is_cuda_oom(error) is expected


def test_amp_skips_are_not_a_successful_memory_fit():
    zero = {name: dict(max_optimizer_step=0, parameters_with_optimizer_state=0)
            for name in ("event_encoder", "temporal", "h_projector")}
    with pytest.raises(RuntimeError, match="AMP skips alone"):
        probe.assert_actual_update(zero, 0)
    with pytest.raises(RuntimeError, match="No actual AdamW"):
        probe.assert_actual_update(zero, 1)


@pytest.mark.parametrize("name", ["loss", "h_distill_loss", "h_projected_cosine"])
def test_nonfinite_forward_metrics_abort_even_when_amp_would_skip(name):
    metrics = dict(loss=.2, h_distill_loss=.2, h_projected_cosine=.93,
                   grad_norm=float("inf"), optimizer_step_skipped=1.)
    metrics[name] = float("nan")
    with pytest.raises(FloatingPointError, match=name):
        probe.assert_finite_forward_metrics(metrics)


def test_amp_gradient_overflow_is_permitted_when_forward_metrics_are_finite():
    metrics = dict(loss=.2, h_distill_loss=.2, h_projected_cosine=.93,
                   grad_norm=float("inf"), optimizer_step_skipped=1.)
    probe.assert_finite_forward_metrics(metrics)
    assert probe.finite_metrics(metrics)["grad_norm"] is None


def test_full_gradient_config_rejects_native_within_clip_cutoff():
    model = MiniStudent()
    cfg = OmegaConf.create(dict(model=dict(temporal=dict(detach_state_every=None))))
    assert probe.full_gradient_config(model, cfg)["within_clip_detach"] is None
    model.temporal_model.detach_state_every = 32
    with pytest.raises(ValueError, match="Within-clip detach"):
        probe.full_gradient_config(model, cfg)


def test_temporal_observer_records_nonzero_detached_lanes_and_releases_hook():
    model = SimpleNamespace(temporal_model=nn.Module())
    observer = probe.TemporalObserver(model)
    hidden = torch.tensor([[[1., 2.], [0., 0.]]])
    state = ((hidden, hidden.clone()),)
    observer._before(model.temporal_model, (None, None, 2, 64, state))
    record = observer.records[0]
    assert record["supplied_state"] and record["state_all_detached"]
    assert record["hidden_lane_norms"][0] > 0
    assert record["hidden_lane_norms"][1] == 0
    observer.close()
    assert not model.temporal_model._forward_pre_hooks
    assert not model.temporal_model._forward_hooks


@pytest.mark.parametrize("profile", ("joined", "separate", "checkpoint_separate"))
def test_long_clip_one_segment_policy_reaches_native_loader_config(profile, tmp_path, monkeypatch):
    from event_state.dense import common_protocol
    from tools.sequence_memory_protocol import STREAM_POLICY, stream_layout
    monkeypatch.setattr(common_protocol, "audit_common", lambda _raw: None)
    source = dict(dataset=dict(name="m3ed", train_sequences=["a", "b", "c"]),
        training=dict(sampling=dict(stream_segments_per_sequence=2)), teacher=dict(cache_features=True),
        model=dict(temporal=dict(after_blocks=[12], residual_skip=True), event_encoder={}),
        loss=dict(h_distill=dict(enabled=True), z_objective=dict(type="none")), output={})
    plan = dict(source=dict(config=source), split=dict(train=["a", "b", "c"]),
        paths=dict(prepared_root=str(tmp_path), teacher_cache_dir=str(tmp_path), teacher_checkpoint="fixture.pth"),
        measurement=dict(seed=0), stream_policy=STREAM_POLICY)
    layout = stream_layout(plan, 1024, dict(a=8500, b=1500, c=4500))
    cfg = probe.runtime_config(plan, profile, 1024, tmp_path, torch.device("cpu"), stream_layout=layout)
    assert cfg.dataset.sequence_length == 1024
    assert cfg.training.sampling.stream_segments_per_sequence == 1
    assert cfg.training.sampling.batching == "joined"  # common input sampler before execution switch
    assert cfg.model.temporal.detach_state_every is None
    assert cfg.model.event_encoder.pretrained_init is False
