"""Numerical/gradient checks; run with the server environment, never on the Mac."""

import pytest
import torch
from torch import nn

from event_state.training.engine import EventStateTrainer
from event_state.training.event_dropout import empty_event_input
from event_state.training.observation_mask import apply_observation_mask


MEAN, STD = [.4, .5, .6], [.2, .3, .4]


def recipe(**updates):
    values = dict(enabled=True, probability=1., patch_fraction=.25, suffix_windows=4,
                  recovery_windows=1, min_prefix_windows=2, min_active_pixels=1,
                  min_active_frames=1)
    values.update(updates)
    return values


def white_events(batch=2, windows=8):
    events = torch.empty(batch, windows, 3, 32, 32)
    return empty_event_input(events, representation_type="gep_rgb", normalize_mean=MEAN,
                             normalize_std=STD).expand_as(events).clone()


def apply(events, options=None):
    return apply_observation_mask(events, config=recipe() if options is None else options,
                                  normalize_mean=MEAN, normalize_std=STD)


def test_local_mask_repeats_only_in_suffix_and_preserves_input_prefix_recovery():
    events = white_events()
    events[:, :3, :, :16, :16] = 0
    events[:, 3:7] = 0
    original = events.clone()
    masked, mask, metrics = apply(events)
    assert torch.equal(events, original)
    assert not mask[:, :3].any() and not mask[:, 7:].any()
    assert mask[:, 3:7, 0, 0].all()
    assert mask.sum().item() == 8
    assert torch.equal(masked[:, :3], original[:, :3])
    assert torch.equal(masked[:, 7:], original[:, 7:])
    assert torch.equal(masked[:, :, :, 16:], original[:, :, :, 16:])
    assert torch.equal(masked[:, 3:7, :, :16, :16], white_events()[:, 3:7, :, :16, :16])
    assert metrics["observation_mask_actual_fraction"].item() == .25
    assert metrics["observation_mask_applied_clip_fraction"].item() == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_white_or_suffix_only_events_provide_no_prefix_eligibility(dtype):
    events = white_events().to(dtype)
    events[:, 3:7] = 0
    masked, mask, metrics = apply(events)
    assert not mask.any()
    assert torch.equal(masked, events)
    assert metrics["observation_mask_eligible_fraction"].item() == 0


def test_evidence_thresholds_cap_global_patch_budget_and_seed_is_reproducible():
    events = white_events(batch=4)
    events[:, :3] = 0
    options = recipe()
    options["probability"] = .5
    options["patch_fraction"] = .5
    torch.manual_seed(521)
    first = apply(events, options)[1]
    torch.manual_seed(521)
    second = apply(events, options)[1]
    assert torch.equal(first, second)
    selected = first[:, 3].flatten(1).sum(dim=1)
    assert ((selected == 0) | (selected == 2)).all()
    events = white_events(batch=1)
    events[:, 0, :, 0, 0] = 0
    options = recipe()
    options["min_active_pixels"] = 2
    assert not apply(events, options)[1].any()
    options["min_active_pixels"] = 1
    options["min_active_frames"] = 2
    assert not apply(events, options)[1].any()
    events[:, 1, :, 0, 0] = 0
    options["patch_fraction"] = 1.
    _, mask, metrics = apply(events, options)
    assert mask[:, 3:7, 0, 0].all() and mask.sum().item() == 4
    assert metrics["observation_mask_target_fraction"].item() == 1.
    assert metrics["observation_mask_actual_fraction"].item() == .25


def test_disabled_mask_is_exact_identity_and_does_not_consume_rng():
    events = white_events()
    torch.manual_seed(67)
    before = torch.get_rng_state().clone()
    masked, mask, metrics = apply(events, recipe(enabled=False))
    assert masked is events and not mask.any() and metrics == {}
    assert torch.equal(before, torch.get_rng_state())


def test_mask_preserves_gradient_path_through_observed_prefix_and_incoming_state():
    events = white_events(batch=1)
    events[:, :3, :, :16, :16] = 0
    events.requires_grad_()
    initial_state = torch.tensor(0., requires_grad=True)
    masked, _, _ = apply(events)
    state = initial_state
    for frame in masked[:, :7].unbind(dim=1):
        state = .75 * state + frame.mean()
    state.backward()
    assert initial_state.grad.abs() > 0
    assert events.grad[:, :3, :, :16, :16].abs().sum() > 0
    assert events.grad[:, 3:7, :, :16, :16].abs().sum() == 0
    assert events.grad[:, 3:7, :, 16:].abs().sum() > 0


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_encoder = nn.Conv2d(3, 4, 16, 16)
        self.temporal_model = nn.Linear(4, 4)
        self.h_projector = nn.Linear(4, 4)
        self.z_projector = nn.Linear(4, 4)
        self.last_events = None

    def forward_sequence(self, events, state=None):
        self.last_events = events
        batch, windows, channels, height, width = events.shape
        z = self.event_encoder(events.reshape(-1, channels, height, width)).flatten(2).transpose(1, 2)
        z = z.reshape(batch, windows, 4, 4)
        h = self.temporal_model(z)
        return dict(z=z, h=h, state=h[:, -1].unsqueeze(0))

    def project_h(self, value):
        return self.h_projector(value)

    def project_z(self, value):
        return self.z_projector(value)


class RecordingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask = "not called"

    def components(self, prediction, target, mask=None):
        self.mask = mask
        loss = (prediction-target).square().mean()
        return dict(loss=loss, cosine=loss, mse=loss)


def trainer():
    model, loss = RecordingModel(), RecordingLoss()
    config = dict(training=dict(precision="fp32", observation_mask=recipe()),
                  dataset=dict(representation=dict(type="gep_rgb", normalize_mean=MEAN, normalize_std=STD)),
                  teacher=dict(cache_features=True), model=dict(temporal=dict(detach_state_every=None)),
                  loss=dict(h_distill=dict(enabled=True), z_objective=dict(type="none")),
                  output=dict(directory="."))
    return EventStateTrainer(model=model, teacher=None, train_loader=None, validation_loader=None,
                             optimizer=None, scheduler=None, h_distillation_loss=loss,
                             z_distillation_loss=RecordingLoss(), config=config,
                             device=torch.device("cpu"), logger=object(), checkpoint_config=config)


def batch(name):
    events = white_events(batch=1)
    events[:, :3, :, :16, :16] = 0
    events[:, 3:7] = 0
    return dict(events=events, teacher_features=torch.randn(1, 8, 4, 4),
                sequence_name=[name], is_sequence_start=torch.tensor([True]))


def test_training_keeps_all_teacher_tokens_equal_weight_and_evaluation_is_unmasked():
    worker, source = trainer(), batch("s")
    original, target = source["events"].clone(), source["teacher_features"].clone()
    result = worker._forward_objectives(source)
    assert result["observation_mask"].any()
    assert torch.equal(source["events"], original) and torch.equal(result["teacher"], target)
    assert worker.h_distillation_loss.mask is None
    result["loss"].backward()
    assert worker.model.event_encoder.weight.grad.abs().sum() > 0
    assert worker.model.temporal_model.weight.grad.abs().sum() > 0
    worker.model.eval()
    with torch.no_grad():
        result = worker._forward_objectives(source)
    assert result["observation_mask"] is None and result["observation_mask_metrics"] == {}
    assert torch.equal(worker.model.last_events, original)


def test_joined_random_and_stream_receive_one_mask_application_after_merging(monkeypatch):
    import event_state.training.engine as engine

    worker = trainer()
    stream, random = batch("s"), batch("r")
    calls = []
    original = engine.apply_observation_mask
    def recording(events, **kwargs):
        calls.append(events.shape[0])
        return original(events, **kwargs)
    monkeypatch.setattr(engine, "apply_observation_mask", recording)
    result = worker._stream_forward(stream, event_dropout_mask=None, random_batch=random)
    assert calls == [2]
    assert result["observation_mask"].flatten(1).any(dim=1).all()
    assert list(worker._stream_state_bank) == ["s"]
    assert not worker._stream_state_bank["s"].requires_grad
