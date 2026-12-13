"""Small CPU tensor checks for the joint Stage 1 memory path on the server."""

import pytest
import torch
from torch import nn

from event_state.models import EventStateModel, IdentityTemporalBackbone, detach_temporal_state
from event_state.models.stage1_memory import Stage1Memory
from event_state.models.temporal.stages import FourStageLSTM
from event_state.training.engine import EventStateTrainer


class Block(nn.Module):
    def forward(self, tokens, rope):
        return tokens


class Backbone(nn.Module):
    n_storage_tokens = 0
    rope_embed = None

    def __init__(self):
        super().__init__()
        self.embed = nn.Conv2d(3, 4, 2, stride=2)
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.Identity()

    def prepare_tokens_with_masks(self, frames):
        x = self.embed(frames)
        prefix = x.new_zeros((len(frames), 1, 4))
        return torch.cat((prefix, x.flatten(2).transpose(1, 2)), dim=1), x.shape[-2:]

    def get_intermediate_layers(self, frames, n):
        tokens, _ = self.prepare_tokens_with_masks(frames)
        return [tokens[:, 1:] for _ in n]


class Encoder(nn.Module):
    embed_dim = 4
    patch_size = 2

    def __init__(self):
        super().__init__()
        self.backbone = Backbone()

    def forward(self, frames):
        return self.backbone.get_intermediate_layers(frames, [11])[0]


def hold_memory(memory):
    # Read at half weight and keep old values after the forced first write.
    with torch.no_grad():
        head = memory.controller.gates[-1]
        head.weight.zero_()
        head.bias.copy_(torch.tensor([0., -1.]))


def build_student(with_lstm):
    if with_lstm:
        temporal = FourStageLSTM(4, 5, 4, after_blocks=[12], residual_skip=True)
        with torch.no_grad():
            temporal.skip_scale.fill_(.7)
    else:
        temporal = IdentityTemporalBackbone(4)
    memory = Stage1Memory(4, 2)
    hold_memory(memory)
    return EventStateModel(Encoder(), temporal, teacher_dim=3, projector_hidden_dim=5,
                           selective_memory=memory)


def test_patch_activity_uses_normalized_green_at_each_position_and_time():
    mean, std = (.53, .8635, .7), (.45, .123, .7)
    memory = Stage1Memory(4, 2, mean, std)
    events = torch.ones(1, 2, 3, 4, 4)
    events[0, 0, 1, 0, 2] = .7
    events[0, 1, 1, 2:, :2] = 0.
    events = (events - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]
    expected = torch.tensor([[[0., .25, 0., 0.], [0., 0., 1., 0.]]])
    for value in (events, events.half()):
        torch.testing.assert_close(memory.patch_activity(value), expected)
    with pytest.raises(ValueError, match="align"):
        memory(torch.randn(1, 2, 5, 4), events)


@torch.no_grad()
def test_batched_memory_matches_independent_d5_sequences():
    torch.manual_seed(15)
    memory = Stage1Memory(4, 2).eval()
    events = torch.randint(2, (2, 3, 3, 4, 4)).float()
    candidates = torch.randn(2, 3, 4, 4)
    result, _ = memory(candidates, events)
    for b in range(2):
        state = None
        for t in range(3):
            mask = (events[b, t, 1] < 1.).float()
            activity = mask.reshape(2, 2, 2, 2).mean(dim=(1, 3)).flatten()
            y, state, read, write, _ = memory.controller(candidates[b, t], activity, state)
            torch.testing.assert_close(result["y"][b, t], y)
            torch.testing.assert_close(result["memory_read"][b, t], read)
            torch.testing.assert_close(result["memory_write"][b, t], write)


def test_hard_write_keeps_features_and_backpropagates_to_both_gates_and_frames_under_amp():
    memory = Stage1Memory(2, 2)
    hold_memory(memory)
    x = torch.tensor([[[[2., -1.]], [[0., 2.]]]], dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, (saved, valid) = memory(x, torch.ones(1, 2, 3, 2, 2))
    assert valid.all() and saved.grad_fn is not None
    assert saved[0, 0].tolist() == [2., -1.]
    assert out["memory_previous"][0, 1, 0].tolist() == [2., -1.]
    assert out["memory_read"].flatten().tolist() == [0., .5]
    assert out["memory_write"].flatten().tolist() == [1., 0.]
    assert out["memory_logits"][0, 1, 0].tolist() == [0., -1.]
    assert out["y"][0, 1, 0].tolist() == [1., .5]
    out["y"][0, 1, 0, 0].backward()
    assert x.grad[0, :, 0, 0].tolist() == [.5, .5]
    assert (memory.controller.gates[-1].bias.grad.abs() > 0).all()


@pytest.mark.parametrize("with_lstm", [False, True], ids=["M1", "M2"])
def test_clip_matches_stream_with_mixed_resets_and_depth_readout(with_lstm):
    torch.manual_seed(17)
    model = build_student(with_lstm).eval()
    events = torch.rand(2, 5, 3, 4, 4)
    with torch.no_grad():
        full = model(events)
        assert full["h"] is full["y"]
        assert full["memory_logits"].shape == (2, 5, 4, 2)
        assert full["memory_candidate"].shape == full["z"].shape
        assert torch.equal(full["z"], full["memory_candidate"]) == (not with_lstm)
        stages, _ = model.forward_depth_stages(events)
        torch.testing.assert_close(stages[-1], full["y"])
        prefix = model(events[:1, :2])
        joined_state = EventStateTrainer._stack_stream_states([prefix["state"], None])
        joined = model(events[:, 2:], joined_state)
        cold = model(events[1:, 2:])
        torch.testing.assert_close(joined["y"][:1], full["y"][:1, 2:])
        torch.testing.assert_close(joined["y"][1:], cold["y"])
        torch.testing.assert_close(joined["memory_candidate"][:1], full["memory_candidate"][:1, 2:])
        assert (joined["memory_write"][0, 0] == 0.).all()
        assert (joined["memory_write"][1, 0] == 1.).all()
        split = EventStateTrainer._split_stream_state(joined["state"], 2)
        torch.testing.assert_close(split[1], cold["state"])
        # Even a valid all-zero token differs from a freshly initialized stream.
        zero_valid = (prefix["state"][0], tuple(
            x if x.dtype == torch.bool else torch.zeros_like(x) for x in prefix["state"][1]))
        step = model(events[:1, 2:3], zero_valid)
        torch.testing.assert_close(step["y"], .5 * step["memory_candidate"])
        with pytest.raises(ValueError, match="GEP activity"):
            model.update_state(full["z"][:, 0])


@pytest.mark.parametrize("with_lstm", [False, True], ids=["M1", "M2"])
def test_final_distillation_path_trains_encoder_controller_projector_and_optional_lstm(with_lstm):
    torch.manual_seed(27)
    model = build_student(with_lstm).train()
    events = torch.rand(2, 4, 3, 4, 4)
    out = model(events)
    saved = detach_temporal_state(out["state"])
    assert out["state"][1][0].requires_grad and not saved[1][0].requires_grad
    model.project_h(out["y"][:, -1]).square().mean().backward()
    gradients = [model.event_encoder.backbone.embed.weight.grad,
                 model.selective_memory.controller.gates[-1].bias.grad,
                 model.h_projector.projection[0].weight.grad]
    if with_lstm:
        gradients.append(model.temporal_model.stages[0].lstm.weight_ih_l0.grad)
    else:
        assert not any(isinstance(module, nn.LSTM) for module in model.modules())
    assert all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)
    assert all(p.grad is None for p in model.z_projector.parameters())
    copy = build_student(with_lstm).eval()
    copy.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(copy(events)["y"], out["y"])
