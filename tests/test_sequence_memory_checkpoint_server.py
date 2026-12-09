"""Small Torch CPU fixtures; run on the learning server, never on the Mac.

These exercise the actual final-stage FourStageLSTM path without pretrained
weights, datasets, CUDA, or teacher downloads.  The probe separately measures
the real Stage 1 model, backward pass, and first AdamW allocation on CUDA.
"""

from copy import deepcopy

import pytest
import torch
from torch import nn

from event_state.models.temporal.stages import FourStageLSTM
from event_state.training.sequence_memory import vit_activation_checkpoint


class TinyBlock(nn.Module):
    def __init__(self, index, dropout=0.):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.dropout = nn.Dropout(dropout)
        self.scale = .03 + .002 * index

    def forward(self, tokens, rope=None, *, gain=1.):
        value = self.dropout(torch.tanh(self.linear(tokens)))
        if rope is not None:
            value = value + rope
        return tokens + gain * self.scale * value


class TinyBackbone(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.blocks = nn.ModuleList(TinyBlock(i, dropout) for i in range(12))
        self.norm = nn.LayerNorm(4)
        self.n_storage_tokens = 0
        self.rope_embed = None

    def prepare_tokens_with_masks(self, frames):
        prefix = frames.new_zeros((len(frames), 1, 4))
        return torch.cat((prefix, frames), dim=1), (1, frames.shape[1])


class TinyModel(nn.Module):
    def __init__(self, dropout=0., detach_every=None):
        super().__init__()
        self.event_encoder = nn.Module()
        self.event_encoder.backbone = TinyBackbone(dropout)
        self.temporal_model = FourStageLSTM(4, 6, 4, after_blocks=(12,), residual_skip=True)
        self.temporal_model.stages[0].detach_state_every = detach_every
        self.projector = nn.Linear(4, 3)
        with torch.no_grad():
            self.temporal_model.skip_scale.fill_(.75)
            # Retain enough long-range gradient for an explicit T32 reach test.
            lstm = self.temporal_model.stages[0].lstm
            for name, value in lstm.named_parameters():
                if "bias" in name:
                    value.zero_()
                    value[6:12].fill_(1.5)

    def forward(self, inputs):
        batch, time, tokens, channels = inputs.shape
        z, stages, state = self.temporal_model(self.event_encoder.backbone,
            inputs.reshape(batch * time, tokens, channels), batch, time)
        return self.projector(stages[-1]), z, state


def run(model, inputs, *, enabled, autocast=False, exit_before_backward=False):
    model.train()
    value = inputs.detach().clone().requires_grad_(True)
    torch.manual_seed(12345)
    keys = tuple(model.state_dict())
    with vit_activation_checkpoint(model, enabled=enabled) as metadata:
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            output, z, state = model(value)
            loss = output[:, -1].float().square().mean() + .13 * output[:, -1, :, 0].float().mean()
        if not exit_before_backward:
            loss.backward()
    if exit_before_backward:
        loss.backward()
    assert tuple(model.state_dict()) == keys
    assert all("forward" not in block.__dict__ for block in model.event_encoder.backbone.blocks)
    assert model.training and model.temporal_model.stages[0].lstm.training
    return dict(output=output.detach(), z=z.detach(), state=state, input_grad=value.grad,
        parameter_grads={name: None if param.grad is None else param.grad.clone()
                         for name, param in model.named_parameters()},
        rng_after=torch.rand(5), metadata=metadata)


def assert_equivalent(left, right, *, rtol=1e-5, atol=1e-6):
    for name in ("output", "z", "input_grad", "rng_after"):
        torch.testing.assert_close(left[name], right[name], rtol=rtol, atol=atol)
    assert left["parameter_grads"].keys() == right["parameter_grads"].keys()
    for name, grad in left["parameter_grads"].items():
        other = right["parameter_grads"][name]
        assert (grad is None) == (other is None), name
        if grad is not None:
            torch.testing.assert_close(grad, other, rtol=rtol, atol=atol, msg=name)


@pytest.mark.parametrize("exit_before_backward", [False, True])
def test_final_stage_forward_all_gradients_and_state_keys_match(exit_before_backward):
    torch.manual_seed(27)
    model = TinyModel()
    inputs = torch.randn(1, 5, 2, 4)
    plain = run(deepcopy(model), inputs, enabled=False)
    checked = run(deepcopy(model), inputs, enabled=True, exit_before_backward=exit_before_backward)
    assert_equivalent(plain, checked)
    assert checked["metadata"] == dict(enabled=True, block_count=12, use_reentrant=False,
        preserve_rng_state=True, scope="ViT blocks only")
    assert checked["state"][0][0].grad_fn is not None  # no implicit recurrent detach


def test_dropout_rng_is_preserved_during_recompute():
    torch.manual_seed(28)
    model = TinyModel(dropout=.3)
    inputs = torch.randn(1, 5, 2, 4)
    plain = run(deepcopy(model), inputs, enabled=False)
    checked = run(deepcopy(model), inputs, enabled=True, exit_before_backward=True)
    assert_equivalent(plain, checked)


def test_cpu_bfloat16_autocast_is_recreated_for_backward_outside_autocast():
    torch.manual_seed(29)
    model = TinyModel()
    inputs = torch.randn(5, 2, 4)

    def blocks_only(value, enabled):
        # Keep this autocast fixture independent of CPU BF16 LSTM/oneDNN ISA
        # support: the actual recurrent path is covered by the FP32 fixtures.
        tensor = inputs.clone().requires_grad_(True)
        linear_dtypes = []
        handles = [block.linear.register_forward_hook(
            lambda _module, _inputs, output: linear_dtypes.append(output.dtype))
            for block in value.event_encoder.backbone.blocks]
        try:
            with vit_activation_checkpoint(value, enabled=enabled):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    encoded = tensor
                    for block in value.event_encoder.backbone.blocks:
                        encoded = block(encoded)
                    output = value.projector(encoded)
                    loss = output.float().square().mean()
            loss.backward()  # outside both contexts
        finally:
            for handle in handles:
                handle.remove()
        assert linear_dtypes and set(linear_dtypes) == {torch.bfloat16}
        return dict(output=output.detach(), z=encoded.detach(), input_grad=tensor.grad,
            parameter_grads={name: None if param.grad is None else param.grad.clone()
                             for name, param in value.named_parameters()}, rng_after=torch.zeros(5))

    plain = blocks_only(deepcopy(model), False)
    checked = blocks_only(deepcopy(model), True)
    assert checked["output"].dtype == torch.bfloat16
    # Both executions use the same BF16 arithmetic; recomputation must not
    # silently run FP32 when backward is outside the forward autocast context.
    assert_equivalent(plain, checked, rtol=1e-4, atol=1e-6)


def test_kwargs_rope_and_exact_instance_override_are_restored():
    torch.manual_seed(30)
    model = TinyModel()
    block = model.event_encoder.backbone.blocks[0]
    original = block.forward
    block.forward = original  # a real preexisting instance method override
    plain_input = torch.randn(2, 3, 4, requires_grad=True)
    checked_input = plain_input.detach().clone().requires_grad_(True)
    rope = torch.randn_like(plain_input) * .01
    expected = original(plain_input, rope, gain=.7)
    expected.sum().backward()
    expected_grad = plain_input.grad.clone()
    model.zero_grad(set_to_none=True)
    with vit_activation_checkpoint(model):
        actual = block(checked_input, rope=rope, gain=.7)
    assert block.__dict__["forward"] is original
    actual.sum().backward()
    torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(expected_grad, checked_input.grad)


def test_t32_last_loss_reaches_first_window_and_explicit_detach_breaks_it():
    torch.manual_seed(31)
    model = TinyModel()
    inputs = torch.randn(1, 32, 2, 4)
    plain = run(deepcopy(model), inputs, enabled=False)
    checked = run(deepcopy(model), inputs, enabled=True)
    assert_equivalent(plain, checked)
    assert checked["input_grad"][:, 0].abs().max().item() > 1e-12
    detached_model = deepcopy(model)
    detached_model.temporal_model.stages[0].detach_state_every = 16
    detached = run(detached_model, inputs, enabled=True)
    torch.testing.assert_close(checked["output"], detached["output"], rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(detached["input_grad"][:, :16]).item() == 0
    assert detached["input_grad"][:, 16:].abs().max().item() > 0


def test_restoration_on_error_and_nested_enabled_rejection():
    model = TinyModel()
    blocks = model.event_encoder.backbone.blocks
    with pytest.raises(ValueError, match="fixture"):
        with vit_activation_checkpoint(model):
            with pytest.raises(RuntimeError, match="already enabled"):
                with vit_activation_checkpoint(model):
                    pass
            raise ValueError("fixture")
    assert all("forward" not in block.__dict__ for block in blocks)
