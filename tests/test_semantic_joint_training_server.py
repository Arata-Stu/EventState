"""Torch fixtures for the learning server; do not execute on the local Mac."""
import copy

import pytest
import torch
from torch import nn

from event_state.segmentation.head import EventStateSegmentationHead
from event_state.segmentation import joint_training as joint


class TinyJoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_encoder = nn.Linear(3, 4)
        self.temporal_model = nn.Linear(4, 4)
        self.h_projector = nn.Linear(4, 4)
        self.z_projector = nn.Linear(4, 4)
        self.seen = []

    def forward(self, events, state=None):
        values, z_values = [], []
        for t in range(events.shape[1]):
            self.seen.append(state is None)
            z = self.event_encoder(events[:, t].mean(dim=(-2, -1)))
            state = torch.tanh(self.temporal_model(z) + (0 if state is None else .65 * state))
            h = z + state
            values.append(h[:, None].expand(-1, 22 * 40, -1))
            z_values.append(z[:, None].expand(-1, 22 * 40, -1))
        return dict(h=torch.stack(values, dim=1), z=torch.stack(z_values, dim=1), state=state)


def fixture():
    torch.manual_seed(73)
    model = TinyJoint()
    head = EventStateSegmentationHead(in_channels=4, num_classes=11,
                                     output_size=(2, 3), head_type="linear")
    return model, head


def sample(frames=4):
    return dict(events=torch.randn(frames, 3, 2, 3),
                semantics_11=torch.full((frames, 2, 3), 8, dtype=torch.uint8),
                semantics_frame_valid=torch.tensor([False] * (frames - 1) + [True]))


def test_identical_schedule_independent_of_global_rng_and_policy():
    keep = joint.JointSchedule([3, 7, 11], {"trainA": [0, 1], "trainB": [8, 9, 10]}, seed=0)
    reset = joint.JointSchedule([3, 7, 11], {"trainA": [0, 1], "trainB": [8, 9, 10]}, seed=0)
    left = [keep.next() for _ in range(20)]
    torch.randn(999)
    right = [reset.next() for _ in range(20)]
    assert left == right
    for epoch in range(4):
        epoch_items = [x for x in left if x["stream_epoch"] == epoch]
        indices = [x["stream_index"] for x in epoch_items]
        assert indices in ([0, 1, 8, 9, 10], [8, 9, 10, 0, 1])
        assert sum(x["stream_reset"] for x in epoch_items) == 2


def test_stream_keeps_clip_state_and_detaches_only_at_boundary():
    model, _ = fixture()
    a = torch.randn(1, 3, 3, 2, 3, requires_grad=True)
    first = joint.forward_clip(model, a, policy="keep")
    detached = joint.detach_state(first["state"])
    assert first["state"].grad_fn is not None
    assert detached.grad_fn is None
    b = torch.randn(1, 2, 3, 2, 3, requires_grad=True)
    carried = joint.forward_clip(model, b, policy="keep", state=detached)
    carried["h"].sum().backward()
    assert a.grad is None
    assert b.grad.abs().sum() > 0
    assert model.seen == [True, False, False, False, False]


def test_per_window_reset_never_accepts_carried_state():
    model, _ = fixture()
    inputs = torch.randn(1, 4, 3, 2, 3)
    result = joint.forward_clip(model, inputs, policy="reset", state=torch.ones(1, 4))
    assert result["state"] is None
    assert model.seen == [True] * 4


def test_unlabeled_earlier_inputs_receive_temporal_ce_gradient_only_in_keep():
    initial, head = fixture()
    targets = torch.full((4, 2, 3), 255, dtype=torch.long)
    targets[-1] = 8
    gradients = {}
    for policy in ("keep", "reset"):
        model = copy.deepcopy(initial)
        values = torch.randn(1, 4, 3, 2, 3, requires_grad=True)
        output = joint.forward_clip(model, values, policy=policy)
        loss = joint.semantic_loss(head, output["h"], targets, denominator=6)
        loss.backward()
        gradients[policy] = values.grad
        assert len(model.seen) == 4
    assert gradients["keep"][0, :-1].abs().sum() > 0
    assert gradients["reset"][0, :-1].count_nonzero() == 0


@pytest.mark.parametrize("policy", ["keep", "reset"])
def test_ce_updates_encoder_temporal_and_head_without_projector_or_teacher(policy):
    model, head = fixture()
    groups = joint.trainable_groups(model, head, dict(encoder_lr=.01, head_lr=.02))
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    before = {g["name"]: [p.detach().clone() for p in g["params"]] for g in groups}
    data = sample()
    labels, support = joint.supervision(data)
    loss, _ = joint.branch_backward(model, head, data, labels, policy=policy,
                                   state=None, denominator=support, device="cpu", precision="fp32")
    assert loss > 0
    joint.assert_finite_gradients(groups)
    assert all(v > 0 for v in joint.gradient_norms(groups).values())
    optimizer.step()
    for group in groups:
        assert any(not torch.equal(old, p) for old, p in zip(before[group["name"]], group["params"]))
    assert all(p.grad is None and not p.requires_grad for p in model.h_projector.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.z_projector.parameters())


def test_both_branch_losses_use_the_same_total_valid_pixel_denominator():
    model, head = fixture()
    data = sample(4)
    labels, support = joint.supervision(data)
    h = joint.forward_clip(model, data["events"][None], policy="keep")["h"]
    whole = joint.semantic_loss(head, h, labels, denominator=support)
    half = joint.semantic_loss(head, h, labels, denominator=2 * support)
    torch.testing.assert_close(whole, 2 * half)
    assert torch.isfinite(whole)


def test_all_unlabeled_stream_clip_still_advances_state_without_backward():
    model, head = fixture()
    data = sample(3)
    data["semantics_frame_valid"][:] = False
    labels, support = joint.supervision(data)
    assert support == 0
    loss, state = joint.branch_backward(model, head, data, labels, policy="keep",
                                       state=None, denominator=6, device="cpu", precision="fp32")
    assert loss == 0 and len(model.seen) == 3
    assert state is not None and state.grad_fn is None
    assert all(p.grad is None for p in model.parameters())


def test_nonfinite_gradient_aborts_before_optimizer_can_consume_next_schedule_item():
    model, head = fixture()
    groups = joint.trainable_groups(model, head, dict(encoder_lr=.01, head_lr=.02))
    for group in groups:
        for p in group["params"]:
            p.grad = torch.zeros_like(p)
    groups[0]["params"][0].grad.flatten()[0] = float("nan")
    before = [p.detach().clone() for group in groups for p in group["params"]]
    with pytest.raises(FloatingPointError, match="Non-finite encoder"):
        joint.assert_finite_gradients(groups)
    assert all(torch.equal(a, b) for a, b in zip(before, [p for g in groups for p in g["params"]]))


def test_native_transform_uses_exact_center_rows_and_source_normalization():
    events = torch.arange(360).view(1, 1, 360, 1).expand(2, 3, 360, 640).float() / 359
    transform = joint.NativeM3EDTransform([.1, .2, .3], [.5, .4, .3])
    result, rgb = transform(events, None)
    expected = (events[:, :, 4:356, :] - transform.mean) / transform.std
    assert result.shape == (2, 3, 352, 640) and rgb is None
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mean,std", [([float("nan")] * 3, [1] * 3),
                                      ([0] * 3, [float("inf")] * 3),
                                      ([0] * 3, [0] * 3)])
def test_invalid_normalization_fails(mean, std):
    with pytest.raises(ValueError, match="normalization"):
        joint.NativeM3EDTransform(mean, std)


class TinyNativeLSTM(nn.Module):
    """Use the production PatchwiseLSTM, including its actual nn.LSTM leaf."""
    def __init__(self):
        super().__init__()
        from event_state.models.temporal.lstm import PatchwiseLSTM
        self.event_encoder = nn.Sequential(nn.Linear(3, 4), nn.Dropout(.7))
        self.temporal_model = PatchwiseLSTM(4, 4, 4)

    def forward(self, events, state=None):
        z = self.event_encoder(events.mean(dim=(-2, -1)))
        z = z[:, :, None].expand(-1, -1, 22 * 40, -1)
        u, state = self.temporal_model(z, state)
        return dict(z=z, h=z + u, state=state)


def native_lstm_backward(device, policy):
    torch.manual_seed(28)
    model = TinyNativeLSTM().to(device)
    head = EventStateSegmentationHead(in_channels=4, num_classes=11,
                                     output_size=(2, 3), head_type="linear").to(device)
    mode = joint.configure_joint_training_mode(model, head)
    assert not model.training and not head.training
    assert not model.event_encoder[1].training
    assert not model.temporal_model.training
    assert model.temporal_model.lstm.training
    assert mode["lstm_modules"] == [{"name": "temporal_model.lstm", "num_layers": 1,
                                      "dropout": 0., "training": True}]
    groups = joint.trainable_groups(model, head, dict(encoder_lr=.01, head_lr=.02))
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    initial = {g["name"]: [p.detach().clone() for p in g["params"]] for g in groups}
    data = sample(3)
    labels, support = joint.supervision(data)
    loss, state = joint.branch_backward(model, head, data, labels, policy=policy,
                                       state=None, denominator=support, device=device, precision="fp32")
    assert loss > 0
    joint.assert_finite_gradients(groups)
    assert all(value > 0 for value in joint.gradient_norms(groups).values())
    optimizer.step()
    for group in groups:
        assert any(not torch.equal(before, p) for before, p in zip(initial[group["name"]], group["params"]))
    assert (state is None) == (policy == "reset")


@pytest.mark.parametrize("policy", ["keep", "reset"])
def test_real_patchwise_lstm_cpu_backward(policy):
    native_lstm_backward("cpu", policy)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.backends.cudnn.is_available(),
                    reason="Requires a server CUDA GPU and cuDNN; CPU preflight skips this case")
def test_real_patchwise_lstm_cuda_cudnn_backward():
    with torch.backends.cudnn.flags(enabled=True):
        for policy in ("keep", "reset"):
            native_lstm_backward("cuda:0", policy)


def weighted_ce_fixture():
    torch.manual_seed(25)
    # Identity head consumes native token-to-map output: [T,11,1,3].
    h = torch.randn(1, 2, 3, 11, requires_grad=True)
    targets = torch.tensor([[[0, 5, 8]], [[3, 255, 8]]])
    weights = [0.5 if i in (0, 5) else 1.0 for i in range(11)]
    return h, targets, weights


def test_weighted_ce_uses_the_fixed_background_road_mapping_and_ignores_255():
    h, labels, weights = weighted_ce_fixture()
    assert joint.weighted_label_support(labels, weights) == 4.0
    diagnostics = {}
    loss = joint.semantic_loss(nn.Identity(), h, labels, denominator=4., grid=(1, 3),
                               class_weights=weights, diagnostics=diagnostics)
    logits = h[0].permute(0, 2, 1).unsqueeze(2)
    expected = torch.nn.functional.cross_entropy(logits, labels, ignore_index=255,
                                                 weight=torch.tensor(weights), reduction="mean")
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert h.grad is not None and h.grad.abs().sum() > 0
    assert h.grad[0, 1, 1].count_nonzero() == 0
    assert diagnostics["class_valid_pixels"] == [1, 0, 0, 1, 0, 1, 0, 0, 2, 0, 0]
    assert diagnostics["weight_sum"] == 4.
    for c in range(11):
        assert diagnostics["class_ce_sum_weighted"][c] == pytest.approx(
            weights[c] * diagnostics["class_ce_sum_unweighted"][c])
    assert sum(diagnostics["class_ce_sum_weighted"]) / 4 == pytest.approx(float(loss))


def test_sequential_weighted_rs_backward_equals_one_joint_weighted_mean():
    h, labels, weights = weighted_ce_fixture()
    reference = h.detach().clone().requires_grad_()
    support = joint.weighted_label_support(labels, weights)
    assert support == (joint.weighted_label_support(labels[:1], weights)
                       + joint.weighted_label_support(labels[1:], weights))
    total = 0.
    for i in range(2):
        loss = joint.semantic_loss(nn.Identity(), h[:, i:i + 1], labels[i:i + 1],
            denominator=support, grid=(1, 3), class_weights=weights)
        total += float(loss.detach())
        loss.backward()
    logits = reference[0].permute(0, 2, 1).unsqueeze(2)
    expected = torch.nn.functional.cross_entropy(logits, labels, ignore_index=255,
        weight=torch.tensor(weights), reduction="mean")
    expected.backward()
    assert total == pytest.approx(float(expected))
    torch.testing.assert_close(h.grad, reference.grad)


def test_all_one_weights_equal_original_ce_and_uniform_rescaling_cancels():
    h, labels, _ = weighted_ce_fixture()
    logits = h[0].permute(0, 2, 1).unsqueeze(2)
    expected = torch.nn.functional.cross_entropy(logits, labels, ignore_index=255)
    assert joint.weighted_label_support(labels) == 5.
    for weights in (None, [1.] * 11, [2.] * 11):
        loss = joint.semantic_loss(nn.Identity(), h, labels,
            denominator=joint.weighted_label_support(labels, weights),
            grid=(1, 3), class_weights=weights)
        torch.testing.assert_close(loss, expected)


def test_weighted_unlabeled_stream_still_advances_state_and_logs_zero_class_support():
    model, head = fixture()
    data = sample(3)
    data["semantics_frame_valid"][:] = False
    labels, support = joint.supervision(data)
    weights = [.5 if i in (0, 5) else 1. for i in range(11)]
    assert support == 0 and joint.weighted_label_support(labels, weights) == 0.
    diagnostics = {}
    loss, state = joint.branch_backward(model, head, data, labels, policy="keep",
        state=None, denominator=2., class_weights=weights, diagnostics=diagnostics,
        device="cpu", precision="fp32")
    assert loss == 0 and state is not None and state.grad_fn is None
    assert len(model.seen) == 3
    assert diagnostics["weight_sum"] == 0 and diagnostics["class_valid_pixels"] == [0] * 11
    assert diagnostics["class_ce_sum_unweighted"] == [0.] * 11
    assert diagnostics["class_ce_sum_weighted"] == [0.] * 11
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("policy", ["keep", "reset"])
def test_weighted_ce_updates_encoder_temporal_and_head(policy):
    model, head = fixture()
    groups = joint.trainable_groups(model, head, dict(encoder_lr=.01, head_lr=.02))
    optimizer = torch.optim.AdamW(groups, weight_decay=0)
    before = {g["name"]: [p.detach().clone() for p in g["params"]] for g in groups}
    data = sample(3)
    data["semantics_11"][-1] = torch.tensor([[0, 5, 8], [3, 8, 255]], dtype=torch.uint8)
    labels, _ = joint.supervision(data)
    weights = [.5 if i in (0, 5) else 1. for i in range(11)]
    diagnostics = {}
    loss, state = joint.branch_backward(model, head, data, labels, policy=policy,
        state=None, denominator=joint.weighted_label_support(labels, weights),
        class_weights=weights, diagnostics=diagnostics, device="cpu", precision="fp32")
    assert loss > 0 and diagnostics["weight_sum"] == 4.
    joint.assert_finite_gradients(groups)
    assert all(value > 0 for value in joint.gradient_norms(groups).values())
    optimizer.step()
    for group in groups:
        assert any(not torch.equal(old, p) for old, p in zip(before[group["name"]], group["params"]))
    assert all(p.grad is None and not p.requires_grad for p in model.h_projector.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.z_projector.parameters())
    assert (state is None) == (policy == "reset")


@pytest.mark.parametrize("weights", [[1.] * 10, [1.] * 10 + [0.], [1.] * 10 + [-1.],
                                    [1.] * 10 + [float("nan")], [1.] * 10 + [float("inf")]])
def test_invalid_semantic_class_weights_fail_before_loss(weights):
    h, labels, _ = weighted_ce_fixture()
    with pytest.raises(ValueError, match="11 finite positive"):
        joint.weighted_label_support(labels, weights)
    with pytest.raises(ValueError, match="11 finite positive"):
        joint.semantic_loss(nn.Identity(), h, labels, denominator=5., grid=(1, 3), class_weights=weights)


@pytest.mark.parametrize("denominator", [0., -1., float("nan"), float("inf")])
def test_invalid_shared_weight_denominator_fails(denominator):
    h, labels, weights = weighted_ce_fixture()
    with pytest.raises(ValueError, match="denominator"):
        joint.semantic_loss(nn.Identity(), h, labels, denominator=denominator,
                            grid=(1, 3), class_weights=weights)
