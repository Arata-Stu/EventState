"""Small numerical fixtures; run on the training server, never on the Mac."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from event_state.evaluation import sequence_branch_attribution as module
from event_state.segmentation.head import EventStateSegmentationHead


def head(channels=4, size=(7, 9)):
    value = EventStateSegmentationHead(in_channels=channels, num_classes=11,
        output_size=size, head_type="linear")
    with torch.no_grad():
        value.classifier.weight.copy_(torch.arange(11*channels).reshape(11, channels, 1, 1)*.013-.1)
        value.classifier.bias.copy_(torch.arange(11)*.037-.1)
    return value.eval().requires_grad_(False)


def test_negative_alpha_bias_and_full_classifier_reconstruct():
    generator = torch.Generator().manual_seed(12)
    z = torch.randn((1, 4, 2, 3), generator=generator)
    u = torch.randn((1, 4, 2, 3), generator=generator)
    classifier = head()
    data = module.decompose_head(classifier, z, u, -.637)
    assert set(data["margins"]) == set(data["token_terms"]) == set(module.TERMS)
    torch.testing.assert_close(data["margins"]["z"]+data["margins"]["memory"]+
        data["margins"]["bias"], data["margins"]["total_fp32"], atol=5e-5, rtol=5e-5)
    assert data["alpha"] == pytest.approx(-.637)
    bias = classifier.classifier.bias[8]-classifier.classifier.bias[5]
    torch.testing.assert_close(data["margins"]["bias"], torch.full((7, 9), float(bias)))
    assert torch.equal(data["predictions"]["actual"], data["predictions"]["reconstructed"])
    assert data["validation"]["numeric_reconstruction_argmax_disagreement"] == 0
    assert data["validation"]["feature_rounding_logits_max_abs"] > 0
    assert data["validation"]["amp_logits_max_abs"] == 0
    assert not classifier.classifier._forward_hooks


def test_fp16_feature_rounding_tie_is_not_attributed_to_memory():
    classifier = head(channels=1, size=(2, 2))
    with torch.no_grad():
        classifier.classifier.weight.zero_()
        classifier.classifier.bias.fill_(-10)
        classifier.classifier.weight[8] = 1
        classifier.classifier.bias[8] = -1.00005
        classifier.classifier.bias[5] = 0
    z = torch.tensor([[[[1.0001]]]])
    data = module.decompose_head(classifier, z, torch.zeros_like(z), 1.)
    assert data["margins"]["memory"].count_nonzero() == 0
    assert (data["predictions"]["fp32"] == 8).all()
    assert (data["predictions"]["actual"] == 5).all()
    assert torch.equal(data["predictions"]["actual"], data["predictions"]["reconstructed"])
    assert data["validation"]["actual_vs_fp32_argmax_disagreement"] == 1
    assert (data["margins"]["rounding"] < 0).all()


def test_positive_car_road_margin_does_not_require_car_full_class_argmax():
    classifier = head(channels=1, size=(2, 2))
    with torch.no_grad():
        classifier.classifier.weight.zero_()
        classifier.classifier.bias.fill_(-10)
        classifier.classifier.bias[8] = 1
        classifier.classifier.bias[5] = 0
        classifier.classifier.bias[3] = 2
    z = torch.zeros((1, 1, 1, 1))
    data = module.decompose_head(classifier, z, z, .5)
    assert (data["margins"]["actual"] > 0).all()
    assert (data["predictions"]["actual"] == 3).all()


def test_rejects_wrong_native_residual_and_nonfinite_alpha():
    z = torch.ones((1, 4, 2, 3))
    classifier = head()
    with pytest.raises(ValueError, match="Native h differs"):
        module.decompose_head(classifier, z, z, .2, h=z)
    with pytest.raises(ValueError, match="finite.*alpha"):
        module.decompose_head(classifier, z, z, float("nan"))


def test_rejects_nonlinear_head_and_nonfinite_features():
    z = torch.ones((1, 4, 2, 3))
    bad = head()
    bad.head_type = "nonlinear"
    with pytest.raises(ValueError, match="linear h head"):
        module.decompose_head(bad, z, z, .2)
    z[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        module.decompose_head(head(), z, z, .2)


class TinyRecurrent(nn.Module):
    def forward(self, z, state=None):
        value = z*.2 + (0 if state is None else state)
        return value, value*.75


class TinyResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_encoder = SimpleNamespace(patch_size=16)
        self.temporal_model = nn.Module()
        self.temporal_model.after_blocks = (12,)
        self.temporal_model.stages = nn.ModuleList([TinyRecurrent()])
        self.temporal_model.skip_scale = nn.Parameter(torch.tensor(-.637))

    def forward(self, events, state=None):
        z = events.mean().expand(1, 1, 22*40, 4)
        u, state = self.temporal_model.stages[0](z, state)
        return dict(z=z, h=z+self.temporal_model.skip_scale*u, state=state)

    def encode_event(self, events):
        raise AssertionError("Same-h-head attribution must not execute the z-head path")


class ForbiddenZHead(nn.Module):
    def forward(self, features):
        raise AssertionError("The independently trained z head must never be used")


@pytest.fixture
def backend(monkeypatch):
    def initialize(self, *args, **kwargs):
        self._torch, self._np, self.device = torch, np, torch.device("cpu")
        self.model = TinyResidual().eval().requires_grad_(False)
        self.heads = dict(h=head(size=(352, 640)), z=ForbiddenZHead())
        self.use_amp = dict(h=False, z=False)
        self.cfg = SimpleNamespace(dataset=SimpleNamespace(representation=SimpleNamespace(
            normalize_mean=[.5]*3, normalize_std=[.5]*3)))
        self.identity = dict(heads=dict(h=dict(head_sha256="fixture")))
        self._owns_resources = False
        self.reset()
    monkeypatch.setattr(module.SequenceRetentionBackend, "__init__", initialize)
    return module.BranchAttributionBackend({}, ".", device="cpu")


def frame(index):
    return dict(sequence_name="fixture", frame_index=index, timestamp=index*40000,
        previous_timestamp=(index-1)*40000, events=torch.full((3, 360, 640), .2))


def test_backend_uses_captured_native_branch_and_same_h_head_only(backend):
    result = backend.step(frame(1))
    assert backend.identity["used_h_head_only"] is True
    assert result["alpha"] == pytest.approx(-.637)
    assert all(v.shape == (352, 640) and v.dtype == np.float32 for v in result["margins"].values())
    assert all(v.shape == (22, 40) and v.dtype == np.float32 for v in result["token_terms"].values())
    assert all(v.shape == (352, 640) and v.dtype == np.uint8 for v in result["predictions"].values())
    assert result["patch_margins"] is result["token_terms"]
    assert not backend.model.temporal_model.stages[0]._forward_hooks
    assert not backend.heads["h"].classifier._forward_hooks


def test_actual_prediction_matches_existing_feature_rounding_head_protocol(backend):
    # Compare against the pre-existing reader, not a second copy of decomposition.
    with torch.inference_mode():
        native = backend.model(torch.full((1, 1, 3, 352, 640), -.6), state=None)["h"][0, 0]
    expected = backend._prediction(native, "h", (22, 40))
    result = backend.step(frame(1))
    assert np.array_equal(result["predictions"]["actual"], expected)


def test_warmup_skips_heads_and_fork_shares_weights_but_not_history(backend, monkeypatch):
    called = []
    handle = backend.heads["h"].register_forward_hook(lambda *args: called.append(True))
    assert backend.step(frame(1), predict=False) is None
    assert not called
    fork = backend.fork_without_history()
    assert fork.model is backend.model and fork.heads is backend.heads
    kept, reset = backend.step(frame(2)), fork.step(frame(2))
    assert not np.array_equal(kept["margins"]["memory"], reset["margins"]["memory"])
    assert np.array_equal(kept["margins"]["z"], reset["margins"]["z"])
    handle.remove()
    with pytest.raises(ValueError, match="contiguous"):
        backend.step(frame(2))


def test_scoped_native_hook_removed_after_model_failure(backend, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("fixture model failure")
    monkeypatch.setattr(backend.model, "forward", broken)
    with pytest.raises(RuntimeError, match="fixture model failure"):
        backend.step(frame(1))
    assert not backend.model.temporal_model.stages[0]._forward_hooks


def test_scoped_classifier_hook_removed_after_actual_head_failure(monkeypatch):
    classifier = head()
    def broken(*args, **kwargs):
        raise RuntimeError("fixture head failure")
    monkeypatch.setattr(classifier, "forward", broken)
    z = torch.ones((1, 4, 2, 3))
    with pytest.raises(RuntimeError, match="fixture head failure"):
        module.decompose_head(classifier, z, z, .2)
    assert not classifier.classifier._forward_hooks
