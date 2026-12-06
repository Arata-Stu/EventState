"""Server-only tensor checks: the encoder-only path must never run temporal modules."""
import pytest
import torch
import torch.nn.functional as F

from event_state.dense.common_features import CommonFeatures


class EncoderWithForbiddenTemporal:
    def __init__(self):
        self.encoder_calls = 0

    def encode_event(self, images):
        self.encoder_calls += 1
        pooled = F.avg_pool2d(images, kernel_size=16, stride=16).mean(dim=1)
        return pooled.flatten(1)[:, :, None].expand(-1, -1, 384)

    def __call__(self, *args, **kwargs):
        raise AssertionError("LSTM/model forward must not run in encoder-only mode")

    def forward_depth_stages(self, *args, **kwargs):
        raise AssertionError("Temporal stage readout must not run in encoder-only mode")


def encoder_fixture():
    net = CommonFeatures.__new__(CommonFeatures)
    net.device = "cpu"
    net.mean = net.std = torch.full((3, 1, 1), .5)
    net.encoder_only, net.stage_readout = True, False
    net.model, net.state = EncoderWithForbiddenTemporal(), object()
    return net


def test_common_encoder_only_z_is_native_and_independent_of_previous_frames():
    net = encoder_fixture()
    image = torch.ones(3, 16, 32)
    image[:, :, 16:] = .75
    first = net.step(image, ("z",))["z"]
    assert first.shape == (384, 1, 2) and first.dtype == torch.float16
    assert first[:, 0, 0].eq(1).all() and first[:, 0, 1].eq(.5).all()
    assert net.state is None
    assert net.step(torch.zeros_like(image), ()) == {}
    net.state = object()
    torch.testing.assert_close(net.step(image, ("z",))["z"], first, rtol=0, atol=0)
    assert net.state is None and net.model.encoder_calls == 3


def test_common_encoder_only_rejects_temporal_or_combined_readouts():
    net = encoder_fixture()
    for keys in (("h",), ("z", "h"), ("stages",)):
        with pytest.raises(ValueError, match="only z"):
            net.step(torch.ones(3, 16, 32), keys)
    assert net.model.encoder_calls == 0
