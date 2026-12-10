"""Small CPU tensor tests run by the server entry point before GPU inference."""
from types import SimpleNamespace

import pytest
import torch

from event_state.evaluation.sequence_activity_gate import SequenceActivityGateBackend, local_retention
from event_state.models.temporal.lstm import PatchwiseLSTM


def test_gate_has_exact_native_and_hold_endpoints_and_blends_both_states():
    torch.manual_seed(1)
    model = PatchwiseLSTM(4, 6, 4).eval()
    z = torch.randn(2, 3, 4)
    _, previous = model(torch.randn(2, 3, 3, 4))
    native, candidate = model(z[:, None], previous)
    retention = torch.tensor([[0., 1., .25], [1., .75, 0.]])
    output, state = model.forward_gated_step(z, previous, retention=retention)
    keep = retention.reshape(1, 6, 1)
    for value, old, new in zip(state, previous, candidate):
        torch.testing.assert_close(value, keep * old + (1 - keep) * new)
        torch.testing.assert_close(value[:, [1, 3]], old[:, [1, 3]], rtol=0, atol=0)
    projected = model.output_projection(state[0][-1].reshape(2, 3, 6))
    torch.testing.assert_close(output, projected)
    torch.testing.assert_close(output[retention == 0], native[:, 0][retention == 0])
    with pytest.raises(ValueError, match="coefficient"):
        model.forward_gated_step(z, previous, retention=torch.full_like(retention, float("nan")))


def test_quiet_cold_start_keeps_zero_state():
    model = PatchwiseLSTM(2, 4, 2).eval()
    _, state = model.forward_gated_step(torch.randn(1, 2, 2), None, retention=torch.ones(1, 2))
    assert all(torch.count_nonzero(value) == 0 for value in state)


def test_occupancy_detects_both_polarities_and_uses_actual_neighbors_at_border():
    events = torch.ones(3, 6, 6)
    events[:, 0, 0] = torch.tensor([1., 0., 0.])
    events[:, 0, 1] = torch.tensor([0., 0., 1.])
    weights, grid = local_retention(events, 2, half_occupancy=.125, radius=1)
    assert grid == (3, 3)
    assert float(weights[0, 0]) == .5  # 2 active pixels among 16 valid neighbors.
    assert float(weights[0, 8]) == 1.0
    assert .5 < float(weights[0, 4]) < 1.0
    pointwise, _ = local_retention(events, 2, half_occupancy=.5, radius=0)
    torch.testing.assert_close(pointwise[0, :2], torch.tensor([.5, 1.]))
    full_image, _ = local_retention(events, 2, half_occupancy=2/36, radius=10**12)
    torch.testing.assert_close(full_image, torch.full_like(full_image, .5))


def test_matched_backend_reuses_native_z_and_keeps_quiet_gated_state():
    torch.manual_seed(2)

    class TinyModel:
        event_encoder = SimpleNamespace(patch_size=16)

        def __init__(self):
            self.calls = 0
            self.temporal_model = SimpleNamespace(stages=[PatchwiseLSTM(2, 3, 2).eval()],
                                                  skip_scale=torch.tensor(.5))

        def __call__(self, frames, state):
            self.calls += 1
            z = frames.mean().expand(1, 1, 22 * 40, 2)
            previous = None if state is None else state[0]
            output, carried = self.temporal_model.stages[0](z, previous)
            return dict(z=z, h=z + self.temporal_model.skip_scale * output, state=(carried,))

    def frame(index, intensity):
        return dict(sequence_name="fixture", frame_index=index, timestamp=index * 40_000,
            previous_timestamp=(index-1) * 40_000, events=torch.full((3, 360, 640), intensity))

    backend = SequenceActivityGateBackend.__new__(SequenceActivityGateBackend)
    backend._torch, backend.device = torch, torch.device("cpu")
    backend.model = TinyModel()
    backend.cfg = SimpleNamespace(dataset=SimpleNamespace(representation=SimpleNamespace(
        normalize_mean=[0., 0., 0.], normalize_std=[1., 1., 1.])))
    backend.half_occupancy, backend.radius = .01, 1
    backend._prediction = lambda tokens, feature, grid: (tokens, feature, grid)
    backend.reset()
    assert backend.step(frame(1, 0.4), predict=False) is None
    previous = backend.gated_state
    result = backend.step(frame(2, 1.0))
    assert backend.model.calls == 2 and result["mean_retention"] == 1.0
    for value, old in zip(backend.gated_state, previous):
        torch.testing.assert_close(value, old, rtol=0, atol=0)
    actual, head, grid = result["predictions"]["local_activity_gate"]
    assert head == "h" and grid == (22, 40)
    with torch.inference_mode():
        projected = backend.model.temporal_model.stages[0].output_projection(previous[0][-1])
    torch.testing.assert_close(actual, 1 + .5 * projected)
    assert not torch.equal(backend.state[0][0], backend.gated_state[0])
    fork = backend.fork_without_history()
    assert fork.state is None and fork.gated_state is None
    assert fork.model is backend.model and fork._frame_index == backend._frame_index
    assert backend.state is not None and backend.gated_state is not None
    with pytest.raises(ValueError, match="contiguous"):
        backend.step(frame(4, 1.0))
