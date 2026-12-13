"""Small CPU tensor checks for D0–D5. Run on the training server before dispatch."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from event_state.evaluation.sequence_memory import MemoryBackend, PatchMemory, patch_weights
from event_state.models.selective_memory import MemoryController, SUPERVISION, oracle_targets
from event_state.models.temporal.lstm import PatchwiseLSTM
from tools.eval_sequence_memory import load_controller


def test_oracles_use_independent_patch_histories_and_saved_anchor():
    memory = PatchMemory(occupancy=.01, stability=.95)
    old = torch.eye(2)
    current = old.flip(0)
    activity = torch.tensor([.01, 0.])
    teacher = torch.tensor([[1., 0.], [1., 0.]])
    first, gates = memory.advance(old, activity, 1, project_h=lambda x: x, teacher=teacher)
    for key in ("D2", "D3", "D4"):
        assert torch.equal(first[key], old) and gates[key]["write"].sum() == 2
    second, gates = memory.advance(current, activity, 100_001, project_h=lambda x: x,
                                    teacher=torch.tensor([[.98, .2], [1., 0.]]))
    assert torch.equal(second["D2"], torch.tensor([[0., 1.], [0., 1.]]))
    assert torch.equal(second["D3"], teacher)
    assert torch.equal(second["D4"], old)
    torch.testing.assert_close(gates["D3"]["age_s"], torch.tensor([.1, 0.]))
    # Successive teacher changes are small, but the total drift from the saved anchor is large.
    third, gates = memory.advance(current, activity, 300_001, project_h=lambda x: x,
                                  teacher=torch.tensor([[.92, .39], [1., 0.]]))
    assert torch.equal(third["D4"], torch.tensor([[0., 1.], [0., 1.]]))
    torch.testing.assert_close(gates["D4"]["age_s"], torch.tensor([0., .3]))
    assert torch.equal(gates["D3"]["write"], torch.tensor([0., 1.]))  # ties refresh
    with pytest.raises(ValueError, match="timestamps"):
        memory.advance(old, activity, 300_001, project_h=None)
    with pytest.raises(ValueError, match="availability"):
        memory.advance(old, activity, 300_002, project_h=None)
    memory.reset()
    assert memory.saved_teacher is None and not memory.features


def test_event_only_has_no_projection_or_teacher_dependence():
    torch.manual_seed(7)
    controller = MemoryController(4).eval()
    a, b = [PatchMemory(occupancy=.01, stability=.95, controller=controller) for _ in range(2)]
    unused = Mock(side_effect=AssertionError("Event-only readout accessed the teacher projector"))
    with torch.inference_mode():
        for stamp in range(5):
            x, occupancy = torch.randn(7, 4), torch.rand(7)
            out, _ = a.advance(x, occupancy, stamp, project_h=unused)
            other, _ = b.advance(x, occupancy, stamp, project_h=lambda x: x, teacher=torch.randn_like(x))
            assert set(out) == {"D2", "D5"}
            for key in out:
                assert torch.equal(out[key], other[key]) and torch.equal(a.features[key], b.features[key])
    unused.assert_not_called()


def test_hard_write_soft_read_and_ambiguous_supervision():
    controller = MemoryController(2).eval()
    x, old, active = torch.eye(2), torch.eye(2).flip(0), torch.ones(2)
    with torch.no_grad():
        controller.gates[-1].weight.zero_()
        controller.gates[-1].bias.copy_(torch.tensor([0., -1.]))
        out, new, read, write, _ = controller(x, active, old)
        assert torch.equal(out, (x + old) / 2) and torch.equal(old, new)
        assert write.sum() == 0 and read.sum() == 1
        controller.gates[-1].bias[1] = 1
        out, new, _, write, _ = controller(x, active, old)
        assert torch.equal(out, x) and torch.equal(new, x) and write.sum() == 2
    now = torch.tensor([.2, .8, .8, .39, -.4])
    saved = torch.tensor([.8, .2, .2, .4, -.1])
    stable = torch.tensor([1., .95, .9, 1., 1.])
    read, write, valid = oracle_targets(now, saved, stable, **SUPERVISION)
    assert read[:3].tolist() == [1, 0, 0] and write[:3].tolist() == [0, 1, 0]
    assert valid.tolist() == [1, 1, 1, 0, 0]


def test_training_supervises_both_gates_but_never_backpropagates_to_teacher_or_inputs():
    torch.manual_seed(9)
    controller = MemoryController(2).train()
    projector = torch.nn.Linear(2, 2, bias=False).requires_grad_(False)
    projector.weight.copy_(torch.eye(2))
    x = torch.eye(2, requires_grad=True)
    teacher = x.detach().flip(0).requires_grad_(True)
    activity = torch.tensor([0., 1.], requires_grad=True)
    loss, memory, _ = controller.training_step(x, activity, None, teacher, projector)
    assert loss == 0 and not memory.requires_grad
    with torch.inference_mode():
        prior = teacher.clone()
    loss, memory, stats = controller.training_step(teacher, activity, memory, teacher, projector,
                                                  previous_teacher=prior)
    assert stats["supervised"] == 1 and memory.requires_grad
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in controller.parameters())
    assert (controller.gates[-1].bias.grad.abs() > 0).all()
    assert x.grad is None and teacher.grad is None and activity.grad is None and projector.weight.grad is None
    loss, _, stats = controller.training_step(x, activity, x.detach(), teacher, projector,
                                             previous_teacher=teacher)
    assert torch.isfinite(loss) and loss > 0
    assert stats["read_bce"] == stats["write_bce"] == stats["supervised"] == 0


class TinyModel:
    event_encoder = SimpleNamespace(patch_size=16)

    def __init__(self):
        self.temporal_model = SimpleNamespace(stages=[PatchwiseLSTM(2, 3, 2).eval()],
                                              skip_scale=torch.tensor(.5))
        self.project_h = Mock(side_effect=AssertionError("Unexpected RGB comparison"))

    def encode_event(self, value):
        # Deliberately distinguish bare encoder tokens from temporal z.
        return (value.mean() + 2).expand(1, 880, 2)

    def __call__(self, value, state):
        z = value.mean().expand(1, 1, 880, 2)
        delta, new = self.temporal_model.stages[0](z, None if state is None else state[0])
        return dict(z=z, h=z + .5 * delta, state=(new,))


def test_backend_reuses_reset_h_and_keeps_native_and_memory_clocks_separate():
    def frame(i, intensity):
        return dict(sequence_name="scene", frame_index=i, timestamp=i * 40_000,
                    previous_timestamp=(i - 1) * 40_000, events=torch.full((3, 360, 640), intensity))

    torch.manual_seed(2)
    backend = MemoryBackend.__new__(MemoryBackend)
    backend._torch, backend.device = torch, torch.device("cpu")
    backend.identity, backend.model = {}, TinyModel()
    backend.cfg = SimpleNamespace(dataset=SimpleNamespace(representation=SimpleNamespace(
        normalize_mean=[0., 0., 0.], normalize_std=[1., 1., 1.])))
    backend._prediction = lambda tokens, feature, grid: (tokens, feature, grid)
    backend.configure(teacher=None, controller=None, occupancy=.01, stability=.95, reseed_us=120_000,
                      roi=(330, 245, 390, 305))
    assert backend.step(frame(1, .4), predict=False) is None
    first = backend.memory.features["D2"]
    step = backend.step(frame(2, 1.))
    maps = step["predictions"]
    assert maps["D0"][1:] == ("z", (22, 40)) and (maps["D0"][0] == 3.).all()
    assert maps["D0h"][1:] == ("h", (22, 40))
    assert torch.equal(maps["D2"][0], first)
    assert step["diagnostics"]["D2"]["past_weight"] == 1.
    assert step["roi_diagnostics"]["D2"]["age_s"] == pytest.approx(.04)
    assert step["diagnostics"]["D0h"]["age_s"] is None
    assert patch_weights(backend.roi, (22, 40), 16, backend.device).sum() == 3600
    with torch.inference_mode():
        fresh = backend.model(torch.ones(1, 1), None)["h"][0, 0]
    torch.testing.assert_close(fresh, maps["D0h"][0])
    assert not torch.equal(maps["D1"][0], fresh)
    fork = backend.fork_without_history()
    assert fork.state is None and not fork.memory.features and backend.memory.features
    third = backend.step(frame(3, 1.))
    assert third["diagnostics"]["D2"]["age_s"] == 0
    assert third["diagnostics"]["D2"]["past_weight"] == 0
    assert torch.equal(third["predictions"]["D2"][0], fresh)
    assert not torch.equal(third["predictions"]["D1"][0], fresh)
    backend.reset()
    current, activity, native, _ = backend.extract(frame(1, 1.))
    torch.testing.assert_close(current, fresh)
    assert native is None and not activity.any() and backend.state is None
    backend.model.project_h.assert_not_called()


def test_scoring_checks_saved_controller_against_training_receipt(tmp_path):
    from event_state.dense.protocol import sha256_file
    from tools.eval_sequence_memory import FIELDS
    path = tmp_path / "controller.pt"
    model = MemoryController()
    fields = {key: None for key in FIELDS}
    fields.update(dim=384, steps=10, supervision=SUPERVISION)
    torch.save(dict(fields, controller=model.state_dict()), path)
    info = dict(path=str(path), sha256=sha256_file(path), **fields)
    loaded = load_controller(info, "cpu")
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    assert torch.equal(model.gates[-1].weight, loaded.gates[-1].weight)
    with pytest.raises(ValueError, match="metadata"):
        load_controller(dict(info, steps=11), "cpu")
