"""CPU-only server checks with real Stage 1 configs and tiny student fixtures."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from event_state import training
from event_state.dense.protocol import sha256_file
from event_state.evaluation.selective_memory_backend import CONDITIONS, MemoryBackend, _contract
from event_state.training.checkpoint import critical_config
from tools.run_selective_memory_stage1 import compose_job, parser, plan


class Student(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.offset = nn.Parameter(torch.zeros(()))

    def forward(self, x, state=None):
        assert x.shape == (1, 1, 3, 352, 640) and x.dtype == torch.float32
        assert not self.training and not self.offset.requires_grad and not torch.is_grad_enabled()
        assert x.eq(1.).all()  # Padding was cropped, and the GEP was normalized once.
        token = x.new_full((1, 1, 880, 384), 1.) * self.offset
        if state is not None:
            token = token + state
        if self.key == "E0":
            return dict(z=token, state=None)
        if self.key == "E1":
            return dict(h=token, state=token)
        write = x.new_zeros((1, 1, 880))
        write[..., ::2] = 1
        return dict(memory_candidate=token, y=token + 10, state=token,
                    memory_read=torch.full_like(write, .75), memory_write=write)

    def project_z(self, z):
        assert self.key == "E0"
        return 2 * z

    def project_h(self, h):
        assert self.key != "E0"
        return 3 * h


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    teacher = root / "teacher.pt"
    teacher.write_bytes(b"fixture")
    args = parser().parse_args(["--plan", "--output-root", str(root), "--data-root", str(root),
                                "--teacher-checkpoint", str(teacher)])
    entries, configs = {}, {}
    for job in plan(args, "full"):
        key = job["condition"]
        _, cfg = compose_job(job)
        for section in ("representation", "normalization_provenance"):
            cfg["dataset"][section].update(normalize_mean=[.25] * 3, normalize_std=[.5] * 3)
        path = root / (key + ".pt")
        torch.save(dict(schema_version=1, config=cfg, global_step=99999,
                        config_signatures=dict(format_version=1, resume=critical_config(cfg)),
                        model=dict(offset=torch.tensor(float(CONDITIONS.index(key) + 1)))), path)
        configs[key] = cfg
        entries[key] = dict(checkpoint=str(path), condition=key, checkpoint_sha256=sha256_file(path),
                            training_summary=dict(successful_updates=99999))
    return root, entries, configs


def frame(i):
    events = torch.zeros(3, 360, 640)
    events[:, 4:356] = .75
    return dict(sequence_name="car_urban_day_ucity_small_loop", previous_timestamp=(i - 1) * 40000,
                timestamp=i * 40000, frame_index=i, events=events)


def test_student_projection_and_one_pass_per_window(study, monkeypatch):
    root, entries, _ = study

    def build(config, device):
        assert config["model"]["event_encoder"]["checkpoint"] is None
        return Student(config["experiment"]["name"]).to(device)

    monkeypatch.setattr(training, "build_model", build)
    backend = MemoryBackend(entries, root, device="cpu")
    assert backend.cfg.teacher.checkpoint == str(root / "teacher.pt")
    assert backend.prepared_root == root / "m3ed_cache" / "half_dagr"
    with pytest.raises(ValueError, match="contiguous"):
        backend.step(frame(2))
    assert backend.step(frame(1), emit=False) is None
    with pytest.raises(ValueError, match="contiguous"):
        backend.step(dict(frame(2), sequence_name="car_urban_day_rittenhouse"))
    projected, past, write = backend.step(frame(2))
    expected = dict(E0=2, E1=12, M1_pre=18, M1=48, M2_pre=24, M2=54)
    assert set(projected) == set(expected)
    for key, value in expected.items():
        assert projected[key].shape == (880, 384) and projected[key].eq(value).all()
    for key in ("M1", "M2"):
        assert past[key].shape == write[key].shape == (880,)
        assert past[key][:4].tolist() == [0., .75, 0., .75]
    with pytest.raises(ValueError, match="contiguous"):
        backend.step(frame(2))
    backend.reset()
    assert backend.step(frame(1))[0]["M2_pre"].eq(12).all()
    backend.close()
    with pytest.raises(RuntimeError, match="Closed"):
        backend.step(frame(1))


def test_reject_substitution_before_deserializing(study):
    root, entries, _ = study
    altered = deepcopy(entries)
    altered["E0"]["checkpoint"] = altered["M1"]["checkpoint"]
    with pytest.raises(ValueError, match="identity mismatch"):
        MemoryBackend(altered, root, device="cpu")


def test_reject_unmatched_training_or_readout(study):
    _, _, configs = study
    with pytest.raises(ValueError, match="full T32"):
        _contract("M1", configs["M1"], 99)
    changed = deepcopy(configs["M2"])
    changed["model"]["temporal"]["after_blocks"] = [3, 12]
    with pytest.raises(ValueError, match="temporal"):
        _contract("M2", changed, 99999)
    changed = deepcopy(configs["E0"])
    changed["dataset"]["representation"]["normalize_mean"][0] = 0.
    with pytest.raises(ValueError, match="normalization"):
        _contract("E0", changed, 99999)
