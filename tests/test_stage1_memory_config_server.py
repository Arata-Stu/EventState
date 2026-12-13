"""Server preflight for selective-memory Stage 1. No dataset or pretrained weights."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import digest
from event_state.models.selective_memory import SUPERVISION
from event_state.training.checkpoint import assert_checkpoint_config_compatible
from event_state.training.factory import build_model, validate_config
from event_state.training.optim import build_optimizer
from tools.run_selective_memory_stage1 import command_for_run, compose_job, parser, plan


@pytest.fixture(scope="module")
def configs(tmp_path_factory):
    root = tmp_path_factory.mktemp("memory")
    for folder in ("half_dagr", "dinov3_vits16_640x352"):
        (root / "m3ed_cache" / folder).mkdir(parents=True)
    teacher = root / "teacher.pt"
    teacher.write_bytes(b"fixture")
    protocol = load_common("m3ed")
    (root / "m3ed_common.json").write_text(json.dumps({
        "protocol_sha256": digest(protocol), "sequences": protocol["splits"]["train"],
        "normalize_mean": [0.1, 0.5, 0.3], "normalize_std": [0.4, 0.25, 0.6],
    }))
    args = parser().parse_args([
        "--plan", "--output-root", str(root / "out"), "--data-root", str(root),
        "--statistics-dir", str(root), "--teacher-checkpoint", str(teacher),
    ])
    configs = {}
    for job in plan(args, "full", check_inputs=True):
        cfg, raw = compose_job(job)
        validate_config(cfg)
        assert cfg.dataset.sequence_length == 32 and cfg.training.sampling.batching == "joined"
        configs[job["condition"]] = cfg
        folder = Path(job["checkpoint"]).parent
        folder.mkdir(parents=True)
        (folder / "step_00009999.pt").touch()
        resumed, resumed_raw = compose_job(dict(job, command=command_for_run(job)))
        validate_config(resumed)
        assert resumed.training.resume == str(folder / "step_00009999.pt")
        assert_checkpoint_config_compatible(raw, resumed_raw)
    return configs


class _Encoder(nn.Module):
    embed_dim = 384
    patch_size = 16

    def __init__(self, **kwargs):
        super().__init__()
        self.layer = nn.Linear(3, self.embed_dim)


def test_initialization_matches_each_active_baseline_and_preserves_rng(monkeypatch, configs):
    monkeypatch.setattr("event_state.models.build_event_encoder", _Encoder)
    controllers = []
    for baseline, arm in (("E0", "M1"), ("E1", "M2")):
        control_cfg, cfg = configs[baseline], deepcopy(configs[arm])
        assert "selective_memory" not in control_cfg.model and "memory" not in control_cfg.loss
        assert cfg.model.selective_memory.enabled and cfg.loss.h_distill.enabled
        assert cfg.loss.z_objective.type == "none" and cfg.loss.z_objective.weight == 0
        assert {key: cfg.loss.memory[key] for key in SUPERVISION} == SUPERVISION
        torch.default_generator.manual_seed(cfg.seed)
        control = build_model(control_cfg)
        expected_rng = torch.get_rng_state()
        torch.default_generator.manual_seed(cfg.seed)
        student = build_model(cfg)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert student.h_projector is not student.z_projector
        active = control.z_projector if baseline == "E0" else control.h_projector
        for left, right in ((active, student.h_projector),
                            (control.event_encoder, student.event_encoder),
                            (control.temporal_model, student.temporal_model)):
            torch.testing.assert_close(left.state_dict(), right.state_dict(), rtol=0, atol=0)
        memory = student.selective_memory
        controllers.append(memory.state_dict())
        # White normalizes to 2 in green, making 1.5 an event here.
        events = torch.full((1, 2, 3, 16, 16), 2.)
        events[:, 1, 1] = 1.5
        assert memory.patch_activity(events).flatten().tolist() == [0., 1.]
        cfg.optimizer.memory_lr_mult = 0.5
        optimizer = build_optimizer(student, cfg.optimizer)
        groups = [
            group for group in optimizer.param_groups if group["group_name"].startswith("memory/")
        ]
        assert {group["group_name"] for group in groups} == {"memory/decay", "memory/no_decay"}
        assert all(group["lr"] == cfg.optimizer.lr * 0.5 for group in groups)
        grouped = [id(p) for group in groups for p in group["params"]]
        assert sorted(grouped) == sorted(map(id, memory.parameters()))
    torch.testing.assert_close(*controllers, rtol=0, atol=0)


def test_memory_config_is_part_of_checkpoint_identity(configs):
    saved = OmegaConf.to_container(configs["M2"], resolve=True)
    current = OmegaConf.create(saved)
    current.loss.memory.stability = 0.8
    with pytest.raises(ValueError, match="loss.memory.stability"):
        assert_checkpoint_config_compatible(saved, current)
    with pytest.raises(ValueError, match="model.selective_memory"):
        assert_checkpoint_config_compatible(saved, configs["E1"], mode="evaluation")


@pytest.mark.parametrize(("field", "value"), [
    ("model.selective_memory.enabled", False), ("loss.memory", None),
    ("loss.h_distill.enabled", False), ("loss.z_objective.type", "direct_dino"),
    ("dataset.sequence_length", 1), ("dataset.representation.type", "voxel_grid"),
    ("dataset.representation.normalize_std", [1, 0, 1]),
    ("loss.memory.read_weight", -1), ("loss.memory.write_weight", float("nan")),
    ("loss.memory.margin", 3), ("loss.memory.min_cosine", -1.5), ("loss.memory.stability", 1.1),
])
def test_invalid_selective_memory_recipe_is_rejected(configs, field, value):
    cfg = deepcopy(configs["M1"])
    OmegaConf.update(cfg, field, value)
    with pytest.raises(ValueError, match="memory"):
        validate_config(cfg)
