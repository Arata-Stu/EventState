"""Server-only synthetic Torch/Hydra checks, without datasets or DINO downloads."""
import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from event_state.training import checkpoint as checkpoint_module
from event_state.training.factory import validate_config
from event_state.training.warm_start import initialize_student, checkpoint_sha256, validate_initialization_config
from tests.test_memory_ablation_stage1_stdlib import source_config
from tools.memory_ablation_conditions import CONDITIONS, validate_checkpoint
from tools.run_memory_ablation_stage1 import compose_job, parser, plan


@pytest.mark.parametrize("dataset", ("m3ed", "dsec"))
def test_all_commands_compose_with_fresh_matching_warm_start(tmp_path, dataset):
    args = parser().parse_args(["--datasets", dataset, "--stage", "full", "--output-root", str(tmp_path / "output")])
    for job in plan(args):
        job["initial_checkpoint_sha256"] = "a" * 64
        job["command"] = [v.replace("UNVERIFIED_PREFLIGHT_REQUIRED", "a" * 64) for v in job["command"]]
        cfg, current = compose_job(job)
        validate_config(cfg)
        validate_checkpoint(current, dataset, job["condition"], job["steps"], steps=job["steps"],
                            mask=job["mask_recipe"], initial_checkpoint_sha256="a" * 64)
        source = copy.deepcopy(current)
        source["training"].update(max_steps=99999)
        for key in ("initialize_from", "initialize_sha256", "observation_mask"):
            source["training"].pop(key, None)
        for key in ("kind", "intra_weight", "cross_weight", "gram_row_chunk_size", "relation_gradient_diagnostics"):
            source["loss"].pop(key)
        validate_initialization_config(current, source, 99999)
        assert current["training"]["resume"] is None
        assert current["loss"]["h_distill"]["cosine_weight"] == current["loss"]["h_distill"]["mse_weight"] == 1


def synthetic_source(tmp_path, monkeypatch):
    """Keep semantic config checks; replace external DINO asset hashing only."""
    config = source_config()
    model = nn.Linear(2, 2)
    canonical = {key: copy.deepcopy(config[key]) for key in ("model", "teacher")}
    monkeypatch.setattr(checkpoint_module, "critical_config", lambda cfg, mode: canonical)
    path = tmp_path / "step_00099999.pt"
    payload = dict(schema_version=1, model=model.state_dict(), config=config, global_step=99999,
                   config_signatures=dict(format_version=1, evaluation=canonical),
                   optimizer=dict(should_not_restore=123), scheduler=dict(should_not_restore=456),
                   rng_state=dict(should_not_restore=789), data_state=dict(should_not_restore="stream"))
    torch.save(payload, path)
    current = copy.deepcopy(config)
    current["training"].update(max_steps=10000, initialize_from=str(path), initialize_sha256=checkpoint_sha256(path))
    current["loss"].update(kind="cosine_relation", intra_weight=0., cross_weight=0.)
    return model, current, payload, path


def test_initialization_restores_only_model_and_leaves_fresh_runtime_state(tmp_path, monkeypatch):
    source, current, payload, path = synthetic_source(tmp_path, monkeypatch)
    target = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(target.parameters(), lr=.01)
    rng = torch.get_rng_state().clone()
    metadata = initialize_student(target, current)
    assert metadata["weights_only"] and metadata["optimizer_reset"] and metadata["scheduler_reset"]
    assert metadata["source_global_step"] == 99999
    assert torch.equal(torch.get_rng_state(), rng)
    assert optimizer.state_dict()["state"] == {}
    assert all(torch.equal(target.state_dict()[key], value) for key, value in source.state_dict().items())


def test_strict_load_and_signature_checks_preserve_mismatches(tmp_path, monkeypatch):
    source, current, payload, path = synthetic_source(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="size mismatch"):
        initialize_student(nn.Linear(2, 3), current)
    payload["config_signatures"]["evaluation"] = dict(model={"different": True}, teacher=current["teacher"])
    torch.save(payload, path)
    current["training"]["initialize_sha256"] = checkpoint_sha256(path)
    with pytest.raises(ValueError, match="signature"):
        initialize_student(nn.Linear(2, 2), current)


def test_resume_cannot_silently_replace_the_initialization_policy(tmp_path, monkeypatch):
    source, current, payload, path = synthetic_source(tmp_path, monkeypatch)
    current["training"]["resume"] = str(path)
    with pytest.raises(ValueError, match="cannot be combined"):
        initialize_student(nn.Linear(2, 2), current)
