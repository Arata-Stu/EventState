"""CPU integration of the D5 worker with a real controller and small synthetic streams."""
import json
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from event_state.models.selective_memory import MemoryController, SUPERVISION
from tools import train_sequence_memory as runner
from tools.eval_sequence_memory import controller_info, load_controller


@pytest.mark.parametrize("smoke", [False, True])
def test_controller_worker_carries_detached_history_and_resets_at_train_boundaries(tmp_path, monkeypatch, smoke):
    torch.manual_seed(0)
    source = tmp_path / "review" / "plan.json"
    source.parent.mkdir()
    plan = runner.source_plan(runner.ROOT / "docs/evaluation_records/20261209_sequence_retention_plan_received.json")
    root = tmp_path / "data"
    plan.update(source_summary=str(tmp_path / "semantic" / "summary.json"), data_root=str(root))
    runner.save(source, plan)
    output = tmp_path / "train"
    count = 6 if smoke else 5
    for sequence in runner.TRAIN:
        (root / sequence).mkdir(parents=True)
        runner.save(root / sequence / "metadata.json", dict(dataset="M3ED", sequence_name=sequence,
                    frame_count=count, timestamps=list(range(count))))

    model = torch.nn.Module()
    model.project_h = torch.nn.Linear(384, 384)
    model.eval().requires_grad_(False)
    frozen = model.project_h.weight.clone()
    backend = SimpleNamespace(model=model, device=torch.device("cpu"), prepared_root=root,
        cfg=SimpleNamespace(dataset=SimpleNamespace(train_sequences=runner.TRAIN)), reset=mock.Mock(),
        close=mock.Mock(), identity=plan["models"][runner.CONDITION]["h"])
    calls, history = [], []

    def prepared_frames(path, sequence, cfg, dataset):
        assert path == root and dataset == "m3ed"
        calls.append(sequence)
        for index in range(1, count):
            yield dict(frame_index=index, sequence_name=sequence, timestamp=index)

    def extract(frame, *, continuous):
        assert not continuous and not torch.is_grad_enabled()
        return torch.randn(3, 384), torch.rand(3), None, (1, 3)

    backend.extract = extract
    teacher = SimpleNamespace(verify=mock.Mock(), identity=dict(sequences={}))

    @torch.inference_mode()
    def get(frame):
        sequence = frame["sequence_name"]
        info = teacher.identity["sequences"].setdefault(sequence, dict(split="train", reads=0,
            prepared_metadata_sha256=runner.sha256_file(root / sequence / "metadata.json")))
        info["reads"] += 1
        return torch.full((3, 384), float(frame["frame_index"]))

    teacher.get = get
    controller = MemoryController()
    initial = controller.gates[-1].weight.detach().clone()
    training_step = controller.training_step

    def record(current, activity, state, tokens, project_h, *, previous_teacher):
        marker = None if previous_teacher is None else previous_teacher[0, 0].item()
        history.append((marker, None if state is None else state.requires_grad))
        return training_step(current, activity, state, tokens, project_h, previous_teacher=previous_teacher)

    controller.training_step = record

    def dispatch(jobs, gpus, *, worker_command, state_dir, **kwargs):
        state_dir.mkdir()
        result = state_dir / "result.json"
        command = worker_command(jobs[0], state_dir / "status.json", result)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpus[0])
        runner.main(command[3:])
        return {"D5": runner.read(result)}

    monkeypatch.setattr(runner, "_run", mock.Mock())
    monkeypatch.setattr(runner, "validate_sources", mock.Mock())
    monkeypatch.setattr(runner, "source_assets", lambda *args: {})
    monkeypatch.setattr(runner, "idle_gpus", lambda devices: devices)
    monkeypatch.setattr(runner, "run_parallel", dispatch)
    monkeypatch.setattr("event_state.dense.source.prepared_frames", prepared_frames)
    monkeypatch.setattr("event_state.evaluation.sequence_memory.MemoryBackend", lambda *args, **kwargs: backend)
    monkeypatch.setattr("event_state.evaluation.sequence_memory_teacher.MemoryTeacher", lambda *args, **kwargs: teacher)
    monkeypatch.setattr("event_state.models.selective_memory.MemoryController", lambda dim: controller)
    flags = ["--max-frames-per-sequence", "4"] if smoke else []
    with mock.patch.dict(runner.os.environ):
        runner.main(["--source-plan", str(source), "--output", str(output), "--epochs", "2", "--tbptt", "2", *flags])
    monkeypatch.setattr("event_state.models.selective_memory.MemoryController", MemoryController)
    assert calls == runner.TRAIN * 2
    assert backend.reset.call_count == 6
    backend.close.assert_called_once()
    teacher.verify.assert_called_once()
    assert history == [(None, None), (1, False), (2, True), (3, False)] * 6
    assert model.project_h.weight.grad is None and torch.equal(model.project_h.weight, frozen)
    assert not torch.equal(controller.gates[-1].weight, initial)
    assert (output / "_SUCCESS").is_file()
    summary = runner.read(output / "summary.json")
    assert summary["frames"] == 24 and summary["steps"] == 12
    payload = torch.load(output / "controller.pt", weights_only=True, map_location="cpu")
    assert payload["training_sequences"] == runner.TRAIN
    assert payload["supervision"] == summary["supervision"] == SUPERVISION
    assert payload["steps"] == 12 and payload["max_frames_per_sequence"] == (4 if smoke else None)
    lookup = (output / "controller.pt", runner.sha256_file(source), backend.identity["backbone_sha256"])
    if smoke:
        with pytest.raises(ValueError, match="smoke"):
            controller_info(*lookup)
    else:
        restored = load_controller(controller_info(*lookup), "cpu")
        assert torch.equal(restored.gates[-1].weight, controller.gates[-1].weight)
        assert not restored.training and all(not p.requires_grad for p in restored.parameters())
    rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    assert [row["windows"] for row in rows] == [2, 1] * 6
    assert all(0 <= row[key] <= 1 for row in rows for key in ("read", "write", "supervised"))


def test_training_refuses_unfrozen_backbone_or_wrong_sequences():
    model = torch.nn.Linear(4, 4)
    backend = SimpleNamespace(model=model, cfg=SimpleNamespace(dataset=SimpleNamespace(train_sequences=runner.TRAIN)))
    with pytest.raises(ValueError, match="frozen"):
        runner.train(backend, None, None, dict.fromkeys(runner.TRAIN), None, None, None)
    model.eval().requires_grad_(False)
    with pytest.raises(ValueError, match="train3"):
        runner.train(backend, None, None, dict.fromkeys(["car_urban_day_rittenhouse"]), None, None, None)
