"""Tiny numerical fixtures for the server CPU; never run these on the Mac."""
from copy import deepcopy
import io
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf

from event_state.losses import DistillationLoss
from event_state.models.temporal.lstm import PatchwiseLSTM
from event_state.training.long_sequence import (
    InputRecorder, LongSequenceTrainer, RecordingIterator, assert_exact_step,
    assert_updated_components, configure_temporal_detach, fixed_scaler, model_state_hashes, runtime_config,
)
from event_state.training.optim import WarmupCosineScheduler, build_optimizer


class MiniStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_encoder = nn.Linear(3, 1)
        self.temporal_model = PatchwiseLSTM(1, 1, 1)
        self.h_projector = nn.Linear(1, 2)
        self.z_projector = nn.Linear(1, 2)
        self.encoder_call_lengths = []

    def forward_sequence(self, events, state=None):
        self.encoder_call_lengths.append(events.shape[1])
        z = self.event_encoder(events.mean(dim=(-2,-1)))[:, :, None]
        h, state = self.temporal_model(z, state)
        return dict(z=z, h=h, state=state)

    def project_h(self, value):
        return self.h_projector(value)

    def project_z(self, value):
        return self.z_projector(value)


class BatchIterator:
    epoch = 0

    def __init__(self, name, length):
        self.name, self.length, self.count = name, length, 0

    def state_dict(self):
        return dict(count=self.count)

    def __next__(self):
        start = self.count*self.length
        self.count += 1
        return dict(events=torch.ones(1,self.length,3,1,1)*.13,
            teacher_features=torch.tensor([.27,.9]).expand(1,self.length,1,2).clone(),
            timestamps=torch.arange(start+1,start+self.length+1)[None],
            frame_indices=torch.arange(start+1,start+self.length+1)[None],
            event_counts=torch.ones(1,self.length,dtype=torch.long),
            sequence_name=[self.name],is_sequence_start=torch.tensor([start == 0]))


def trainer(model, tmp_path, *, accumulation=1, cutoff=None):
    configure_temporal_detach(model, cutoff)
    cfg = OmegaConf.create(dict(output=dict(directory=str(tmp_path)), teacher=dict(cache_features=True),
        dataset=dict(activity_mask=False), model=dict(temporal=dict(detach_state_every=cutoff)),
        loss=dict(h_distill=dict(enabled=True), z_objective=dict(type="none",weight=0)),
        training=dict(precision="fp32",gradient_accumulation=accumulation,gradient_clip=1,
            sampling=dict(batching="separate",random_weight=1,stream_weight=1))))
    optimizer = build_optimizer(model,dict(type="adamw",lr=.001,weight_decay=.01))
    return LongSequenceTrainer(model=model,teacher=None,train_loader=None,stream_loader=None,
        validation_loader=None,optimizer=optimizer,
        scheduler=WarmupCosineScheduler(optimizer,warmup_steps=0,total_steps=3),
        h_distillation_loss=DistillationLoss(cosine_weight=0,mse_weight=1),
        z_distillation_loss=DistillationLoss(cosine_weight=0,mse_weight=1),
        config=cfg,checkpoint_config=cfg,device=torch.device("cpu"),logger=SimpleNamespace())


@pytest.mark.parametrize("cutoff",[None,32])
def test_temporal_cutoff_does_not_chunk_the_encoder_and_only_cuts_late_gradient(cutoff,tmp_path):
    model = MiniStudent()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.event_encoder.weight.fill_(1/3)
        native = model.temporal_model.lstm
        native.weight_ih_l0[2,0] = .2
        native.bias_ih_l0[1] = 8
        model.temporal_model.output_projection.weight.fill_(1)
    value = torch.zeros(1,512,3,1,1,requires_grad=True)
    with torch.no_grad():
        value[:,0] = 1
    engine = trainer(model,tmp_path,cutoff=cutoff)
    with torch.backends.mkldnn.flags(enabled=False):
        output = engine._forward_student(value)
        output["h"][:,-1].sum().backward()
    assert model.encoder_call_lengths == [512]
    if cutoff is None:
        assert value.grad[:,0].abs().sum() > 0
    else:
        assert value.grad[:,:480].count_nonzero() == 0
        assert value.grad[:,480:].abs().sum() > 0


@pytest.mark.parametrize("length,accumulation,cutoff",[(32,16,None),(512,1,32),(512,1,None)])
def test_three_arms_execute_native_backward_and_exact1024_window_update(length,accumulation,cutoff,tmp_path):
    torch.manual_seed(74)
    model = MiniStudent()
    engine = trainer(model,tmp_path,accumulation=accumulation,cutoff=cutoff)
    initial = model_state_hashes(model)
    recorder = InputRecorder(io.StringIO())
    recorder.attempt = 1
    random = RecordingIterator(BatchIterator("random",length),"random",recorder)
    stream = RecordingIterator(BatchIterator("stream",length),"stream",recorder)
    with torch.backends.mkldnn.flags(enabled=False):
        metrics = engine.train_optimizer_step(random,stream)
    assert_exact_step(metrics,engine,1,1024)
    assert recorder.frames == engine.input_frames_seen == 1024
    assert len(model.encoder_call_lengths) == 2*accumulation
    assert set(model.encoder_call_lengths) == {length}
    assert_updated_components(initial,model_state_hashes(model))
    assert random.state_dict()["count"] == accumulation


def test_detach_changes_gradients_without_changing_forward_state(tmp_path):
    torch.manual_seed(75)
    model = MiniStudent()
    value = torch.randn(1,64,3,1,1)
    full, truncated = deepcopy(model), deepcopy(model)
    a,b = trainer(full,tmp_path,cutoff=None),trainer(truncated,tmp_path,cutoff=32)
    with torch.backends.mkldnn.flags(enabled=False):
        left,right = a._forward_student(value),b._forward_student(value)
    torch.testing.assert_close(left["h"],right["h"],rtol=1e-5,atol=1e-6)
    for x,y in zip(left["state"],right["state"]):
        torch.testing.assert_close(x,y,rtol=1e-5,atol=1e-6)


def test_input_recorder_detects_tensor_and_clock_changes_without_retaining_batches():
    first = next(BatchIterator("same",2))
    rec = InputRecorder(io.StringIO())
    rec.record("random",0,first)
    changed_clock = dict(first,timestamps=first["timestamps"]+100)
    same_data = InputRecorder(io.StringIO());same_data.record("random",0,changed_clock)
    assert rec.summary()["input_tensors_sha256"] == same_data.summary()["input_tensors_sha256"]
    assert rec.summary()["schedule_sha256"] != same_data.summary()["schedule_sha256"]
    changed_tensor = dict(first,teacher_features=first["teacher_features"]+1)
    different = InputRecorder(io.StringIO());different.record("random",0,changed_tensor)
    assert rec.summary()["input_tensors_sha256"] != different.summary()["input_tensors_sha256"]
    assert not hasattr(rec,"records")
    assert json.loads(rec.stream.getvalue())["events_sha256"]


def test_no_skip_guard_rejects_nonfinite_gradients_or_changed_budget():
    metrics = dict(loss=.1,h_distill_loss=.1,h_projected_cosine=.9,optimizer_step_skipped=0,
                   frames_per_update=1024,**{name:.2 for name in
                   ("grad_norm","grad_norm/event_encoder","grad_norm/temporal","grad_norm/h_projector")})
    state = SimpleNamespace(global_step=1,optimizer_attempts=1,input_frames_seen=1024)
    assert_exact_step(metrics,state,1,1024)
    with pytest.raises(RuntimeError):
        assert_exact_step(dict(metrics,optimizer_step_skipped=1),state,1,1024)
    with pytest.raises(FloatingPointError):
        assert_exact_step(dict(metrics,**{"grad_norm/temporal":float("inf")}),state,1,1024)
    with pytest.raises(RuntimeError):
        assert_exact_step(metrics,SimpleNamespace(global_step=1,optimizer_attempts=1,input_frames_seen=64),1,1024)


def test_fixed_scaler_rejects_accidental_cpu_training():
    with pytest.raises(ValueError,match="CUDA FP16"):
        fixed_scaler("cpu",dict(scaler_init_scale=128,scaler_growth_interval=10**9))


def test_runtime_adapter_sets_budget_cutoff_and_schedule_without_changing_source(tmp_path,monkeypatch):
    from event_state.dense import common_protocol
    from tools.long_sequence_protocol import ARMS
    from tools.sequence_memory_protocol import PROFILES,STREAM_POLICY
    monkeypatch.setattr(common_protocol,"audit_common",lambda _raw:None)
    source=dict(dataset=dict(name="m3ed",train_sequences=["a","b","c"]),teacher=dict(cache_features=True),
        training=dict(sampling=dict(stream_segments_per_sequence=2)),scheduler=dict(warmup_steps=99),
        model=dict(temporal=dict(after_blocks=[12],residual_skip=True),event_encoder={}),
        loss=dict(h_distill=dict(enabled=True),z_objective=dict(type="none")),output={})
    for name in ("a","b","c"):
        path=tmp_path/name;path.mkdir();(path/"metadata.json").write_text(json.dumps(dict(frame_count=10001)))
    plan=dict(source=dict(config=source),split=dict(train=["a","b","c"]),
        measurement=dict(seed=0),stream_policy=STREAM_POLICY,profiles=PROFILES,arms=ARMS,
        paths=dict(prepared_root=str(tmp_path),teacher_cache_dir=str(tmp_path),teacher_checkpoint="fixture.pth"),
        training=dict(steps=625,smoke_steps=3,warmup_fraction=.01,frames_per_update=1024))
    before=deepcopy(source)
    for condition,arm in ARMS.items():
        cfg,layout,_ = runtime_config(plan,condition,"full",tmp_path,torch.device("cpu"))
        assert cfg.training.max_steps == 625 and cfg.scheduler.warmup_steps == 6
        assert cfg.training.gradient_accumulation == arm["gradient_accumulation"]
        assert cfg.model.temporal.detach_state_every == arm["detach_state_every"]
        assert cfg.training.sampling.batching == "joined"
        assert layout["segments_per_sequence"] == 2
    assert source == before
