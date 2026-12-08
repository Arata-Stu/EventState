"""Server-only tiny Torch/Hydra checks; do not execute on the local Mac."""
import copy

import pytest
import torch
from torch import nn

from event_state.training.engine import EventStateTrainer
from event_state.training.factory import validate_config
from event_state.training.warm_start import validate_initialization_config, initialize_student
from tests.test_memory_warm_start_server import synthetic_source
from tools import sequence_length_conditions as c
from tools.run_sequence_length_stage1 import parser, plan, compose_job


def test_all_three_sequence_commands_compose_and_keep_joint_training_recipe(tmp_path):
    args=parser().parse_args(['--stage','full','--output-root',str(tmp_path/'output')])
    for job in plan(args):
        job['initial_checkpoint_sha256']='a'*64
        job['command']=[v.replace('UNVERIFIED_PREFLIGHT_REQUIRED','a'*64) for v in job['command']]
        cfg,current=compose_job(job)
        validate_config(cfg)
        c.validate_checkpoint(current,'m3ed',job['condition'],10000,steps=10000,initial_checkpoint_sha256='a'*64,source_plan=job)
        source=copy.deepcopy(current)
        source['dataset']['sequence_length']=16
        source['model']['temporal']['detach_state_every']=None
        source['training'].update(max_steps=99999,batch_size=4)
        source['training']['sampling'].update(random_batch_size=2,stream_batch_size=2)
        for key in ('initialize_from','initialize_sha256','observation_mask','sequence_length_study'):
            source['training'].pop(key,None)
        for key in ('kind','intra_weight','cross_weight','gram_row_chunk_size','relation_gradient_diagnostics'):
            source['loss'].pop(key)
        validate_initialization_config(current,source,99999)


class TinyMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_encoder=nn.Linear(1,1,bias=False)
        nn.init.ones_(self.event_encoder.weight)

    def forward_sequence(self,events,state=None):
        batch,windows=events.shape[:2]
        z=self.event_encoder(events.reshape(batch,windows,1)).unsqueeze(-2)
        memory=torch.zeros_like(z[:,0]) if state is None else state
        values=[]
        for frame in z.unbind(1):
            memory=.9*memory+frame
            values.append(memory)
        return dict(z=z,h=torch.stack(values,dim=1),state=memory)


def forward(events,detach):
    trainer=EventStateTrainer.__new__(EventStateTrainer)
    trainer.model=TinyMemory()
    trainer.config=dict(model=dict(temporal=dict(detach_state_every=detach)))
    return trainer._forward_student(events)


def test_detach16_preserves32window_state_values_but_blocks_late_loss_to_early_inputs():
    full_input=torch.ones(1,32,1,1,1,requires_grad=True)
    detached_input=full_input.detach().clone().requires_grad_()
    full=forward(full_input,None)
    detached=forward(detached_input,16)
    torch.testing.assert_close(full['h'],detached['h'])
    full['h'][:,-1].sum().backward()
    detached['h'][:,-1].sum().backward()
    assert full_input.grad[:,:16].abs().sum()>0
    assert detached_input.grad[:,:16].abs().sum()==0
    assert detached_input.grad[:,16:].abs().sum()>0
    torch.testing.assert_close(full_input.grad[:,16:],detached_input.grad[:,16:])


def test_all_chunk_losses_still_backpropagate_to_all_chunks_with_detach16():
    events=torch.ones(1,32,1,1,1,requires_grad=True)
    result=forward(events,16)
    result['h'].sum().backward()
    assert events.grad[:,:16].abs().sum()>0
    assert events.grad[:,16:].abs().sum()>0


@pytest.mark.parametrize('condition',c.CONDITIONS)
def test_sequence_warm_start_remains_weights_only(tmp_path,monkeypatch,condition):
    source,current,payload,path=synthetic_source(tmp_path,monkeypatch)
    arm=c.ARMS[condition]
    current['dataset']['sequence_length']=arm['sequence_length']
    current['model']['temporal']['detach_state_every']=arm['detach_state_every']
    current['training'].update(sequence_length_study=condition,batch_size=2*arm['branch_batch_size'],
        observation_mask=c.mask_recipe(condition))
    current['training']['sampling'].update(random_batch_size=arm['branch_batch_size'],stream_batch_size=arm['branch_batch_size'])
    current['loss'].update(c.loss_recipe(condition))
    # Simulate content-aware signatures without external DINO files.
    from event_state.training import checkpoint as checkpoint_module
    monkeypatch.setattr(checkpoint_module,'critical_config',lambda cfg,mode: {k:copy.deepcopy(cfg[k]) for k in ('model','teacher')})
    target=nn.Linear(2,2)
    before=torch.get_rng_state().clone()
    result=initialize_student(target,current)
    assert result['weights_only'] and result['optimizer_reset'] and result['scheduler_reset'] and result['state_reset']
    assert torch.equal(before,torch.get_rng_state())
    assert all(torch.equal(target.state_dict()[key],value) for key,value in source.state_dict().items())
