"""Tiny CPU fixtures for receipt-bound inference; execute on the server only."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import sha256_file
from event_state.evaluation import sequence_retention_backend as module
from tests.test_memory_ablation_stage1_stdlib import source_config


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.tensor(1.))
        self.event_encoder=SimpleNamespace(patch_size=16)
        self.forward_calls=self.encoder_calls=0

    def forward(self,events,state=None):
        self.forward_calls+=1
        value=events.mean()*self.weight
        state=value if state is None else state+value
        h=state.expand(1,1,22*40,384)
        # Deliberately wrong sentinel to catch accidental reuse for the z head.
        return dict(h=h,z=torch.full_like(h,77.),state=state)

    def encode_event(self,events):
        self.encoder_calls+=1
        return events.new_full((1,22*40,384),1.234567)


class TinyHead(nn.Module):
    def __init__(self,**kwargs):
        super().__init__()
        self.bias=nn.Parameter(torch.zeros(()))
        self.last_features=None
        self.calls=0

    def forward(self,features):
        self.calls+=1
        self.last_features=features.detach().clone()
        logits=features.new_zeros((1,11,352,640))
        logits[:,1]=features.mean()+self.bias
        return logits


class TinyTargets:
    def __init__(self,*args):self.closed=False
    def get(self,sequence,timestamp):return np.zeros((352,640),dtype=np.uint8)
    def close(self):self.closed=True


@pytest.fixture
def receipt_fixture(tmp_path,monkeypatch):
    import event_state.training as training
    import event_state.segmentation as segmentation
    cfg=source_config()
    cfg['dataset'].update(input_height=352,input_width=640,prepared_root=str(tmp_path/'prepared'))
    backbone=tmp_path/'backbone.pt';backbone.write_bytes(b'verified student weights')
    backbone_sha=sha256_file(backbone)
    monkeypatch.setattr(training,'load_checkpoint_config_metadata',lambda path:SimpleNamespace(config=copy.deepcopy(cfg)))
    monkeypatch.setattr(training,'build_model',lambda cfg,device:TinyModel().to(device))
    monkeypatch.setattr(training,'load_checkpoint',lambda path,**kwargs:None)
    monkeypatch.setattr(segmentation,'EventStateSegmentationHead',TinyHead)
    monkeypatch.setattr(module,'SemanticTargets',TinyTargets)
    receipts={}
    sequences=load_common('m3ed')['splits']['val']
    hashes={key:'a'*64 for key in module.HASHES}
    for feature in ('h','z'):
        directory=tmp_path/feature;directory.mkdir()
        head=directory/'best.pt'
        config=dict(feature=feature,in_channels=384,num_classes=11,head_type='linear',head_width=192,
            label_size=[352,640],precision='fp16',feature_cache_dir=str(tmp_path/'deleted-feature-cache'),
            target_cache_dir=str(tmp_path/'targets'))
        if feature=='z':config.update(encoder_only=True,readout='encoder_only_z',backbone_sha256=backbone_sha)
        torch.save(dict(model=TinyHead().state_dict(),config=config),head)
        (directory/'config.json').write_text(json.dumps(config))
        scores={g:.5 for g in module.GROUPS}
        activity=dict(head_sha256=sha256_file(head),state_policy_by_sequence={s:'continuous' for s in sequences},
            activity_manifest=dict(manifest_sha256='b'*64),groups={g:dict(metrics=dict(mIoU=.5)) for g in module.GROUPS},**hashes)
        report=dict(feature=feature,role='validation',mIoU=.5,activity_evaluation=activity)
        if feature=='z':report.update(encoder_only=True,readout='encoder_only_z',backbone_sha256=backbone_sha)
        path=directory/'activity_groups.json';path.write_text(json.dumps(report))
        receipts[feature]=dict(condition=module.CONDITIONS[0],dataset='m3ed',label='fixture',feature=feature,
            checkpoint=str(backbone),backbone=str(backbone),backbone_sha256=backbone_sha,
            head=str(head),head_sha256=sha256_file(head),head_config_sha256=sha256_file(directory/'config.json'),
            report=str(path),report_sha256=sha256_file(path),mIoU=scores,comparison_hashes=hashes,
            head_recipe=dict(in_channels=384,head_type='linear'),encoder_only=feature=='z',
            readout='encoder_only_z' if feature=='z' else 'continuous_h')
    return receipts,tmp_path


def frame(index):
    return dict(sequence_name='fixture',frame_index=index,timestamp=index*40000,
        previous_timestamp=(index-1)*40000,event_count=1,events=torch.full((3,360,640),.2))


def test_receipt_backend_works_without_cache_and_z_calls_bare_encoder(receipt_fixture):
    receipts,root=receipt_fixture
    backend=module.SequenceRetentionBackend(receipts,root,device='cpu')
    assert not Path(receipts['h']['head']).parent.parent.joinpath('deleted-feature-cache').exists()
    result=backend.step(frame(1))
    assert set(result)=={'h','z'} and all(v.shape==(352,640) and v.dtype==np.uint8 for v in result.values())
    assert backend.model.forward_calls==backend.model.encoder_calls==1
    expected=torch.tensor(1.234567).half().float()
    torch.testing.assert_close(backend.heads['z'].last_features[0,0,0,0],expected)
    assert float(backend.heads['z'].last_features.max())!=77.
    backend.close()


def test_fork_shares_weights_heads_targets_and_preserves_time_position(receipt_fixture):
    receipts,root=receipt_fixture
    backend=module.SequenceRetentionBackend(receipts,root,device='cpu')
    backend.step(frame(1),predict=False)
    branch=backend.fork_without_history()
    assert branch.model is backend.model and branch.heads is backend.heads and branch.targets is backend.targets
    assert branch.state is None and branch._frame_index==backend._frame_index==1
    kept=backend.step(frame(2));reset=branch.step(frame(2))
    np.testing.assert_array_equal(kept['z'],reset['z'])
    torch.testing.assert_close(backend.state,2*branch.state)
    target_reader=backend.targets
    branch.close();assert not target_reader.closed
    backend.close();assert target_reader.closed


def test_unlabeled_or_undisplayed_inputs_still_update_h_without_running_heads(receipt_fixture):
    receipts,root=receipt_fixture
    backend=module.SequenceRetentionBackend(receipts,root,device='cpu')
    assert backend.step(frame(1),predict=False) is None
    assert backend.state is not None and backend.model.forward_calls==1 and backend.model.encoder_calls==0
    assert backend.heads['h'].calls==backend.heads['z'].calls==0
    backend.step(frame(2),predict=False)
    assert backend.model.forward_calls==2
    with pytest.raises(ValueError,match='contiguous'):backend.step(frame(4))
    backend.close()


def test_receipt_pair_and_config_hash_changes_are_rejected(receipt_fixture):
    receipts,root=receipt_fixture
    wrong=copy.deepcopy(receipts);wrong['z']['backbone_sha256']='c'*64
    with pytest.raises(ValueError,match='Receipt pair'):module.SequenceRetentionBackend(wrong,root,device='cpu')
    path=Path(receipts['h']['head']).parent/'config.json'
    cfg=json.loads(path.read_text());cfg['feature']='z';path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='configuration'):module.SequenceRetentionBackend(receipts,root,device='cpu')
