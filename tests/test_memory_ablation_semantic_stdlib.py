"""Portable integrity checks for the memory study's h/z Semantic dispatcher."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_memory_ablation_semantic as suite
from tests import test_encoder_only_semantic_launcher_stdlib as encoder_tests


class MemorySemanticTests(unittest.TestCase):
    head_config = encoder_tests.EncoderOnlyLauncherTests.head_config

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.output, self.scratch = self.root / "out", self.root / "scratch"
        self.flags = ["--output", str(self.output), "--scratch", str(self.scratch),
                      "--data", str(self.root / "data"), "--gpus", "2,0"]
        self.args = suite.parser().parse_args(self.flags)
        self.args.project_root = suite.ROOT
        self.args.stage1_root = self.root / 'stage1'
        self.refs = suite.reference_rows()
        self.checkpoints = {}
        for ds,c in suite.requested_models(self.args):
            path=self.write(suite.checkpoint_path(self.args,ds,c),f'{ds}:{c}:backbone'.encode())
            self.checkpoints[f'{ds}_{c}']=dict(checkpoint=str(path),backbone_sha256=suite.sha256_file(path),
                initialized_from='source.pt',initial_checkpoint_sha256='b'*64,
                mask_recipe=suite.conditions.mask_recipe(c),loss_recipe=suite.conditions.loss_recipe(c),
                global_step=10000,seed=0)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value) if isinstance(value,bytes) else path.write_text(json.dumps(value))
        return path

    def controls(self):
        result={}
        for ds in self.args.datasets:
            head=self.write(self.root/ds/"control.pt",b"e0")
            self.write(head.parent/"config.json",self.head_config(ds,"z"))
            recipe,_=suite.head_recipe(ds,"z",head)
            result[ds]=dict(dataset=ds,condition="E0",mIoU=dict.fromkeys(suite.GROUPS,.5),head_recipe=recipe)
        return result

    def make_attempt(self, ds, condition, feature, *, attempt="run-fixture", score=.51, cache=True):
        checkpoint=self.checkpoints[f"{ds}_{condition}"]
        directory=self.output/suite.job_key(ds,condition,feature)/attempt
        path=directory/("final/last.pt" if ds=="dsec" else f"{feature}/best.pt")
        head=self.write(path,f"{ds}:{condition}:{feature}:{attempt}".encode())
        config=self.head_config(ds,feature)
        cache_dir=self.scratch/suite.job_key(ds,condition,feature)/attempt
        config['feature_cache_dir']=str(cache_dir)
        if feature=='z':
            config.update(encoder_only=True,readout='encoder_only_z',backbone_sha256=checkpoint['backbone_sha256'])
        self.write(head.parent/'config.json',config)
        activity=deepcopy(self.refs[ds,'E1'])
        activity.update(activity_manifest={'manifest_sha256':activity.pop('manifest_sha256')},
            condition_label=suite.label(condition,feature),head_sha256=suite.sha256_file(head))
        for row in activity['groups'].values(): row['metrics']['mIoU']=score
        report=dict(feature=feature,role='test' if ds=='dsec' else 'validation',mIoU=score,activity_evaluation=activity)
        if feature=='z': report.update(encoder_only=True,readout='encoder_only_z',backbone_sha256=checkpoint['backbone_sha256'])
        self.write(directory/('activity_test.json' if ds=='dsec' else f'{feature}/activity_groups.json'),report)
        self.write(directory/'_SUCCESS',b'complete')
        if ds=='dsec':
            metrics=directory/'development/metrics.jsonl'
            metrics.parent.mkdir(parents=True,exist_ok=True)
            metrics.write_text(json.dumps({'epoch':0,'val/mIoU':.4})+'\n'+json.dumps({'epoch':1,'val/mIoU':.5})+'\n')
        proof=dict(checkpoint_sha256=checkpoint['backbone_sha256'],feature=feature,
            readout='encoder_only_z' if feature=='z' else 'continuous_h',metadata_sha256={'seq':'c'*64},identity=None)
        if cache:
            self.write(cache_dir/'payload.bin',b'cache owned by this attempt')
        with patch.object(suite,'cache_provenance',return_value=proof):
            result=suite.verify_head(self.args,ds,condition,feature,checkpoint,attempt)
        return result

    def add_history(self, result):
        reference=self.refs[result['dataset'],'E1']
        reset={g:v-.01 for g,v in result['mIoU'].items()}
        history=dict(state_policy='reset_each_window',learned_skip_scales={'12':.4},learned_skip_scale=.4,
            head_sha256=result['head_sha256'],backbone_sha256=result['backbone_sha256'],
            activity_manifest_sha256=reference['manifest_sha256'],comparison_hashes={k:reference[k] for k in suite.HASHES},
            continuous_report=result['report'],continuous_mIoU=result['mIoU'],reset_each_window_mIoU=reset,
            continuous_minus_reset_pp={g:100*(v-reset[g]) for g,v in result['mIoU'].items()})
        path=Path(result['head']).parents[1]/'history.json'
        self.write(path,dict(identity=dict(head_sha256=result['head_sha256'],backbone_sha256=result['backbone_sha256'],
            continuous_report_sha256=result['report_sha256']),evaluation=history))
        result.update(history=history,history_path=str(path),history_sha256=suite.sha256_file(path))
        return result

    def test_plan_is_torch_free_read_only_and_has_eight_m3ed_h_z_jobs(self):
        before='torch' in sys.modules
        with redirect_stdout(io.StringIO()) as out,patch.object(suite,'checked_checkpoints',side_effect=AssertionError):
            suite.main(self.flags)
        self.assertEqual(out.getvalue().count('| checkpoint:'),8)
        self.assertIn('step_00010000.pt',out.getvalue());self.assertNotIn('[dsec_',out.getvalue())
        self.assertFalse(self.output.exists());self.assertFalse(self.scratch.exists())
        self.assertEqual(before,'torch' in sys.modules)
        with redirect_stdout(io.StringIO()) as out:
            suite.main([*self.flags,'--datasets','m3ed','dsec'])
        self.assertEqual(out.getvalue().count('| checkpoint:'),16)

    def test_status_and_invalid_scope_do_not_load_weights(self):
        with redirect_stdout(io.StringIO()) as out,patch.object(suite,'checked_checkpoints',side_effect=AssertionError):
            suite.main([*self.flags,'--status'])
        self.assertIn('0/8',out.getvalue())
        for flags in (['--steps','0'],['--cross-weight','nan'],['--gpus','0,0'],['--datasets','m3ed','m3ed']):
            with self.subTest(flags=flags),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit): suite.main(flags)
        self.assertFalse(self.output.exists())

    def test_m3ed_command_bypasses_temporal_only_for_z(self):
        c=suite.CONDITIONS[0]
        for feature in ('z','h'):
            cmd=suite.m3ed_command(self.args,'weight.pt',self.scratch,self.output,c,feature)
            self.assertEqual('--encoder-only' in cmd,feature=='z')
            self.assertEqual(cmd[cmd.index('--features')+1],feature)

    def test_z_verification_rejects_false_readout_or_changed_head_configuration(self):
        ds,c='m3ed',suite.CONDITIONS[0]
        row=self.make_attempt(ds,c,'z')
        self.write(self.output/suite.job_key(ds,c,'z')/'verified.json',row)
        suite.verify_saved(self.args,ds,c,'z',self.checkpoints[f'{ds}_{c}'])
        report=Path(row['report']);original=suite.read(report)
        self.write(report,dict(original,encoder_only=False))
        with self.assertRaisesRegex(ValueError,'bypass'): suite.verify_saved(self.args,ds,c,'z',self.checkpoints[f'{ds}_{c}'])
        self.write(report,original)
        proof=Path(row['feature_provenance_path']);self.write(proof,dict(row['feature_provenance'],feature='h'))
        with self.assertRaisesRegex(ValueError,'proof changed'): suite.verify_saved(self.args,ds,c,'z',self.checkpoints[f'{ds}_{c}'])

    def test_h_history_requires_same_head_support_and_consistent_pp_units(self):
        ds,c='m3ed',suite.CONDITIONS[0]
        row=self.add_history(self.make_attempt(ds,c,'h'))
        suite.validate_history(row,row['history'],self.refs[ds,'E1'])
        for field,value in (('head_sha256','other'),('state_policy','continuous'),('continuous_report','other')):
            bad=dict(row['history'],**{field:value})
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'History scores'):
                suite.validate_history(row,bad,self.refs[ds,'E1'])
        bad=deepcopy(row['history']);bad['continuous_minus_reset_pp']['p00_20']=.01
        with self.assertRaisesRegex(ValueError,'History scores'): suite.validate_history(row,bad,self.refs[ds,'E1'])
        self.write(self.output/suite.job_key(ds,c,'h')/'verified.json',row)
        suite.verify_saved(self.args,ds,c,'h',self.checkpoints[f'{ds}_{c}'])
        self.write(Path(row['history_path']),dict(evaluation=row['history']))
        with self.assertRaisesRegex(ValueError,'history evaluation changed'):
            suite.verify_saved(self.args,ds,c,'h',self.checkpoints[f'{ds}_{c}'])

    def test_summary_waits_for_h_reset_and_both_features_and_checks_pair_identity(self):
        ds,c='m3ed',suite.CONDITIONS[0]
        self.args.conditions=[c]
        controls=self.controls();h=self.add_history(self.make_attempt(ds,c,'h',score=.54));z=self.make_attempt(ds,c,'z',score=.52)
        fitted={suite.job_key(ds,c,'h'):h}
        suite.write_summary(self.args,controls,fitted,workers_finished=True)
        self.assertFalse((self.output/'_SUCCESS').exists());self.assertFalse(suite.read(self.output/'summary.json')['comparisons'])
        fitted[suite.job_key(ds,c,'z')]=z
        suite.write_summary(self.args,controls,fitted)
        self.assertFalse((self.output/'_SUCCESS').exists())
        suite.write_summary(self.args,controls,fitted,workers_finished=True)
        self.assertTrue((self.output/'_SUCCESS').exists())
        compared=suite.read(self.output/'summary.json')['comparisons'][f'{ds}_{c}']
        self.assertAlmostEqual(compared['h_minus_z_pp']['all'],2)
        self.assertAlmostEqual(compared['z_minus_E0_pp']['p00_20'],2)
        self.assertAlmostEqual(compared['history_gain_pp']['all'],1)
        z['backbone_sha256']='different'
        with self.assertRaisesRegex(ValueError,'h/z heads differ'): suite.write_summary(self.args,controls,fitted)

    def test_preflight_checks_both_readouts_without_creating_outputs(self):
        with patch.dict(os.environ),redirect_stdout(io.StringIO()), \
             patch.object(suite,'checked_checkpoints',return_value=self.checkpoints), \
             patch.object(suite,'load_baselines',return_value=self.controls()), \
             patch.object(suite.subprocess,'run') as run,patch.object(suite,'run_parallel') as queue:
            suite.main([*self.flags,'--preflight'])
        self.assertEqual(run.call_count,8)
        self.assertEqual(sum('--encoder-only' in c.args[0] for c in run.call_args_list),4)
        self.assertTrue(all('--preflight' in c.args[0] for c in run.call_args_list))
        queue.assert_not_called();self.assertFalse(self.output.exists());self.assertFalse(self.scratch.exists())

    def test_snapshot_detects_target_replacement(self):
        path=self.write(self.root/'target.bin',b'original')
        stat=path.stat();snapshot={str(path):dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=suite.sha256_file(path))}
        suite.check_snapshot(snapshot)
        path.write_bytes(b'new target')
        with self.assertRaisesRegex(ValueError,'inputs changed'): suite.check_snapshot(snapshot)

    def test_checkpoint_plan_binds_arm_recipe_and_shared_initial_weights(self):
        self.args.stage1_root=self.root/'stage1'
        source=self.write(self.root/'source/checkpoints/step_00099999.pt',b'initial common model')
        source_sha=suite.sha256_file(source)
        configs,planned={},[]
        for ds,c in suite.requested_models(self.args):
            cfg=encoder_tests.EncoderOnlyLauncherTests.config(self,ds,'E1_b12_skip')
            cfg['dataset']['sequence_length']=16
            cfg['loss'].update(suite.conditions.loss_recipe(c))
            cfg['training'].update(max_steps=10000,observation_mask=suite.conditions.mask_recipe(c),
                initialize_from=str(source),initialize_sha256=source_sha,gradient_accumulation=1,
                sampling=dict(mode='mixed',batching='joined',random_batch_size=2,stream_batch_size=2,
                              random_weight=1.,stream_weight=1.))
            path=suite.checkpoint_path(self.args,ds,c)
            self.write(path,b'continued model')
            configs[str(path)]=cfg
            planned.append(dict(name=f'{ds}_{c}_w1',initial_checkpoint_sha256=source_sha,
                mask_recipe=suite.conditions.mask_recipe(c),loss_recipe=suite.conditions.loss_recipe(c)))
        self.write(self.args.stage1_root/'plan.json',planned)
        loader=lambda path: SimpleNamespace(config=configs[str(path)],global_step=10000)
        with patch.dict(sys.modules,{'event_state.training':SimpleNamespace(load_checkpoint_config_metadata=loader)}):
            result=suite.checked_checkpoints(self.args)
            self.assertEqual(len(result),4)
            self.assertEqual({r['initial_checkpoint_sha256'] for r in result.values()},{source_sha})
            planned[0]['loss_recipe']['cross_weight']=1
            self.write(self.args.stage1_root/'plan.json',planned)
            with self.assertRaisesRegex(ValueError,'Cross-loss recipe'): suite.checked_checkpoints(self.args)
            planned[0]['loss_recipe']=suite.conditions.loss_recipe(suite.CONDITIONS[0])
            self.write(self.args.stage1_root/'plan.json',planned)
            source.write_bytes(b'changed initial weights')
            with self.assertRaisesRegex(ValueError,'Initial Stage 1 checkpoint changed'): suite.checked_checkpoints(self.args)

    def test_h_cache_proof_binds_sources_targets_and_excludes_protected_test_sequences(self):
        self.args.m3ed_target_root=self.root/'targets'
        cache=self.scratch/'cache';c=suite.CONDITIONS[0];checkpoint=self.checkpoints[f'm3ed_{c}']
        source_identity,snapshot={},{}
        split=suite.load_common('m3ed')['splits']
        for seq in (*split['train'],*split['val']):
            event=self.write(self.args.data/'m3ed_cache/half_dagr'/seq/'metadata.json',dict(sequence_name=seq))
            target=self.write(self.args.m3ed_target_root/seq/'targets.h5',b'semantic target fixture')
            source_identity[seq]=[suite.sha256_file(event),suite.sha256_file(target)]
            for p in (event,target): snapshot[str(p)]=dict(sha256=suite.sha256_file(p))
            self.write(cache/seq/'metadata.json',dict(features=['h'],state_policy='continuous',
                checkpoint_sha256=checkpoint['backbone_sha256'],cached_frame_indices=[1]))
        self.write(self.output/'inputs.json',dict(data_snapshots={'m3ed':snapshot}))
        self.write(cache/'_SUCCESS',b'complete')
        identity=dict(checkpoint_sha256=checkpoint['backbone_sha256'],features=['h'],sources=source_identity)
        self.write(cache/'identity.json',identity)
        cfg=dict(feature_cache_dir=str(cache))
        result=suite.cache_provenance(self.args,'m3ed','h',checkpoint,cache,cfg)
        self.assertEqual(set(result['metadata_sha256']),set(split['train'])|set(split['val']))
        identity['sources'][split['train'][0]][1]='wrong target'
        self.write(cache/'identity.json',identity)
        with self.assertRaisesRegex(ValueError,'different source events or Semantic targets'):
            suite.cache_provenance(self.args,'m3ed','h',checkpoint,cache,cfg)

    def test_success_cleanup_keeps_other_caches_and_failure_preserves_partial(self):
        ds,c,feature='m3ed',suite.CONDITIONS[0],'z'
        self.args.worker_status=self.root/'worker-status.json';self.args.worker_cache_bytes=100
        checkpoint=self.checkpoints[f'{ds}_{c}'];kept=self.write(self.scratch/'another-cache/keep.bin',b'keep')
        made=[]
        def fit(command,**kwargs):
            cache=Path(command[command.index('--cache')+1]);made.append(self.write(cache/'features.bin',b'this attempt'))
        row=dict(dataset=ds,condition=c,feature=feature,mIoU=dict.fromkeys(suite.GROUPS,.5))
        with patch.object(suite.subprocess,'run',side_effect=fit),patch.object(suite,'verify_head',return_value=row),redirect_stdout(io.StringIO()):
            result=suite.run_probe(self.args,ds,c,feature,checkpoint,9)
        self.assertTrue(kept.exists());self.assertFalse(made[0].exists())
        self.assertGreaterEqual(result['wall_seconds'],0)
        status=suite.read(self.args.worker_status)
        self.assertEqual(status['phase'],'completed');self.assertIn('started_at',status)
        def fail(command,**kwargs):
            fit(command,**kwargs)
            raise RuntimeError('failed cache extraction')
        with patch.object(suite.subprocess,'run',side_effect=fail),self.assertRaisesRegex(RuntimeError,'cache extraction'):
            suite.run_probe(self.args,ds,suite.CONDITIONS[1],feature,checkpoint,9)
        self.assertTrue(made[-1].exists())
        self.assertFalse((self.output/suite.job_key(ds,suite.CONDITIONS[1],feature)/'verified.json').exists())

    def test_resume_and_failure_never_mark_early_success(self):
        submitted=[];controls=self.controls()
        def schedule(jobs,gpus,*,worker_command,on_complete,**kwargs):
            for job in jobs:
                self.assertFalse((self.output/'_SUCCESS').exists())
                cmd=worker_command(job,self.root/'status.json',self.root/'result.json')
                self.assertIn('--cross-weight',cmd);self.assertIn('--worker-result',cmd)
                row=self.make_attempt(job['dataset'],job['condition'],job['feature'])
                if job['feature']=='h': self.add_history(row)
                suite.save(self.output/job['name']/'verified.json',row)
                submitted.append(job['name']);on_complete(job['name'],row)
                self.assertFalse((self.output/'_SUCCESS').exists())
                if len(submitted)==2: raise RuntimeError('fixture interruption')
        with patch.dict(os.environ),redirect_stdout(io.StringIO()), \
             patch.object(suite,'checked_checkpoints',return_value=self.checkpoints), \
             patch.object(suite,'load_baselines',return_value=controls),patch.object(suite,'data_snapshot',return_value={}), \
             patch.object(suite,'estimate_bytes',return_value=100),patch.object(suite,'run_parallel',side_effect=schedule) as queue:
            with self.assertRaisesRegex(RuntimeError,'fixture interruption'): suite.main([*self.flags,'--execute'])
            self.assertFalse((self.output/'_SUCCESS').exists())
            suite.main([*self.flags,'--execute'])
            self.assertEqual(len(submitted),8);self.assertEqual(len(set(submitted)),8)
            self.assertTrue((self.output/'_SUCCESS').exists())
            suite.main([*self.flags,'--execute']);self.assertEqual(queue.call_count,2)
            controls['m3ed']['changed']=True
            with self.assertRaisesRegex(ValueError,'Different inputs'): suite.main([*self.flags,'--execute'])


if __name__=='__main__':
    unittest.main()
