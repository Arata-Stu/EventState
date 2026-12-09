"""Portable matched-budget, artifact, pipeline and progress regression tests."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import long_sequence_protocol as protocol
from tools import run_long_sequence as pipeline
from tools.placement_gpu import PROJECT, semantic_worker_gpus


class LongSequenceTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name).resolve()
        self.source=self.root/'source.pt';self.source.write_bytes(b'fixture shared model')
        stat=self.source.stat()
        self.plan=dict(study=protocol.STUDY,version=1,source=dict(condition=protocol.SOURCE,global_step=10000,
            checkpoint=str(self.source),checkpoint_sha256=protocol.sha256_file(self.source)),
            split=dict(train=list(protocol.TRAIN),validation=list(protocol.VALIDATION)),arms=deepcopy(protocol.ARMS),
            profiles=protocol.PROFILES,stream_policy=protocol.STREAM_POLICY,measurement=dict(seed=0,precision='fp16'),
            training=dict(steps=625,smoke_steps=3,frames_per_update=1024,seed=0,precision='fp16',
                scaler_init_scale=128.,scaler_growth_interval=1000000000,warmup_fraction=.01,
                encoder_execution='whole clip; detach only in temporal module',batching='separate',activation_checkpointing=True),
            paths=dict(statistics=str(self.source)),assets={str(self.source):protocol.sha256_file(self.source)},
            data_snapshots={str(self.source):dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)})
        self.a=pipeline.configure(pipeline.parser().parse_args([]));self.a.output=self.root/'study'

    def reports(self,phase='full'):
        steps=self.plan['training']['smoke_steps' if phase=='smoke' else 'steps']
        return {c:dict(arm,successful_updates=steps,optimizer_attempts=steps,optimizer_skips=0,
            frames_per_update=1024,input_frames_seen=steps*1024,source_checkpoint_sha256=self.plan['source']['checkpoint_sha256'],
            initial_model_sha256='a'*64,input_tensors_sha256=('b' if c in protocol.LONG_PAIR else 'c')*64,
            schedule_sha256=('d' if c in protocol.LONG_PAIR else 'e')*64) for c,arm in protocol.ARMS.items()}

    def test_all_three_arms_share1024_windows_and_validate_without_torch(self):
        protocol.verify_plan_files(self.plan)
        self.assertEqual([2*a['sequence_length']*a['gradient_accumulation'] for a in protocol.ARMS.values()],[1024]*3)
        report=protocol.compare_training(self.reports(),self.plan,'full')
        self.assertEqual(report['input_frames_per_arm'],640000)
        self.assertEqual(report['successful_updates_per_arm'],625)
        self.assertIn('different clip sampling',report['short_control_scope'])

    def test_wrong_split_or_execution_recipe_is_rejected(self):
        for field,value in [('frames_per_update',64),('scaler_init_scale',65536),('activation_checkpointing',False)]:
            plan=deepcopy(self.plan);plan['training'][field]=value
            with self.assertRaises(ValueError):protocol.validate_plan(plan)
        plan=deepcopy(self.plan);plan['split']['train'].append('validation_leak')
        with self.assertRaises(ValueError):protocol.validate_plan(plan)

    def test_primary_pair_rejects_input_schedule_budget_and_initialization_drift(self):
        for key,value in [('input_tensors_sha256','f'*64),('schedule_sha256','f'*64),('input_frames_seen',639999),
                          ('optimizer_attempts',626),('optimizer_skips',1),('initial_model_sha256','f'*64)]:
            reports=self.reports();reports[protocol.LONG_PAIR[0]][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):protocol.compare_training(reports,self.plan,'full')
        # The short control intentionally has a different random/reset schedule.
        protocol.compare_training(self.reports(),self.plan,'full')

    def artifact(self,path,phase,condition):
        path.mkdir(parents=True)
        (path/'checkpoint.pt').write_bytes(b'fixture trained weights')
        protocol.save(path/'training_summary.json',self.reports(phase)[condition])
        (path/'train.jsonl').write_text('{}\n')
        protocol.save(path/'manifest.json',dict(study=protocol.STUDY,version=1,phase=phase,condition=condition,
            plan_sha256=protocol.sha256_file(self.a.output/'plan.json'),files={n:protocol.sha256_file(path/n)
                for n in ('checkpoint.pt','training_summary.json','train.jsonl')}))
        (path/'_SUCCESS').write_text('verified\n')

    def test_dispatch_parallelizes_three_conditions_and_reuses_hash_bound_successes(self):
        protocol.save(self.a.output/'plan.json',self.plan)
        seen=[]
        def fake_parallel(jobs,gpus,**kwargs):
            self.assertEqual(len(gpus),3)
            for job in jobs:
                seen.append(job['condition']);self.artifact(job['run'],'full',job['condition'])
                kwargs['on_complete'](job['condition'],dict(artifact=str(job['run']),phase='full',
                    condition=job['condition'],status='complete'))
        with patch.object(pipeline,'run_parallel',side_effect=fake_parallel):
            pipeline.dispatch(self.a,self.plan,'full',None)
        self.assertEqual(set(seen),set(protocol.ARMS))
        self.assertTrue((self.a.output/'full/_SUCCESS').is_file())
        with patch.object(pipeline,'run_parallel',side_effect=AssertionError('completed training rerun')):
            pipeline.dispatch(self.a,self.plan,'full',None)
        checkpoint=next((self.a.output/'full').glob('*/attempt-*/checkpoint.pt'))
        checkpoint.write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError,'Changed long-sequence artifact'):
            pipeline.dispatch(self.a,self.plan,'full',None)

    def test_smoke_only_stops_before_full_and_semantic(self):
        self.a.smoke_only=True;phases=[]
        with patch.object(pipeline.subprocess,'run'),patch.object(pipeline,'dispatch',side_effect=lambda _a,_p,p,_l:phases.append(p)),\
             patch.object(pipeline,'_run',side_effect=AssertionError('Semantic should not start')):
            self.assertEqual(pipeline.execute(self.a,self.plan),0)
        self.assertEqual(phases,['smoke'])
        self.assertFalse((self.a.output/'_SUCCESS').exists())

    def test_pipeline_requires_full_training_then_semantic_reset_completion(self):
        phases=[]
        def fake_dispatch(_a,_plan,phase,_lock):
            phases.append(phase);protocol.save(self.a.output/phase/'summary.json',dict(results={}))
        def fake_semantic(command):
            phases.append(command[-1])
            if command[-1]=='--execute':
                protocol.save(self.a.output/'semantic/summary.json',dict(semantic={}))
                (self.a.output/'semantic/_SUCCESS').write_text('heads and reset verified')
        monitor=SimpleNamespace(terminate=lambda:None,wait=lambda **_kw:0)
        with patch.object(pipeline.subprocess,'run'),patch.object(pipeline.subprocess,'Popen',return_value=monitor),\
             patch.object(pipeline,'dispatch',side_effect=fake_dispatch),patch.object(pipeline,'_run',side_effect=fake_semantic):
            self.assertEqual(pipeline.execute(self.a,self.plan),0)
        self.assertEqual(phases,['smoke','full','--preflight','--execute'])
        self.assertTrue((self.a.output/'_SUCCESS').is_file())

    def test_failure_stops_before_training_and_never_leaves_parent_success(self):
        self.a.output.mkdir();protocol.save(self.a.output/'plan.json',self.plan);(self.a.output/'_SUCCESS').touch()
        with patch.object(pipeline.subprocess,'run',side_effect=RuntimeError('fixture preflight')) ,\
             patch.object(pipeline,'dispatch',side_effect=AssertionError('GPU started')):
            with self.assertRaisesRegex(RuntimeError,'fixture preflight'):pipeline.execute(self.a,self.plan)
        self.assertFalse((self.a.output/'_SUCCESS').exists())
        self.assertEqual(protocol.read(self.a.output/'status.json')['phase'],'failed')

    def test_unidentified_outputs_and_wrong_plan_are_preserved(self):
        self.a.output.mkdir();artifact=self.a.output/'keep.json';artifact.write_text('keep')
        with self.assertRaises(FileExistsError):pipeline.execute(self.a,self.plan)
        self.assertEqual(artifact.read_text(),'keep')

    def test_gpu_reservation_covers_training_and_semantic_cpu_phases(self):
        for index,name in enumerate(('train_long_sequence.py','run_long_sequence_semantic.py')):
            proc=self.root/'proc'/str(100+index);proc.mkdir(parents=True)
            (proc/'cmdline').write_bytes(b'python\0'+str(PROJECT/'tools'/name).encode()+b'\0--worker-result\0x.json\0')
            (proc/'environ').write_bytes(f'CUDA_VISIBLE_DEVICES={index}\0'.encode())
        self.assertEqual(semantic_worker_gpus(self.root/'proc'),{'0','1'})

    def test_progress_reports_current_phase_eta_without_inventing_semantic_total(self):
        status=self.root/'worker.json';protocol.save(status,dict(phase='training',remaining_seconds=3600))
        condition=next(iter(protocol.ARMS));protocol.save(self.a.output/'status.json',dict(phase='full',worker_statuses={condition:str(status)}))
        lines,done=pipeline.snapshot(self.a.output,now=0)
        self.assertFalse(done);self.assertTrue(any('JST' in l for l in lines))
        self.assertTrue(any('全体終了時刻は未確定' in l for l in lines))
        protocol.save(self.a.output/'status.json',dict(phase='semantic'))
        lines,done=pipeline.snapshot(self.a.output,now=0)
        self.assertFalse(done);self.assertTrue(any('Semantic完了 0/6' in l for l in lines))

    def test_dry_cli_and_semantic_command_use_new_budget_and_roots(self):
        self.assertEqual(pipeline.main(['--plan']),0)
        command=pipeline.semantic_command(self.a,'execute')
        self.assertEqual(command[command.index('--steps')+1],'625')
        self.assertEqual(command[command.index('--stage1-root')+1],str(self.a.output/'full'))
        for args in (['--tag','../unsafe'],['--steps','1'],['--interval','61']):
            with self.assertRaises(ValueError):pipeline.configure(pipeline.parser().parse_args(args))


if __name__=='__main__':unittest.main()
