"""Sequence-study protocol and alias guards without Torch, Hydra, or server data."""
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.test_memory_ablation_stage1_stdlib import source_config, warm
from tools import run_sequence_length_stage1 as suite
from tools import sequence_length_conditions as c


def current_config(condition, *, stage='full'):
    source=source_config()
    current=copy.deepcopy(source)
    arm=c.ARMS[condition]
    current['dataset']['sequence_length']=arm['sequence_length']
    current['model']['temporal']['detach_state_every']=arm['detach_state_every']
    current['training'].update(max_steps=99 if stage=='smoke' else 10000,initialize_from='step_00099999.pt',
        initialize_sha256='a'*64,sequence_length_study=condition,batch_size=2*arm['branch_batch_size'],
        observation_mask=c.mask_recipe(condition))
    current['training']['sampling'].update(random_batch_size=arm['branch_batch_size'],stream_batch_size=arm['branch_batch_size'])
    current['loss'].update(c.loss_recipe(condition,stage=stage))
    return current


class SequenceLengthTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name).resolve()
        self.args=suite.parser().parse_args(['--stage','full','--output-root',str(self.root/'new'),
            '--source-root',str(self.root/'source'),'--baseline-stage1-root',str(self.root/'old-full'),
            '--baseline-smoke-root',str(self.root/'old-smoke'),'--data-root',str(self.root/'data'),
            '--statistics-dir',str(self.root/'statistics'),'--teacher-checkpoint',str(self.root/'teacher.pt')])

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(value) if isinstance(value,bytes) else path.write_text(json.dumps(value))
        return path

    def baseline_fixture(self):
        job=suite.plan(self.args)[0]
        oldargs=suite._memory_args(self.args);oldargs.output_root=self.args.baseline_stage1_root
        old=suite.memory.plan(oldargs)[0]
        initial=self.write(Path(job['initial_checkpoint']),b'original 99999 weights')
        digest=suite.sha256_file(initial)
        job['initial_checkpoint_sha256']=old['initial_checkpoint_sha256']=digest
        path=self.write(Path(old['checkpoint']),b'completed T16 model')
        receipt=dict(condition='E1_b12_skip_mem_base',dataset='m3ed',global_step=job['steps'],
            checkpoint=str(path),checkpoint_sha256=suite.sha256_file(path),initial_checkpoint_sha256=digest)
        self.write(self.args.baseline_stage1_root/'plan.json',[old])
        self.write(path.parent.parent/'verified.json',receipt)
        self.write(self.args.baseline_stage1_root/'_SUCCESS',b'complete')
        return job,old,receipt

    def test_three_plans_keep64frames_and_only_declared_differences(self):
        jobs=suite.plan(self.args)
        self.assertEqual([j['condition'] for j in jobs],list(c.CONDITIONS))
        for job in jobs:
            arm=c.ARMS[job['condition']]
            self.assertEqual(job['planned_frames'],640000)
            self.assertEqual(job['effective_clips']*job['sequence_length'],64)
            self.assertEqual(job['steps'],10000)
            self.assertFalse(job['mask_recipe']['enabled']);self.assertEqual(job['loss_recipe']['cross_weight'],0)
            self.assertIn('++training.sequence_length_study='+job['condition'],job['command'])
            self.assertEqual(job['detach_state_every'],arm['detach_state_every'])
            self.assertIsNone(job['reused_from'])
        self.assertFalse(self.args.output_root.exists())

    def test_dry_plan_imports_no_torch_and_uses_three_m3ed_arms(self):
        code="from tools.run_sequence_length_stage1 import main; import sys; main(['--stage','full']); assert 'torch' not in sys.modules"
        result=subprocess.run([sys.executable,'-S','-c',code],cwd=suite.ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.count('64 frames/update'),3)
        self.assertIn('UNVERIFIED',result.stdout)

    def test_explicit_marker_allows_only_three_clip_batch_detach_combinations(self):
        source=source_config()
        for condition in c.CONDITIONS:
            config=current_config(condition)
            warm.validate_initialization_config(config,source,99999)
            c.validate_checkpoint(config,'m3ed',condition,10000,initial_checkpoint_sha256='a'*64)
            # The validators cannot mutate the actual training configuration.
            self.assertEqual(config['dataset']['sequence_length'],c.ARMS[condition]['sequence_length'])
            for mutate in (lambda v:v['dataset'].update(sequence_length=64),
                lambda v:v['training']['sampling'].update(random_batch_size=3),
                lambda v:v['model']['temporal'].update(hidden_dim=768),
                lambda v:v['optimizer'].update(lr=.001),
                lambda v:v['loss'].update(cross_weight=4),
                lambda v:v['training']['observation_mask'].update(enabled=True)):
                bad=copy.deepcopy(config);mutate(bad)
                with self.subTest(condition=condition),self.assertRaises(ValueError):
                    warm.validate_initialization_config(bad,source,99999)
        config=current_config(c.CONDITIONS[1]);config['training'].pop('sequence_length_study')
        with self.assertRaises(ValueError):warm.validate_initialization_config(config,source,99999)
        config['training']['sequence_length_study']='arbitrary'
        with self.assertRaises(ValueError):warm.validate_initialization_config(config,source,99999)

    def test_signature_exception_does_not_hide_parameter_or_teacher_changes(self):
        config=current_config(c.CONDITIONS[1]);source=source_config()
        left={k:source[k] for k in ('model','teacher')};right={k:config[k] for k in ('model','teacher')}
        self.assertTrue(warm.initialization_signatures_match(left,right,config))
        self.assertEqual(right['model']['temporal']['detach_state_every'],16)
        for mutate in (lambda v:v['model']['temporal'].update(hidden_dim=768),
                       lambda v:v['teacher'].update(checkpoint='other.pt')):
            bad=copy.deepcopy(right);mutate(bad)
            self.assertFalse(warm.initialization_signatures_match(left,bad,config))
        config['training'].pop('sequence_length_study')
        self.assertFalse(warm.initialization_signatures_match(left,right,config))

    def test_checkpoint_recipe_rejects_budget_or_nonmatching_horizon(self):
        for condition in c.CONDITIONS:
            config=current_config(condition)
            job=dict(c.sequence_recipe(condition),planned_frames=640000,steps=10000)
            c.validate_checkpoint(config,'m3ed',condition,10000,source_plan=job)
            bad=copy.deepcopy(job);bad['planned_frames']=1280000
            with self.assertRaisesRegex(ValueError,'64-frame'):c.validate_checkpoint(config,'m3ed',condition,10000,source_plan=bad)
            with self.assertRaises(ValueError):c.validate_checkpoint(config,'dsec',condition,10000)
        config=current_config(c.CONDITIONS[1]);config['model']['temporal']['detach_state_every']=None
        with self.assertRaisesRegex(ValueError,'gradient horizon'):c.validate_checkpoint(config,'m3ed',c.CONDITIONS[1],10000)

    def test_actual_input_budget_includes_every_skipped_amp_attempt(self):
        job=suite.plan(self.args)[0]
        summary=dict(successful_updates=10000,world_size=1,optimizer_attempts=10000,optimizer_skips=0,input_frames_seen=640000)
        suite.verify_training_budget(job,summary)
        summary.update(optimizer_attempts=10001,optimizer_skips=1,input_frames_seen=640064)
        suite.verify_training_budget(job,summary)
        summary['input_frames_seen']=640000
        with self.assertRaisesRegex(ValueError,'64 input frames'):suite.verify_training_budget(job,summary)

    def test_missing_baseline_falls_back_but_partial_or_mismatch_fails_closed(self):
        job=suite.plan(self.args)[0]
        self.assertIsNone(suite.baseline_reuse(job,self.args))
        directory=self.args.baseline_stage1_root/'m3ed_E1_b12_skip_mem_base_w1'
        directory.mkdir(parents=True)
        with self.assertRaisesRegex(FileExistsError,'Incomplete baseline'):suite.baseline_reuse(job,self.args)
        self.assertFalse(self.args.output_root.exists())

    def test_valid_alias_has_hash_bound_proof_and_never_copies_weights(self):
        job,old,receipt=self.baseline_fixture();before=Path(old['checkpoint']).read_bytes()
        with patch.object(suite.memory,'verified_job',return_value=receipt),patch.object(suite,'_comparable_baseline'):
            proof=suite.baseline_reuse(job,self.args)
        job.update(checkpoint=proof['path'],reused_from=proof)
        c.verify_reuse_proof(job)
        config=current_config(c.CONDITIONS[0]);config['training'].pop('sequence_length_study')
        config['training']['initialize_sha256']=job['initial_checkpoint_sha256']
        c.validate_checkpoint(config,'m3ed',c.CONDITIONS[0],10000,source_plan=job,
                              initial_checkpoint_sha256=job['initial_checkpoint_sha256'])
        self.assertFalse(self.args.output_root.exists())
        self.assertEqual(Path(old['checkpoint']).read_bytes(),before)
        receipt['checkpoint_sha256']='changed';self.write(Path(proof['receipt']),receipt)
        with self.assertRaisesRegex(ValueError,'proof changed'):c.verify_reuse_proof(job)

    def test_existing_baseline_mismatch_does_not_silently_train_new_seq16(self):
        job,old,receipt=self.baseline_fixture()
        old['planned_frames']+=64
        self.write(self.args.baseline_stage1_root/'plan.json',[old])
        with self.assertRaisesRegex(ValueError,'different budget'):suite.baseline_reuse(job,self.args)
        self.assertFalse(self.args.output_root.exists())

    def test_checkpoint_alias_resolves_from_plan_and_retains_external_path(self):
        job,old,receipt=self.baseline_fixture()
        self.write(self.args.output_root/'plan.json',[dict(job,checkpoint=old['checkpoint'])])
        self.assertEqual(c.stage1_checkpoint(self.args.output_root,'m3ed',c.CONDITIONS[0]),Path(old['checkpoint']))
        with self.assertRaisesRegex(ValueError,'differs'):c.stage1_checkpoint(self.args.output_root,'m3ed',c.CONDITIONS[0],999)

    def test_partial_new_training_preserved_and_stale_success_cleared(self):
        jobs=suite.plan(self.args)
        self.args.output_root.mkdir();self.write(self.args.output_root/'plan.json',jobs)
        marker=self.write(self.args.output_root/'_SUCCESS',b'stale')
        partial=self.write(Path(jobs[0]['output_directory'])/'partial.pt',b'preserve this')
        with self.assertRaisesRegex(FileExistsError,'incomplete sequence'):
            suite.execute(self.args,jobs,('0',))
        self.assertFalse(marker.exists());self.assertEqual(partial.read_bytes(),b'preserve this')

    def test_alias_is_recorded_without_training_or_copy_and_resume_dispatches_only_missing(self):
        jobs=suite.plan(self.args)
        initial=self.write(Path(jobs[0]['initial_checkpoint']),b'original starting weights')
        digest=suite.sha256_file(initial)
        for job in jobs:job['initial_checkpoint_sha256']=digest
        external=self.write(self.root/'old-model/checkpoints/step_00010000.pt',b'old complete baseline')
        jobs[0].update(checkpoint=str(external),reused_from=dict(path=str(external)))
        self.args.output_root.mkdir();self.write(self.args.output_root/'plan.json',jobs)
        submitted=[]
        def reuse(job):
            path=Path(job['output_directory'])/'verified.json'
            if path.is_file():return suite.read(path)
            return dict(name=job['name'],checkpoint=job['checkpoint'],reused_from=job['reused_from']) if job['reused_from'] else None
        def queue(pending,gpus,*,worker_command,on_complete,**kwargs):
            self.assertTrue(all(not j['reused_from'] for j in pending))
            for job in pending:
                self.assertFalse((self.args.output_root/'_SUCCESS').exists())
                cmd=worker_command(job,self.root/'status.json',self.root/'result.json')
                self.assertIn('--parent-lock-fd',cmd)
                value=dict(name=job['name'],checkpoint=job['checkpoint'],reused_from=None)
                self.write(Path(job['output_directory'])/'verified.json',value)
                submitted.append(job['name']);on_complete(job['name'],value)
                if len(submitted)==1:raise RuntimeError('fixture interruption')
        with patch.object(suite,'reuse_completed',side_effect=reuse),patch.object(suite,'run_parallel',side_effect=queue) as dispatched,redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'fixture interruption'):suite.execute(self.args,jobs,('0','1','2'))
            self.assertFalse((self.args.output_root/'_SUCCESS').exists())
            suite.execute(self.args,jobs,('0','1','2'))
            self.assertTrue((self.args.output_root/'_SUCCESS').exists())
            suite.execute(self.args,jobs,('0','1','2'));self.assertEqual(dispatched.call_count,2)
        self.assertEqual(len(submitted),2);self.assertEqual(len(set(submitted)),2)
        self.assertEqual(external.read_bytes(),b'old complete baseline')
        self.assertFalse((Path(jobs[0]['output_directory'])/'checkpoints').exists())
        summary=suite.read(self.args.output_root/'summary.json')
        self.assertEqual(len(summary['results']),3)


if __name__=='__main__':unittest.main()
