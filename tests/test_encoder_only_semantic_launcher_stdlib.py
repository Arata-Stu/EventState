"""Exercise z-only routing, comparison provenance and restart safeguards without Torch."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from event_state.dense.protocol import digest
from tools import run_encoder_only_semantic as suite


class EncoderOnlyLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output, self.scratch = self.root / "output", self.root / "scratch"
        self.flags = ["--output", str(self.output), "--scratch", str(self.scratch),
                      "--data", str(self.root / "data"), "--gpus", "2,0"]
        self.args = suite.parser().parse_args(self.flags)
        self.args.project_root = suite.ROOT
        self.references = suite.reference_rows()
        self.checkpoints = {f"{ds}_{condition}": dict(checkpoint=str(suite.checkpoint_path(self.args, ds, condition)),
            backbone_sha256=f"{ds}-{condition}", seed=0, global_step=99999)
            for ds, condition in suite.requested_jobs(self.args)}

    def write(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data) if isinstance(data, bytes) else path.write_text(json.dumps(data))
        return path

    def config(self, dataset, condition):
        common = suite.load_common(dataset)
        stats = dict(protocol_sha256=digest(common), sequences=common['splits']['train'],
                     normalize_mean=[.1,.2,.3], normalize_std=[1.,1.,1.])
        temporal = dict(type="convlstm" if condition == "E1_convlstm" else
            "four_stage_lstm" if condition == "E1_b12_skip" else "lstm",
            input_dim=384, hidden_dim=384, output_dim=384, num_layers=1)
        if condition == "E1_b12_skip":
            temporal.update(after_blocks=[12], residual_skip=True)
        return dict(seed=0, dataset=dict(name=dataset, train_sequences=common['splits']['train'],
            normalization_provenance=stats, representation=dict(normalize_mean=[.1,.2,.3], normalize_std=[1.,1.,1.])),
            training=dict(max_steps=99999, validation_enabled=False), model=dict(temporal=temporal),
            loss=dict(h_distill=dict(enabled=True, cosine_weight=1., mse_weight=1.),
                z_objective=dict(type="direct_dino" if condition == "E2" else "none", weight=1. if condition == "E2" else 0.)))

    def head_config(self, dataset, feature):
        dsec = dataset == "dsec"
        manifest = suite.ROOT / "tools/manifests" / ("dsec_semantic_split.yaml" if dsec else "m3ed_semantic_common_v1.yaml")
        config = dict(seed=0, feature=feature, split_manifest=str(manifest), num_classes=11,
            in_channels=384, head_type="linear", loss="ce", precision="fp16", batch_size=8,
            learning_rate=2e-4, weight_decay=.05, horizontal_flip_probability=.5, ignore_index=255,
            label_size=[440 if dsec else 352, 640])
        if dsec:
            split = suite._split(manifest)
            config.update(protocol="official-final", training_sequences=split['train'] + split['val'],
                          activity_active_weight=1., activity_inactive_weight=1., selected_development_epoch=1, epochs=2)
        else:
            split = suite.load_common("m3ed")['splits']
            config.update(epochs=50, validate_every=5, evaluation_role="validation",
                          training_sequences=split['train'], validation_sequences=split['val'])
        return config

    def make_attempt(self, dataset, condition, *, attempt="run-fixture", score=.51, output=None):
        output = output or self.output / f"{dataset}_{condition}" / attempt
        checkpoint = self.checkpoints[f"{dataset}_{condition}"]
        head = output / ("final/last.pt" if dataset == "dsec" else "z/best.pt")
        self.write(head, f"{dataset}-{condition}-{attempt}".encode())
        config = dict(self.head_config(dataset, "z"), encoder_only=True, readout="encoder_only_z",
                      backbone_sha256=checkpoint["backbone_sha256"])
        self.write(head.parent / "config.json", config)
        activity = deepcopy(self.references[dataset, "E1"])
        activity.update(activity_manifest={"manifest_sha256": activity.pop("manifest_sha256")},
                        condition_label=suite.label(condition), head_sha256=suite.sha256_file(head))
        for group in activity['groups'].values():
            group['metrics']['mIoU'] = score
        report = dict(feature="z", role="test" if dataset == "dsec" else "validation", mIoU=score,
                      encoder_only=True, readout="encoder_only_z", backbone_sha256=checkpoint["backbone_sha256"],
                      activity_evaluation=activity)
        self.write(output / ("activity_test.json" if dataset == "dsec" else "z/activity_groups.json"), report)
        self.write(output / "_SUCCESS", b"complete")
        if dataset == "dsec":
            path = output / "development/metrics.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"epoch":0,"val/mIoU":.4}) + "\n" + json.dumps({"epoch":1,"val/mIoU":.5}) + "\n")
        return suite.verified_result(self.args, dataset, condition, checkpoint, self.references[dataset,"E1"], attempt)

    def controls(self):
        baseline, retained = {}, {}
        for ds in suite.DATASETS:
            dummy = self.root / ds / "control.pt"
            self.write(dummy, b"head")
            self.write(dummy.parent / "config.json", self.head_config(ds, "z"))
            recipe, _ = suite.head_recipe(ds, "z", dummy)
            baseline[ds] = dict(dataset=ds, condition="E0", head_recipe=recipe, mIoU=dict.fromkeys(suite.GROUPS,.50))
            for condition in suite.CONDITIONS:
                retained[f"{ds}_{condition}"] = dict(dataset=ds, condition=condition,
                    head_recipe=recipe, mIoU=dict.fromkeys(suite.GROUPS,.52),
                    backbone_match_verified=False, provenance="archived_head_only")
        return baseline, retained

    def test_default_dry_plan_lists_exactly_eight_and_does_not_import_torch_or_write(self):
        before = "torch" in sys.modules
        with redirect_stdout(io.StringIO()) as stream, patch.object(suite, "checked_checkpoints", side_effect=AssertionError):
            suite.main(self.flags)
        text = stream.getvalue()
        self.assertEqual(text.count("| existing Stage 1:"), 8)
        self.assertIn("zero Stage 1 training", text)
        self.assertIn("stage1_temporal_full_20261115/dsec_E1_convlstm_w1", text)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.scratch.exists())
        self.assertEqual(before, "torch" in sys.modules)

    def test_scope_validation_and_status_are_read_only(self):
        for flags in (["--conditions","E1","E1"], ["--datasets","dsec","dsec"], ["--gpus","0,0"],
                      ["--conditions","E1_b3_skip"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                suite.main(flags)
        with redirect_stdout(io.StringIO()) as out, patch.object(suite,"checked_checkpoints",side_effect=AssertionError):
            suite.main([*self.flags,"--status"])
        self.assertIn("0/8", out.getvalue())
        self.assertFalse(self.output.exists())

    def test_checkpoint_recipe_accepts_only_four_matching_final_stage_models(self):
        with patch.object(suite, "audit_common") as audit:
            for ds in suite.DATASETS:
                for condition in suite.CONDITIONS:
                    config = self.config(ds,condition)
                    suite.validate_checkpoint(config,ds,condition,99999)
                    for path,value in ((('seed',),1), (('training','max_steps'),100000),
                        (('model','temporal','hidden_dim'),256), (('dataset','activity_mask'),True),
                        (('loss','z_objective','weight'),.4), (('loss','h_distill','enabled'),False)):
                        bad=deepcopy(config); target=bad
                        for key in path[:-1]: target=target[key]
                        target[path[-1]]=value
                        with self.subTest(ds=ds,condition=condition,path=path), self.assertRaises(ValueError):
                            suite.validate_checkpoint(bad,ds,condition,99999)
                    with self.assertRaises(ValueError): suite.validate_checkpoint(config,ds,condition,99998)
            self.assertEqual(audit.call_count, 8)
        config=self.config('dsec','E1_b12_skip');config['model']['temporal']['after_blocks']=[3,6,9,12]
        with self.assertRaises(ValueError): suite.validate_checkpoint(config,'dsec','E1_b12_skip',99999)
        config=self.config('dsec','E1');config['dataset']['train_sequences']=['wrong']
        with self.assertRaisesRegex(ValueError,'common train'): suite.validate_checkpoint(config,'dsec','E1',99999)

    def test_support_checks_samples_targets_activity_and_class_support(self):
        reference = self.references['dsec','E1']
        activity = deepcopy(reference)
        activity['activity_manifest']={'manifest_sha256':activity.pop('manifest_sha256')}
        suite.support_checked(activity,reference)
        for key in suite.HASHES:
            bad=deepcopy(activity);bad[key]='changed'
            with self.subTest(key=key), self.assertRaises(ValueError): suite.support_checked(bad,reference)
        bad=deepcopy(activity);bad['groups']['p00_20']['valid_pixels']+=1
        with self.assertRaisesRegex(ValueError,'support'): suite.support_checked(bad,reference)
        bad=deepcopy(activity);bad['groups']['all']['metrics']['mIoU']=float('nan')
        with self.assertRaisesRegex(ValueError,'mIoU'): suite.support_checked(bad,reference)

    def test_verified_result_requires_encoder_only_metadata_and_dev_selection(self):
        for ds in suite.DATASETS:
            row=self.make_attempt(ds,'E1')
            self.assertEqual(row['readout'],'encoder_only_z')
            report=Path(row['report']);original=suite.read(report)
            for key,value in (('encoder_only',False),('readout','continuous_z'),('backbone_sha256','other'),('feature','h')):
                self.write(report,dict(original,**{key:value}))
                with self.subTest(ds=ds,key=key), self.assertRaises(ValueError):
                    suite.verified_result(self.args,ds,'E1',self.checkpoints[f'{ds}_E1'],self.references[ds,'E1'],row['attempt'])
            self.write(report,original)
        head=self.output/'dsec_E1/run-fixture/final/config.json'
        cfg=suite.read(head);cfg.update(selected_development_epoch=0,epochs=1);self.write(head,cfg)
        with self.assertRaisesRegex(ValueError,'development mIoU'):
            suite.verified_result(self.args,'dsec','E1',self.checkpoints['dsec_E1'],self.references['dsec','E1'],'run-fixture')

    def test_control_does_not_falsely_claim_backbone_proof_when_old_cache_is_gone(self):
        ds,condition='dsec','E1'
        report_path=self.root/'old/activity.json';head=self.root/'old/final/last.pt'
        self.write(head,b'old verified head')
        cfg=self.head_config(ds,'h');cfg['feature_cache_dir']=str(self.root/'deleted-cache')
        self.write(head.parent/'config.json',cfg)
        ref=deepcopy(self.references[ds,'E1']);ref['head_sha256']=suite.sha256_file(head)
        activity=deepcopy(ref);activity['activity_manifest']={'manifest_sha256':activity.pop('manifest_sha256')}
        self.write(report_path,dict(feature='h',role='test',activity_evaluation=activity))
        with patch.object(suite,'reference_rows',return_value={(ds,'E1'):ref}), \
             patch.object(suite,'control_paths',return_value=(report_path,head,{})):
            control=suite.load_control(ds,condition,self.checkpoints['dsec_E1'])
            self.assertEqual(control['provenance'],'archived_head_only')
            self.assertFalse(control['backbone_match_verified'])
            cfg['backbone_sha256']='wrong';self.write(head.parent/'config.json',cfg)
            with self.assertRaisesRegex(ValueError,'another Stage 1'):
                suite.load_control(ds,condition,self.checkpoints['dsec_E1'])

    def test_preflight_routes_z_and_never_starts_queue_or_creates_output(self):
        controls=self.controls()
        with patch.dict(os.environ), redirect_stdout(io.StringIO()), \
             patch.object(suite,'checked_checkpoints',return_value=self.checkpoints), \
             patch.object(suite,'load_controls',return_value=controls), \
             patch.object(suite,'build_semantic_job') as build, \
             patch.object(suite.subprocess,'run') as run, patch.object(suite,'run_parallel') as queue:
            suite.main([*self.flags,'--preflight'])
        self.assertEqual(build.call_count,4);self.assertEqual(run.call_count,4)
        for call in build.call_args_list:
            self.assertEqual(call.kwargs['feature'],'z');self.assertTrue(call.kwargs['encoder_only'])
        for call in run.call_args_list:
            self.assertIn('--encoder-only',call.args[0]);self.assertIn('--preflight',call.args[0])
        queue.assert_not_called();self.assertFalse(self.output.exists());self.assertFalse(self.scratch.exists())

    def test_worker_rechecks_parent_paths_checkpoint_and_controls(self):
        baseline,retained=self.controls()
        paths={k:str(getattr(self.args,k)) for k in suite.PATH_ARGS if k not in ('output','scratch')}
        saved=dict(study='encoder_only_semantic',readout='encoder_only_z',paths=paths,
                   checkpoints=self.checkpoints,controls={'E0':baseline,'h':retained})
        suite.save(self.output/'inputs.json',saved)
        with patch.object(suite,'load_control',side_effect=[baseline['dsec'],retained['dsec_E1']]):
            suite.verify_worker_inputs(self.args,'dsec','E1',self.checkpoints['dsec_E1'])
        changed=deepcopy(retained['dsec_E1']);changed['head_sha256']='changed'
        with patch.object(suite,'load_control',side_effect=[baseline['dsec'],changed]), \
             self.assertRaisesRegex(ValueError,'changed since parent'):
            suite.verify_worker_inputs(self.args,'dsec','E1',self.checkpoints['dsec_E1'])
        saved['checkpoints']['dsec_E1']=dict(self.checkpoints['dsec_E1'],backbone_sha256='other')
        suite.save(self.output/'inputs.json',saved)
        with self.assertRaisesRegex(ValueError,'changed since parent'):
            suite.verify_worker_inputs(self.args,'dsec','E1',dict(self.checkpoints['dsec_E1'],backbone_sha256='original'))

    def test_partial_completion_resume_reverifies_outputs_and_requires_workers_to_finish(self):
        controls=self.controls();submitted=[]
        def schedule(jobs,gpus,*,worker_command,on_complete,**kwargs):
            self.assertEqual(gpus,('2','0'))
            self.assertTrue(kwargs['state_dir'].name.startswith('dispatch-'))
            for job in jobs:
                self.assertEqual(job['kind'],'semantic')
                cmd=worker_command(job,self.root/'status',self.root/'result')
                self.assertIn('--worker-cache-bytes',cmd)
                self.assertNotIn('train.py',cmd)
                self.assertFalse((self.output/'_SUCCESS').exists())
                row=self.make_attempt(job['dataset'],job['condition'])
                suite.save(self.output/job['name']/'verified.json',row)
                submitted.append(job['name']);on_complete(job['name'],row)
                self.assertFalse((self.output/'_SUCCESS').exists())
                if len(submitted)==2: raise RuntimeError('fixture interruption')
        with patch.dict(os.environ), redirect_stdout(io.StringIO()), \
             patch.object(suite,'checked_checkpoints',return_value=self.checkpoints), \
             patch.object(suite,'load_controls',return_value=controls), \
             patch.object(suite,'estimate_bytes',return_value=100), \
             patch.object(suite,'run_parallel',side_effect=schedule) as queue:
            with self.assertRaisesRegex(RuntimeError,'fixture interruption'): suite.main([*self.flags,'--execute'])
            self.assertFalse((self.output/'_SUCCESS').exists())
            self.assertEqual(len(suite.read(self.output/'summary.json')['encoder_only_z']),2)
            suite.main([*self.flags,'--execute'])
            self.assertTrue((self.output/'_SUCCESS').is_file())
            self.assertEqual(len(set(submitted)),8);self.assertEqual(len(submitted),8)
            summary=suite.read(self.output/'summary.json')
            self.assertEqual(len(summary['comparisons']),8)
            for comparison in summary['comparisons'].values():
                self.assertAlmostEqual(comparison['delta_from_E0_z_pp']['all'],1.)
                self.assertAlmostEqual(comparison['delta_from_own_h_pp']['all'],-1.)
                self.assertFalse(comparison['own_h_backbone_match_verified'])
            suite.main([*self.flags,'--execute']);self.assertEqual(queue.call_count,2)
            controls[0]['dsec']['head_changed']=True
            with self.assertRaisesRegex(ValueError,'Different inputs'): suite.main([*self.flags,'--execute'])
            self.assertEqual(queue.call_count,2)

    def test_successful_worker_cleans_only_its_owned_cache_and_logs_wall_time(self):
        self.args.worker_cache_bytes=100
        self.args.worker_status=self.root/'worker.status.json'
        unrelated=self.write(self.scratch/'existing-cache/keep.bin',b'keep')
        def build(settings,*,checkpoint,name,label,feature,encoder_only):
            self.assertTrue(encoder_only);self.assertEqual(feature,'z')
            return dict(output=str(settings.output/name),cache=str(settings.scratch/name))
        def fit(settings,job,status_callback):
            cache=Path(job['cache']);self.write(cache/'frames.bin',b'owned')
            self.make_attempt('dsec','E1',attempt=Path(job['output']).name,output=Path(job['output']))
            status_callback(dict(phase='fitting',remaining_cache_bytes=0))
        with patch.object(suite,'build_semantic_job',side_effect=build),patch.object(suite,'run_semantic_job',side_effect=fit), \
             redirect_stdout(io.StringIO()):
            row=suite.run_probe(self.args,'dsec','E1',self.checkpoints['dsec_E1'],self.references['dsec','E1'],9)
        self.assertTrue(unrelated.is_file());self.assertFalse(Path(row['cache']).exists())
        status=suite.read(self.args.worker_status)
        self.assertEqual(status['phase'],'completed');self.assertIn('started_at',status);self.assertIn('pid',status)
        self.assertGreaterEqual(row['wall_seconds'],0)

    def test_failed_worker_preserves_cache_and_never_writes_verified_receipt(self):
        self.args.worker_cache_bytes=100;self.args.worker_status=self.root/'status.json'
        created=[]
        def build(settings,*,checkpoint,name,label,feature,encoder_only):
            return dict(output=str(settings.output/name),cache=str(settings.scratch/name))
        def fail(settings,job,status_callback):
            created.append(self.write(Path(job['cache'])/'partial.bin',b'inspect this failed cache'))
            raise RuntimeError('fixture extraction failed')
        with patch.object(suite,'build_semantic_job',side_effect=build),patch.object(suite,'run_semantic_job',side_effect=fail), \
             self.assertRaisesRegex(RuntimeError,'extraction failed'):
            suite.run_probe(self.args,'dsec','E1',self.checkpoints['dsec_E1'],self.references['dsec','E1'],9)
        self.assertTrue(created[0].is_file())
        self.assertFalse((self.output/'dsec_E1/verified.json').exists())

    def test_worker_never_deletes_a_cache_symlink(self):
        self.args.worker_cache_bytes=100;self.args.worker_status=self.root/'status.json'
        outside=self.root/'outside';kept=self.write(outside/'keep.bin',b'not owned')
        def build(settings,*,checkpoint,name,label,feature,encoder_only):
            return dict(output=str(settings.output/name),cache=str(settings.scratch/name))
        def fit(settings,job,status_callback):
            Path(job['cache']).symlink_to(outside,target_is_directory=True)
            self.make_attempt('dsec','E1',attempt=Path(job['output']).name,output=Path(job['output']))
        with patch.object(suite,'build_semantic_job',side_effect=build),patch.object(suite,'run_semantic_job',side_effect=fit), \
             self.assertRaisesRegex(ValueError,'Cache ownership'):
            suite.run_probe(self.args,'dsec','E1',self.checkpoints['dsec_E1'],self.references['dsec','E1'],9)
        self.assertTrue(kept.is_file())


if __name__ == '__main__':
    unittest.main()
