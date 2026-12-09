"""Portable long-study checkpoint, readout and dispatch checks; no Torch."""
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

from tests.test_memory_ablation_stage1_stdlib import source_config
from tests import test_sequence_length_semantic_stdlib as sequence_tests
from tools import long_sequence_protocol as protocol
from tools import run_long_sequence_semantic as suite
from tools import run_memory_ablation_semantic as backend
from tools.sequence_memory_protocol import PROFILES, STREAM_POLICY


class LongSemanticTests(unittest.TestCase):
    head_config = sequence_tests.SequenceSemanticTests.head_config
    attempt = sequence_tests.SequenceSemanticTests.attempt

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.pipeline, self.output, self.scratch = self.root/"pipeline", self.root/"semantic", self.root/"scratch"
        self.flags = ["--output",str(self.output),"--scratch",str(self.scratch),
                      "--data",str(self.root/"data"),"--stage1-root",str(self.pipeline/"full")]
        self.a = suite.configure(suite.parser().parse_args(self.flags))
        self.source = self.write(self.root/"source.pt",b"shared initial T32")
        self.stats = self.write(self.root/"statistics.json",{})
        stat = self.stats.stat()
        self.plan = dict(study=protocol.STUDY,version=1,
            source=dict(condition=protocol.SOURCE,global_step=10000,checkpoint=str(self.source),
                        checkpoint_sha256=suite.sha256_file(self.source),config=source_config()),
            profiles=PROFILES,stream_policy=STREAM_POLICY,
            split=dict(train=list(protocol.TRAIN),validation=list(protocol.VALIDATION)),arms=protocol.ARMS,
            paths=dict(statistics=str(self.stats)),measurement=dict(seed=0,precision="fp16"),
            assets={str(self.source):suite.sha256_file(self.source),str(self.stats):suite.sha256_file(self.stats)},
            data_snapshots={str(self.stats):dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)},
            training=dict(steps=625,smoke_steps=3,frames_per_update=1024,seed=0,precision="fp16",
                scaler_init_scale=128.,scaler_growth_interval=1000000000,warmup_fraction=.01,
                encoder_execution="whole clip; detach only in temporal module",batching="separate",activation_checkpointing=True))
        self.plan_path = self.write(self.pipeline/"plan.json",self.plan)
        self.reports, self.metadata, self.rows = {}, {}, {}
        for condition,arm in protocol.ARMS.items():
            artifact = self.pipeline/"full"/condition/"attempt-fixture"
            checkpoint = self.write(artifact/"checkpoint.pt",condition.encode())
            report = dict(arm,successful_updates=625,optimizer_attempts=625,optimizer_skips=0,
                input_frames_seen=640000,frames_per_update=1024,
                source_checkpoint_sha256=self.plan["source"]["checkpoint_sha256"],
                input_tensors_sha256="c"*64,schedule_sha256="d"*64,initial_model_sha256="f"*64)
            self.reports[condition] = report
            self.write(artifact/"training_summary.json",report)
            self.write(artifact/"train.jsonl",b"{}\n")
            self.write(artifact/"manifest.json",dict(study=protocol.STUDY,version=1,phase="full",condition=condition,
                plan_sha256=suite.sha256_file(self.plan_path),files={name:suite.sha256_file(artifact/name)
                    for name in ("checkpoint.pt","training_summary.json","train.jsonl")}))
            self.write(artifact/"_SUCCESS",b"verified")
            self.rows[condition] = dict(artifact=str(artifact),phase="full",condition=condition,status="complete")
            self.metadata[str(checkpoint)] = SimpleNamespace(config=self.config(condition),global_step=625)
        self.summary = dict(study=protocol.STUDY,phase="full",plan_sha256=suite.sha256_file(self.plan_path),
            results=self.rows,budget_comparison=protocol.compare_training(self.reports,self.plan,"full"))
        self.write(self.pipeline/"full/summary.json",self.summary)
        self.write(self.pipeline/"full/_SUCCESS",b"all three exact-budget arms complete")
        self.references = backend.reference_rows()
        self.snapshots = dict(m3ed={})

    def write(self,path,value):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(value) if isinstance(value,bytes) else path.write_text(json.dumps(value))
        return path

    def config(self,condition):
        config=source_config()
        arm=protocol.ARMS[condition]
        config["dataset"]["sequence_length"]=arm["sequence_length"]
        config["model"]["temporal"]["detach_state_every"]=arm["detach_state_every"]
        config["model"]["event_encoder"].update(pretrained_init=False,checkpoint=None)
        config["training"].update(long_sequence_study=condition,max_steps=625,batch_size=2,
            gradient_accumulation=arm["gradient_accumulation"],
            observation_mask=backend.conditions.mask_recipe(backend.CONDITIONS[0]))
        config["training"]["sampling"].update(batching="separate",random_batch_size=1,stream_batch_size=1)
        config["teacher"]["cache_features"]=True
        config["loss"].update(backend.conditions.loss_recipe(backend.CONDITIONS[0],stage="full"))
        return config

    def checked(self):
        with patch.object(suite,"checkpoint_metadata",side_effect=lambda path:self.metadata[str(path)]):
            return suite.checked_checkpoints(self.a)

    def test_dry_plan_and_status_are_read_only_and_torch_free(self):
        before="torch" in sys.modules
        with redirect_stdout(io.StringIO()) as out,patch.object(suite,"checked_checkpoints",side_effect=AssertionError):
            suite.main(self.flags);suite.main([*self.flags,"--status"])
        self.assertEqual(out.getvalue().count("| checkpoint:"),6)
        self.assertIn("0/6",out.getvalue())
        self.assertFalse(self.output.exists())
        self.assertEqual(before,"torch" in sys.modules)
        for invalid in (("--datasets","dsec"),("--conditions",suite.CONDITIONS[0],suite.CONDITIONS[0]),
                        ("--cross-weight","2"),("--gpus","0,0")):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):suite.main([*self.flags,*invalid])

    def test_completed_model_receipts_bind_all_three_exact_budgets_and_source(self):
        checked=self.checked()
        self.assertEqual(len(checked),3)
        for condition,arm in protocol.ARMS.items():
            row=checked["m3ed_"+condition]
            self.assertEqual(row["global_step"],625)
            self.assertEqual(row["training_metadata"]["planned_frames"],640000)
            self.assertEqual(row["training_metadata"]["gradient_accumulation"],arm["gradient_accumulation"])
            self.assertEqual(row["training_metadata"]["source_global_step"],10000)
        self.source.write_bytes(b"changed shared source")
        with self.assertRaisesRegex(ValueError,"source changed"):self.checked()

    def test_missing_full_marker_or_changed_checkpoint_is_rejected(self):
        marker=self.pipeline/"full/_SUCCESS"
        marker.unlink()
        with self.assertRaisesRegex(ValueError,"all three"):self.checked()
        marker.write_text("complete")
        Path(self.rows[suite.CONDITIONS[0]]["artifact"],"checkpoint.pt").write_text("different model")
        with self.assertRaisesRegex(ValueError,"Changed long-sequence artifact"):self.checked()

    def test_wrong_arm_and_completed_step_are_rejected(self):
        condition=suite.CONDITIONS[1]
        path=str(Path(self.rows[condition]["artifact"])/"checkpoint.pt")
        self.metadata[path].config["model"]["temporal"]["detach_state_every"]=None
        with self.assertRaisesRegex(ValueError,"differs"):self.checked()
        self.metadata[path].config=self.config(condition)
        self.metadata[path].global_step=624
        with self.assertRaisesRegex(ValueError,"differs"):self.checked()

    def test_budget_or_long_input_hash_drift_is_rejected_even_with_updated_artifact_sha(self):
        condition=suite.CONDITIONS[1]
        artifact=Path(self.rows[condition]["artifact"])
        report=self.reports[condition]
        for name,value in (("input_frames_seen",639999),("input_tensors_sha256","e"*64)):
            changed=dict(report,**{name:value})
            self.write(artifact/"training_summary.json",changed)
            manifest=suite.read(artifact/"manifest.json")
            manifest["files"]["training_summary.json"]=suite.sha256_file(artifact/"training_summary.json")
            self.write(artifact/"manifest.json",manifest)
            with self.subTest(name=name),self.assertRaises(ValueError):self.checked()

    def test_context_preserves_old_registry_and_same_head_reset_physical_placement(self):
        before=backend.label(backend.CONDITIONS[0],"h")
        self.checkpoints=self.checked()
        for condition in suite.CONDITIONS:
            result=self.attempt(self.a,condition,"h",self.checkpoints["m3ed_"+condition])
            self.assertEqual(result["history_condition"],"E1_b12_skip")
            backend.verify_saved(self.a,"m3ed",condition,"h",self.checkpoints["m3ed_"+condition])
        self.assertEqual(before,backend.label(backend.CONDITIONS[0],"h"))
        self.assertTrue(all(c not in backend.CONDITIONS for c in suite.CONDITIONS))

    def test_only_z_bypasses_temporal_and_workers_use_new_adapter(self):
        for feature in suite.FEATURES:
            command=backend.m3ed_command(self.a,"model.pt",self.scratch,self.output,suite.CONDITIONS[0],feature)
            self.assertEqual("--encoder-only" in command,feature=="z")
        job=dict(dataset="m3ed",condition=suite.CONDITIONS[2],feature="h",remaining_cache_bytes=123)
        command=suite.worker_command(self.a,job,self.root/"status",self.root/"result",7)
        self.assertIn(str(suite.ROOT/"tools/run_long_sequence_semantic.py"),command)
        self.assertIn(suite.CONDITIONS[2],command)
        self.assertEqual(command[command.index("--steps")+1],"625")

    def test_final_semantic_success_requires_all_six_heads_and_three_same_head_resets(self):
        self.checkpoints=self.checked()
        control=self.write(self.root/"E0/control.pt",b"e0")
        self.write(control.parent/"config.json",self.head_config("m3ed","z"))
        recipe,_=backend.head_recipe("m3ed","z",control)
        baseline=dict(m3ed=dict(dataset="m3ed",condition="E0",head_recipe=recipe,mIoU=dict.fromkeys(suite.GROUPS,.5)))
        fitted={}
        for condition in suite.CONDITIONS:
            for feature in suite.FEATURES:
                row=self.attempt(self.a,condition,feature,self.checkpoints["m3ed_"+condition])
                fitted[suite.job_key("m3ed",condition,feature)]=row
        suite.write_summary(self.a,baseline,fitted)
        self.assertFalse((self.output/"_SUCCESS").exists())
        with (self.output/".lock").open("a") as lock, \
             patch.object(backend,"load_baselines",return_value=baseline), \
             patch.object(suite,"checkpoint_metadata",side_effect=lambda path:self.metadata[str(path)]), \
             patch.object(suite,"run_parallel") as queue:
            suite.dispatch(self.a,("0","1","2"),self.checkpoints,baseline,self.snapshots,lock)
        queue.assert_not_called()
        self.assertTrue((self.output/"_SUCCESS").exists())
        summary=suite.read(self.output/"summary.json")
        self.assertEqual(len(summary["semantic"]),6)
        self.assertEqual(len(summary["comparisons"]),3)
        self.assertEqual(summary["primary_comparison"]["long_gradient"],suite.CONDITIONS[2])
        for row in summary["comparisons"].values():
            self.assertEqual(set(row["reset_h_mIoU"]),set(suite.GROUPS))
            self.assertAlmostEqual(row["history_gain_pp"]["p00_20"],1)

    def test_preflight_checks_six_heads_without_starting_gpu_workers(self):
        self.checkpoints=self.checked()
        with patch.dict(os.environ),redirect_stdout(io.StringIO()), \
             patch.object(suite,"checked_checkpoints",return_value=self.checkpoints), \
             patch.object(backend,"load_baselines",return_value={}), \
             patch.object(backend,"data_snapshot",return_value={}), \
             patch.object(backend.subprocess,"run") as run,patch.object(suite,"run_parallel") as queue:
            suite.main([*self.flags,"--preflight"])
        self.assertEqual(run.call_count,6)
        self.assertEqual(sum("--encoder-only" in call.args[0] for call in run.call_args_list),3)
        queue.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__=="__main__":unittest.main()
