"""Portable checks for study isolation, execution order and honest progress."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import memory_ablation_progress as progress
from tools import run_memory_ablation as pipeline
from tools.memory_ablation_conditions import CONDITIONS, loss_recipe, mask_recipe, validate_checkpoint
from tools.placement_gpu import PROJECT, semantic_worker_gpus


def checkpoint_config(condition):
    return dict(seed=0, dataset=dict(name="m3ed", sequence_length=16, activity_mask=False),
        model=dict(temporal=dict(type="four_stage_lstm", after_blocks=[12], residual_skip=True,
                                input_dim=384, hidden_dim=384, output_dim=384)),
        training=dict(max_steps=10000, initialize_from="/server/m3ed_E1_b12_skip_w1/checkpoints/step_00099999.pt",
            initialize_sha256="a"*64, observation_mask=mask_recipe(condition), gradient_accumulation=1,
            distributed_world_size=1, sampling=dict(mode="mixed", batching="joined", random_batch_size=2,
                                                  stream_batch_size=2, random_weight=1, stream_weight=1)),
        loss=dict(**{k:v for k,v in loss_recipe(condition).items() if k not in ("cosine_weight","mse_weight","activity_mask")},
                  h_distill=dict(enabled=True,cosine_weight=1,mse_weight=1),
                  z_objective=dict(type="none",weight=0)))


class ConditionsTests(unittest.TestCase):
    def test_all_four_arms_and_checkpoint_recipes_are_distinct_and_validated(self):
        with patch("event_state.dense.common_protocol.audit_common") as audit:
            for c in CONDITIONS:
                validate_checkpoint(checkpoint_config(c), "m3ed", c, 10000,
                                    initial_checkpoint_sha256="a"*64)
            self.assertEqual(audit.call_count, 4)
        self.assertEqual({(mask_recipe(c)["enabled"],loss_recipe(c)["cross_weight"]) for c in CONDITIONS},
                         {(False,0.),(True,0.),(False,4.),(True,4.)})

    def test_checkpoint_rejects_wrong_source_objective_arm_sampling_and_incomplete_steps(self):
        c=CONDITIONS[1]
        mutations = [lambda x:x["training"].update(initialize_sha256="b"*64),
            lambda x:x["training"]["observation_mask"].update(enabled=False),
            lambda x:x["loss"]["z_objective"].update(type="direct_dino",weight=1),
            lambda x:x["training"]["sampling"].update(batching="separate"),
            lambda x:x["loss"].update(cross_weight=4),
            lambda x:x["model"]["temporal"].update(after_blocks=[3,6,9,12])]
        for mutation in mutations:
            cfg=checkpoint_config(c);mutation(cfg)
            with self.assertRaises(ValueError):
                validate_checkpoint(cfg,"m3ed",c,10000,initial_checkpoint_sha256="a"*64)
        with self.assertRaises(ValueError):
            validate_checkpoint(checkpoint_config(c),"m3ed",c,9999)
        with self.assertRaises(ValueError):
            mask_recipe(c,min_prefix_windows=1)


class PipelineTests(unittest.TestCase):
    def test_defaults_and_commands_preserve_the_same_source_and_mask_loss_contract(self):
        a=pipeline.parser().parse_args([])
        cfg=pipeline.configuration(a)
        self.assertEqual(a.datasets,("m3ed",))
        self.assertEqual(a.steps,10000)
        smoke=pipeline.stage1_command(a,cfg,"smoke")
        full=pipeline.stage1_command(a,cfg,"full")
        self.assertEqual(smoke[smoke.index("--source-root")+1],full[full.index("--source-root")+1])
        for command in (smoke,full):
            self.assertIn("--mask-fraction",command)
            self.assertEqual(command[-1],"--execute")
        sem=pipeline.semantic_command(a,cfg)
        self.assertEqual(sem[sem.index("--steps")+1],"10000")

    def test_argument_validation_and_tag_isolation(self):
        for arguments in (("--tag","../escape"),("--steps","0"),("--datasets","m3ed","m3ed"),
                          ("--mask-fraction","nan"),("--datasets","dsec","--mask-suffix-windows","7")):
            with self.assertRaises(ValueError):
                pipeline.configuration(pipeline.parser().parse_args(arguments))
        first=pipeline.configuration(pipeline.parser().parse_args([]))
        second=pipeline.configuration(pipeline.parser().parse_args(["--tag","20261207_retry"]))
        for key in ("root","smoke_root","stage1_root","semantic_root","scratch"):
            self.assertNotEqual(first[key],second[key])
        self.assertEqual(first["source_root"],second["source_root"])

    def test_orchestrator_arguments_are_accepted_by_both_worker_launchers(self):
        from tools.run_memory_ablation_stage1 import parser as training_parser
        from tools.run_memory_ablation_semantic import parser as semantic_parser
        a=pipeline.parser().parse_args(["--datasets","m3ed","dsec","--tag","contract"])
        cfg=pipeline.configuration(a)
        for stage in ("smoke","full"):
            parsed=training_parser().parse_args(pipeline.stage1_command(a,cfg,stage)[3:])
            self.assertEqual(parsed.datasets,["m3ed","dsec"])
            self.assertEqual(parsed.patch_fraction,.25)
            self.assertTrue(parsed.execute)
        parsed=semantic_parser().parse_args(pipeline.semantic_command(a,cfg)[3:])
        self.assertEqual(parsed.datasets,["m3ed","dsec"])
        self.assertEqual(parsed.statistics,Path(cfg["statistics_dir"])/"m3ed_common.json")

    def test_pipeline_requires_all_stages_and_marks_success_only_after_semantic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"env/bin").mkdir(parents=True)
            (root/"env/bin/python").touch()
            with patch.object(pipeline,"ROOT",root):
                a=pipeline.parser().parse_args(["--execute"])
                cfg=pipeline.configuration(a)
                calls=[]
                def run(command, **kwargs):
                    calls.append(command)
                    if "pytest" in command:
                        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
                    if "--execute" in command:
                        key="--output-root" if "--stage" in command else "--output"
                        directory=Path(command[command.index(key)+1]);directory.mkdir(parents=True,exist_ok=True)
                        (directory/"_SUCCESS").touch()
                    self.assertFalse((Path(cfg["root"])/"_SUCCESS").exists())
                with patch.object(pipeline,"_run",side_effect=run),patch.object(pipeline.subprocess,"Popen") as monitor:
                    pipeline.execute(a,cfg)
                    monitor.return_value.terminate.assert_called_once()
                self.assertTrue((Path(cfg["root"])/"_SUCCESS").is_file())
                self.assertEqual(sum("--execute" in cmd for cmd in calls),3)
                self.assertEqual(sum("--preflight" in cmd for cmd in calls),2)
                self.assertIn("tests/test_observation_mask_server.py",calls[1])

    def test_failed_training_never_marks_pipeline_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"env/bin").mkdir(parents=True);(root/"env/bin/python").touch()
            with patch.object(pipeline,"ROOT",root):
                a=pipeline.parser().parse_args(["--execute"]);cfg=pipeline.configuration(a)
                def run(command, **kwargs):
                    if "--execute" in command:
                        raise RuntimeError("synthetic worker failure")
                with patch.object(pipeline,"_run",side_effect=run),patch.object(pipeline.subprocess,"Popen"):
                    with self.assertRaisesRegex(RuntimeError,"synthetic worker"):
                        pipeline.execute(a,cfg)
                self.assertFalse((Path(cfg["root"])/"_SUCCESS").exists())
                self.assertEqual(json.loads((Path(cfg["root"])/"status.json").read_text())["phase"],"failed")


class ProgressTests(unittest.TestCase):
    def test_absent_study_lists_every_phase_without_creating_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"memory_ablation_unstarted"
            lines,done=progress.snapshot(root,3,1_800_000_000)
            text="\n".join(lines)
            self.assertFalse(done);self.assertFalse(root.exists())
            self.assertEqual(sum(row.startswith(("  Stage 1 ","  Semantic ")) for row in lines),16)
            self.assertIn("0/4",lines[0]);self.assertIn("0/8",lines[0])
            self.assertIn("全体終了時刻は未確定",text)
            self.assertIn("参考所要時間",text)
            self.assertIn("履歴reset",text)

    def test_unverified_markers_are_not_reported_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"memory_ablation_invalid";root.mkdir()
            (root/"_SUCCESS").touch()
            self.assertFalse(progress.snapshot(root,3,1_800_000_000)[1])

    def test_completion_requires_smoke_full_and_both_readouts_with_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp);root=parent/"memory_ablation_verified";root.mkdir()
            for stage,target in (("smoke",99),("full",10000)):
                directory=parent/f"stage1_memory_ablation_{stage}_verified";directory.mkdir()
                for c in CONDITIONS:
                    job=directory/f"m3ed_{c}_w1";(job/"checkpoints").mkdir(parents=True)
                    (job/"checkpoints"/f"step_{target:08d}.pt").write_bytes(b"synthetic")
                    (job/"verified.json").write_text(json.dumps(dict(dataset="m3ed",condition=c,global_step=target)))
                (directory/"_SUCCESS").touch()
            semantic=parent/"stage2_memory_ablation_semantic_verified";semantic.mkdir()
            groups=("all","p00_20","p20_40","p40_60","p60_80","p80_100")
            for c in CONDITIONS:
                for feature in ("z","h"):
                    job=semantic/f"m3ed_{c}_{feature}";job.mkdir()
                    row=dict(dataset="m3ed",condition=c,feature=feature,mIoU={k:.4 for k in groups})
                    for artifact in ("head","report"):
                        path=job/artifact;path.touch();row[artifact]=str(path)
                    row.update(encoder_only=True) if feature=="z" else row.update(history=dict(state_policy="reset_each_window"))
                    if feature=="h":
                        path=job/"history.json";path.touch();row["history_path"]=str(path)
                    (job/"verified.json").write_text(json.dumps(row))
            (semantic/"_SUCCESS").touch()
            self.assertFalse(progress.snapshot(root,3,1_800_000_000)[1])
            (root/"_SUCCESS").touch()
            self.assertTrue(progress.snapshot(root,3,1_800_000_000)[1])
            summary={"semantic":{f"m3ed_{c}_{f}":json.loads((semantic/f"m3ed_{c}_{f}/verified.json").read_text())
                                  for c in CONDITIONS for f in ("z","h")}}
            (semantic/"summary.json").write_text(json.dumps(summary))
            (semantic/f"m3ed_{CONDITIONS[0]}_h/verified.json").unlink()
            self.assertFalse(progress.snapshot(root,3,1_800_000_000)[1])

    def test_new_workers_reserve_assigned_gpu_during_cpu_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc=Path(tmp)
            for i,script in enumerate(("run_memory_ablation_stage1.py","run_memory_ablation_semantic.py")):
                directory=proc/str(100+i);directory.mkdir()
                argv=[b"python",str(PROJECT/"tools"/script).encode(),b"--worker-result",b"output.json"]
                (directory/"cmdline").write_bytes(b"\0".join(argv)+b"\0")
                (directory/"environ").write_bytes(f"CUDA_VISIBLE_DEVICES={i}\0".encode())
            self.assertEqual(semantic_worker_gpus(proc),{"0","1"})


if __name__=="__main__":
    unittest.main()
