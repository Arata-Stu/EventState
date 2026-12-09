"""Portable paired-budget, publication and orchestration regression checks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import run_semantic_joint as runner
from tools import semantic_joint_protocol as protocol
from tools.placement_gpu import PROJECT, semantic_worker_gpus


class SemanticJointPortableTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def plan(self):
        return dict(study=protocol.STUDY, version=1,
            source=dict(condition=protocol.SOURCE, checkpoint="/weights.pt", head="/head.pt", head_config="/config.json"),
            split=dict(train=list(protocol.TRAIN), validation=list(protocol.VALIDATION)),
            training=dict(steps=1000,smoke_steps=3,sequence_length=32,random_batch_size=1,stream_batch_size=1,
                frames_per_update=64,seed=0,precision="bf16",encoder_lr=1e-5,head_lr=1e-4,
                weight_decay=.01,gradient_clip=1.), paths=dict(prepared_root="/data"),
            arms={p:dict(condition_id="E1_b12_skip_semft_"+p,label=protocol.label(p)) for p in protocol.POLICIES})

    def budget(self):
        return dict(successful_updates=3,optimizer_attempts=3,input_frames_seen=192,
            schedule_sha256="a"*64,input_tensors_sha256="e"*64,label_support_sha256="b"*64,
            initial_checkpoint_sha256="c"*64,initial_head_sha256="d"*64)

    def test_plan_and_launcher_are_read_only_without_torch(self):
        command = "from tools.run_semantic_joint import main; import sys; main([]); assert 'torch' not in sys.modules"
        r = subprocess.run([sys.executable,"-S","-c",command],cwd=runner.ROOT,capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn("1000 updates/arm",r.stdout)
        self.assertIn("64 windows/update",r.stdout)

    def test_budget_rejects_sample_loss_and_initialization_drift(self):
        for key,value in (("schedule_sha256","other"),("label_support_sha256","other"),
                          ("input_tensors_sha256","other"),
                          ("input_frames_seen",191),("optimizer_attempts",4),
                          ("initial_head_sha256","other")):
            a,b=self.budget(),self.budget(); b[key]=value
            with self.assertRaises(ValueError): protocol.compare_training(a,b,steps=3)
        self.assertEqual(protocol.compare_training(self.budget(),self.budget(),steps=3)["input_frames_seen"],192)

    def test_equal_but_skipped_updates_are_not_accepted(self):
        a=self.budget(); a["optimizer_attempts"]=4
        with self.assertRaisesRegex(ValueError,"no-skip"):
            protocol.compare_training(a,a,steps=3)

    def test_contract_rejects_holdout_sampling_or_wrong_budget(self):
        protocol.validate_plan(self.plan())
        for field,value in (("sequence_length",16),("frames_per_update",32),("precision","fp16")):
            plan=self.plan(); plan["training"][field]=value
            with self.assertRaises(ValueError): protocol.validate_plan(plan)
        plan=self.plan(); plan["split"]["train"].append(protocol.VALIDATION[0])
        with self.assertRaises(ValueError): protocol.validate_plan(plan)

    def artifact(self,phase="full"):
        output=self.root/"artifact";output.mkdir()
        plan_path=self.root/"plan.json";protocol.save(plan_path,self.plan())
        names=("report.json","frames.csv") if phase=="evaluation" else ("checkpoint.pt","training_summary.json","train.jsonl")
        for name in names: (output/name).write_text("fixture")
        protocol.save(output/"manifest.json",dict(study=protocol.STUDY,version=1,phase=phase,condition="keep",
            plan_sha256=protocol.sha256_file(plan_path),files={name:protocol.sha256_file(output/name) for name in names}))
        (output/"_SUCCESS").write_text("done")
        return output,plan_path

    def test_completed_outputs_require_manifest_and_all_hashes(self):
        output,plan=self.artifact()
        protocol.checked_artifact(output,plan,"full","keep")
        (output/"checkpoint.pt").write_text("changed")
        with self.assertRaises(ValueError): protocol.checked_artifact(output,plan,"full","keep")

    def test_partial_outputs_are_not_reused_or_deleted(self):
        plan=self.root/"plan.json";protocol.save(plan,self.plan())
        partial=self.root/"full/keep/attempt-partial";partial.mkdir(parents=True)
        (partial/"checkpoint.pt").write_text("keep me")
        self.assertIsNone(runner.find_completed(self.root,plan,"full","keep"))
        self.assertEqual((partial/"checkpoint.pt").read_text(),"keep me")

    def test_worker_uses_masked_local_gpu_and_distinct_training_and_eval_modes(self):
        job=dict(phase="full",policy="reset",run=self.root/"run")
        command=runner.worker_command(job,self.root/"status",self.root/"result",self.root/"plan")
        self.assertEqual(command[command.index("--device")+1],"cuda:0")
        self.assertIn("--worker-result",command)
        self.assertEqual(command[command.index("--stage")+1],"full")
        job.update(phase="evaluation",checkpoint=self.root/"checkpoint.pt")
        command=runner.worker_command(job,self.root/"status",self.root/"result",self.root/"plan")
        self.assertIn("--checkpoint",command);self.assertNotIn("--stage",command)

    def test_both_worker_types_reserve_gpu_during_cpu_stages(self):
        for i,name in enumerate(("train_m3ed_semantic_joint.py","eval_m3ed_semantic_joint.py")):
            process=self.root/str(i+100);process.mkdir()
            (process/"cmdline").write_bytes(b"python\0"+str(PROJECT/"tools"/name).encode()+b"\0--worker-result\0x\0")
            (process/"environ").write_bytes(f"CUDA_VISIBLE_DEVICES={i}\0".encode())
        self.assertEqual(semantic_worker_gpus(self.root),{"0","1"})

    def test_configuration_rejects_unbounded_tag_and_nonfinite_rates(self):
        for args in (("--tag","../oops"),("--steps","0"),("--encoder-lr","nan")):
            with self.assertRaises(ValueError): runner.configure(runner.parser().parse_args(args))

    def test_progress_does_not_invent_total_end_before_unmeasured_evaluation(self):
        directory=self.root/"logs/full";directory.mkdir(parents=True)
        job="full_keep"
        protocol.save(self.root/"status.json",dict(phase="full",dispatch=str(directory),jobs={job:str(self.root/"run")}))
        protocol.save(directory/(job+".status.json"),dict(phase="training",remaining_seconds=3600))
        lines,done=runner.snapshot(self.root,2,0)
        self.assertFalse(done)
        self.assertIn("全体終了時刻は未確定","\n".join(lines))
        self.assertIn("JST", "\n".join(lines))

    def summary_fixture(self):
        plan=self.plan();plan["training"]["steps"]=3
        trained,evaluated={},{}
        hashes={key:key+"-same" for key in ("samples_sha256","samples_targets_sha256",
            "activity_assignments_sha256","validity_support_sha256")}
        def scores(score):
            return dict(groups={g:dict(mIoU=score) for g in protocol.GROUPS},activity_evaluation=hashes.copy())
        for policy in protocol.POLICIES:
            train=self.root/"full"/policy;train.mkdir(parents=True)
            evaluation=self.root/"evaluation"/policy;evaluation.mkdir(parents=True)
            (train/"checkpoint.pt").write_text(policy)
            protocol.save(train/"training_summary.json",self.budget())
            reports={"continuous":scores(.4),"frame_reset":scores(.3)} if policy=="keep" else {"frame_reset":scores(.25)}
            protocol.save(evaluation/"report.json",dict(condition=plan["arms"][policy],
                checkpoint=str(train/"checkpoint.pt"),checkpoint_sha256=protocol.sha256_file(train/"checkpoint.pt"),
                training=self.budget(),full_validation=dict(policies=reports)))
            trained[policy],evaluated[policy]=train,evaluation
        return plan,trained,evaluated

    def test_summary_separates_same_head_history_and_reset_training_comparison(self):
        plan,trained,evaluated=self.summary_fixture()
        comparison=runner.summarize(plan,trained,evaluated)["comparison"]
        self.assertAlmostEqual(comparison["history_gain_pp"]["all"],10.)
        self.assertAlmostEqual(comparison["keep_vs_reset_training_pp"]["all"],15.)

    def test_summary_rejects_different_final_weights_or_targets(self):
        plan,trained,evaluated=self.summary_fixture()
        path=evaluated["reset"]/"report.json";report=protocol.read(path)
        report["checkpoint_sha256"]="other"
        protocol.save(path,report)
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            runner.summarize(plan,trained,evaluated)
        report["checkpoint_sha256"]=protocol.sha256_file(trained["reset"]/"checkpoint.pt")
        report["full_validation"]["policies"]["frame_reset"]["activity_evaluation"]["samples_targets_sha256"]="different-labels"
        protocol.save(path,report)
        with self.assertRaisesRegex(ValueError,"different samples"):
            runner.summarize(plan,trained,evaluated)


if __name__ == "__main__":
    unittest.main()
