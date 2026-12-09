"""Portable parent/worker orchestration and native-clock receipt checks."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import render_sequence_retention_review as review
from tools.placement_gpu import PROJECT, semantic_worker_gpus


class RetentionReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.args = review.configure(review.parser().parse_args([
            "--output", str(self.root / "review"), "--semantic-root", str(self.root / "source"),
            "--data-root", str(self.root / "data")]))
        self.scenes = [dict(id=name, sequence=name, timestamps_us=[10,20,30],
            start_us=10, end_us=40, duration_us=30, frames=3, q1_start_us=10,
            q1_end_us=30, reset_input_us=20) for name in ("rittenhouse", "ucity")]
        self.plan = dict(study=review.STUDY, version=1, models={}, scenes=self.scenes)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value)) if isinstance(value, (dict,list)) else path.write_bytes(value)
        return path

    def fixture_run(self, scene, *, bad_reset=False):
        output = self.args.output
        plan = self.write(output / "plan.json", self.plan)
        run = output / "runs" / scene["id"] / "render-fixture"
        for name in ("comparison.mp4", "metrics.json", "predictions.h5"):
            self.write(run / name, b"fixture")
        fields = ["source_timestamp_us", "video_time_s", "event_count", "window_us", "event_rate_hz", "reset_before_this_input"]
        fields += [f"{c}_{r}_{m}" for c in review.CONDITIONS for r in review.READOUTS
                   for m in ("mIoU", "car_IoU", "car_recall", "car_to_road_fraction")]
        with (run / "frames.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for stamp in scene["timestamps_us"]:
                row = dict(source_timestamp_us=stamp, video_time_s=(stamp-scene["start_us"])/1e6,
                    event_count=1, window_us=10, event_rate_hz=100000,
                    reset_before_this_input=bad_reset or stamp==scene["reset_input_us"])
                row.update({key:.5 if stamp!=30 else "" for key in fields[6:]})
                writer.writerow(row)
        manifest = dict(study=review.STUDY, version=1, episode_id=scene["id"], scene=scene,
            plan_sha256=review.sha256_file(plan),
            files={n:review.sha256_file(run/n) for n in ("comparison.mp4","frames.csv","metrics.json","predictions.h5")})
        self.write(run / "manifest.json", manifest)
        self.write(run / "_SUCCESS", b"complete")
        return run, plan

    def test_dry_plan_has_no_dependencies_or_output_side_effect(self):
        code = "from tools.render_sequence_retention_review import main; import sys; main(['--output',sys.argv[1]]); assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable,"-S","-c",code,str(self.args.output)],cwd=review.ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("50.64",result.stdout);self.assertIn("30.04",result.stdout)
        self.assertFalse(self.args.output.exists())

    def test_entry_keeps_missing_metrics_and_native_clock(self):
        scene=self.scenes[0];run,plan=self.fixture_run(scene)
        with patch("event_state.evaluation.comparison_timing.verify_video_timestamps") as verify:
            entry=review.checked_entry(self.args.output,run,plan,scene)
        self.assertEqual(entry["timestamps_us"],[10,20,30])
        self.assertEqual(entry["diagnostics"]["car_recall"][review.CONDITIONS[0]+"_h_keep"],[.5,.5,None])
        self.assertTrue(entry["prediction_archive"].endswith("predictions.h5"))
        verify.assert_called_once()

    def test_changed_artifact_or_repeated_reset_fails_closed(self):
        scene=self.scenes[0];run,plan=self.fixture_run(scene,bad_reset=True)
        with self.assertRaisesRegex(ValueError,"displayed input"):
            review.checked_entry(self.args.output,run,plan,scene)
        self.write(run/"comparison.mp4",b"changed")
        with self.assertRaisesRegex(ValueError,"artifact changed"):
            review.checked_entry(self.args.output,run,plan,scene)

    def test_worker_cli_agrees_with_parent(self):
        from tools.render_sequence_retention_episode import parser
        command=review.worker_command(self.args,dict(name="ucity",run=str(self.root/"run")),self.root/"status",self.root/"result",12,self.root/"plan.json")
        args=parser().parse_args(command[3:])
        self.assertEqual(args.episode,"ucity");self.assertEqual(args.parent_lock_fd,12)

    def test_status_requires_artifacts_as_well_as_markers(self):
        for scene in self.scenes:self.fixture_run(scene)
        self.write(self.args.output/"_SUCCESS",b"done")
        self.assertTrue(review.snapshot(self.args.output,3,1_800_000_000)[1])
        (self.args.output/"runs/ucity/render-fixture/predictions.h5").unlink()
        self.assertFalse(review.snapshot(self.args.output,3,1_800_000_000)[1])

    def test_absent_status_is_read_only(self):
        lines,done=review.snapshot(self.args.output,3,1_800_000_000)
        self.assertFalse(done);self.assertIn("0/2",lines[0])
        self.assertIn("全体終了時刻は未確定","\n".join(lines));self.assertFalse(self.args.output.exists())

    def prepare_root(self):
        self.write(self.root/"tools/templates/sequence_retention_review.html",b"<script>__REVIEW_DATA__</script>")

    def test_two_jobs_finish_only_after_source_verification(self):
        self.prepare_root();submitted=[]
        def entry(output,run,path,scene):
            return dict(dataset="m3ed",task="semantic",sequence=scene["sequence"],src=f"runs/{scene['id']}/render-fixture/comparison.mp4")
        def schedule(jobs,gpus,*,on_complete,**kwargs):
            self.assertEqual(len(jobs),2);self.assertEqual(gpus,("0","1","2"))
            for job in jobs:
                self.assertFalse((self.args.output/"_SUCCESS").exists())
                submitted.append(job["name"])
                on_complete(job["name"],dict(episode_id=job["name"],run=job["run"]))
        with patch.object(review,"ROOT",self.root),patch.object(review,"run_parallel",side_effect=schedule), \
             patch.object(review,"checked_entry",side_effect=entry),patch.object(review,"validate_sources"), \
             patch.object(review,"source_models",return_value={}),patch.object(review.subprocess,"Popen") as monitor:
            review.execute(self.args,self.plan)
            monitor.return_value.terminate.assert_called_once()
        self.assertEqual(submitted,["rittenhouse","ucity"])
        self.assertTrue((self.args.output/"_SUCCESS").is_file())

    def test_failed_attempt_is_preserved_without_success(self):
        self.prepare_root()
        def fail(jobs,*args,**kwargs):
            self.write(Path(jobs[0]["run"])/"partial",b"keep")
            raise RuntimeError("worker failed")
        with patch.object(review,"ROOT",self.root),patch.object(review,"run_parallel",side_effect=fail), \
             patch.object(review.subprocess,"Popen"),self.assertRaisesRegex(RuntimeError,"worker failed"):
            review.execute(self.args,self.plan)
        self.assertFalse((self.args.output/"_SUCCESS").exists())
        self.assertEqual(len(list(self.args.output.glob("runs/*/render-*/partial"))),1)
        self.assertEqual(review.read(self.args.output/"status.json")["phase"],"failed")

    def test_unrelated_output_and_source_root_are_preserved(self):
        self.write(self.args.output/"unrelated",b"keep")
        with self.assertRaises(FileExistsError):review.execute(self.args,self.plan)
        self.assertEqual((self.args.output/"unrelated").read_bytes(),b"keep")
        self.args.output=self.args.semantic_root
        with self.assertRaises(ValueError):review.configure(self.args)

    def test_gpu_is_reserved_during_cpu_initialization(self):
        process=self.root/"proc/100";process.mkdir(parents=True)
        argv=[b"python",str(PROJECT/"tools/render_sequence_retention_episode.py").encode(),b"--worker-result",b"result.json"]
        (process/"cmdline").write_bytes(b"\0".join(argv)+b"\0")
        (process/"environ").write_bytes(b"CUDA_VISIBLE_DEVICES=2\0")
        self.assertEqual(semantic_worker_gpus(process.parent),{"2"})


if __name__=="__main__":unittest.main()
