"""Portable provenance, signed-value, clock and launcher checks (no Torch)."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import render_sequence_branch_attribution as review
from tools.placement_gpu import PROJECT, semantic_worker_gpus


class BranchReviewTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.args=review.configure(review.parser().parse_args([
            "--review-root",str(self.root/"source"),"--output",str(self.root/"diagnostic")]))
        self.scene=dict(id="ucity",sequence="ucity",timestamps_us=[100,200,300],
            start_us=100,end_us=400,duration_us=300,frames=3,q1_start_us=100,q1_end_us=300,
            reset_input_us=200)
        self.plan=dict(study=review.STUDY,version=1,scenes=[self.scene])

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(value,(dict,list)):path.write_text(json.dumps(value))
        else:path.write_bytes(value)
        return path

    def fixture_run(self,*,bad_identity=False,bad_reset=False,bad_support=False):
        output=self.args.output
        plan=self.write(output/"plan.json",self.plan)
        run=output/"runs/ucity/render-fixture"
        for name in ("comparison.mp4","attribution.h5"):self.write(run/name,b"fixture")
        self.write(run/"metrics.json",dict(status="complete",episode_id="ucity",processed_frames=3,
            numerical_validation={f"{c}_{p}":dict(
                reconstruction_matches_actual=dict(frames=3,mean_over_frames=1,max_over_frames=1),
                numeric_reconstruction_argmax_disagreement=dict(max_over_frames=0),
                source_reference_disagreement=dict(max_over_frames=0)) for c in review.CONDITIONS for p in review.POLICIES}))
        fields=["source_timestamp_us","window_start_us","video_time_s","elapsed_since_onset_s",
                "event_count","window_us","event_rate_hz","reset_before_this_input"]
        for region in review.REGIONS:
            for c in review.CONDITIONS:
                for policy in review.POLICIES:
                    key=f"{c}_{policy}_{region}"
                    fields+=[key+"_support"]+[f"{key}_{term}_mean" for term in review.TERMS]
        with (run/"frames.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for stamp in self.scene["timestamps_us"]:
                row=dict(source_timestamp_us=stamp,window_start_us=stamp-100,
                    video_time_s=(stamp-100)/1e6,elapsed_since_onset_s=(stamp-100)/1e6,
                    event_count=1,window_us=100,event_rate_hz=10000,
                    reset_before_this_input=bad_reset or stamp==200)
                for region in review.REGIONS:
                    for c in review.CONDITIONS:
                        for policy in review.POLICIES:
                            key=f"{c}_{policy}_{region}"
                            n=0 if region.startswith("roi") else 10
                            row[key+"_support"]=n
                            terms=dict(z=-2.,memory=1.,bias=.25,total_fp32=-.75,
                                rounding=.01,amp=-.02,actual=-.76)
                            if bad_identity:terms["bias"]=.5
                            for term,value in terms.items():
                                row[f"{key}_{term}_mean"]=value if n or bad_support else ""
                writer.writerow(row)
        manifest=dict(study=review.STUDY,version=1,episode_id="ucity",scene=self.scene,
            plan_sha256=review.sha256_file(plan),files={n:review.sha256_file(run/n) for n in review.ARTIFACTS})
        self.write(run/"manifest.json",manifest);self.write(run/"_SUCCESS",b"done")
        return run,plan

    def test_dry_plan_is_read_only_and_does_not_import_torch(self):
        code="from tools.render_sequence_branch_attribution import main; import sys; main(['--output',sys.argv[1]]); assert 'torch' not in sys.modules"
        result=subprocess.run([sys.executable,"-S","-c",code,str(self.args.output)],cwd=review.ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("50.64",result.stdout);self.assertIn("αu",result.stdout)
        self.assertFalse(self.args.output.exists())

    def test_entry_preserves_signed_terms_support_and_na(self):
        run,plan=self.fixture_run()
        with patch.object(review,"verify_video_timestamps") as verify:
            entry=review.checked_entry(self.args.output,run,plan,self.scene)
        key=review.CONDITIONS[0]+"_keep"
        self.assertEqual(entry["diagnostics"]["all_valid"]["z"][key],[-2.]*3)
        self.assertEqual(entry["diagnostics"]["roi_car"]["z"][key],[None]*3)
        self.assertEqual(entry["diagnostic_supports"]["all_valid"][key],[10]*3)
        self.assertTrue(entry["attribution_archive"].endswith("attribution.h5"))
        verify.assert_called_once()

    def test_bias_double_count_rejected(self):
        run,plan=self.fixture_run(bad_identity=True)
        with self.assertRaisesRegex(ValueError,"reconstruct"):
            review.checked_entry(self.args.output,run,plan,self.scene)

    def test_zero_denominator_cannot_be_filled_with_numeric_value(self):
        run,plan=self.fixture_run(bad_support=True)
        with self.assertRaisesRegex(ValueError,"zero-support"):
            review.checked_entry(self.args.output,run,plan,self.scene)

    def test_reset_must_be_once_at_native_onset(self):
        run,plan=self.fixture_run(bad_reset=True)
        with self.assertRaisesRegex(ValueError,"single onset reset"):
            review.checked_entry(self.args.output,run,plan,self.scene)

    def test_artifact_tamper_rejected(self):
        run,plan=self.fixture_run();(run/"attribution.h5").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"artifact changed"):
            review.checked_entry(self.args.output,run,plan,self.scene)

    def test_output_cannot_overlap_source_and_scales_must_be_finite(self):
        for args in (["--output",str(self.args.review_root)],
                     ["--output",str(self.args.review_root/"nested")],["--heatmap-limit","nan"]):
            with self.assertRaises(ValueError):
                review.configure(review.parser().parse_args(["--review-root",str(self.args.review_root),*args]))

    def test_status_is_read_only_and_requires_every_artifact(self):
        lines,done=review.snapshot(self.args.output,3,1800000000)
        self.assertFalse(done);self.assertFalse(self.args.output.exists())
        self.assertIn("全体終了時刻は未確定","\n".join(lines))
        run,_=self.fixture_run();self.write(self.args.output/"_SUCCESS",b"done")
        self.assertTrue(review.snapshot(self.args.output,3,1800000000)[1])
        (run/"attribution.h5").unlink()
        self.assertFalse(review.snapshot(self.args.output,3,1800000000)[1])

    def test_gpu_reservation_covers_new_worker_in_cpu_phases(self):
        process=self.root/"proc/123";process.mkdir(parents=True)
        (process/"cmdline").write_bytes(str(PROJECT/"tools/render_sequence_branch_episode.py").encode()+b"\0--worker-result\0x")
        (process/"environ").write_bytes(b"CUDA_VISIBLE_DEVICES=2\0")
        self.assertEqual(semantic_worker_gpus(self.root/"proc"),{"2"})

    def test_worker_cli_agrees_with_parent(self):
        from tools.render_sequence_branch_episode import parser
        cmd=review.worker_command(self.args,dict(name="ucity",run=str(self.root/"run")),
            self.root/"status",self.root/"result",12,self.root/"plan.json")
        parsed=parser().parse_args(cmd[3:])
        self.assertEqual(parsed.episode,"ucity")
        self.assertEqual(parsed.parent_lock_fd,12)

    def test_source_plan_is_bound_to_completed_review_receipts(self):
        source=self.args.review_root;source.mkdir()
        self.write(source/".lock",b"");self.write(source/"_SUCCESS",b"done")
        self.write(source/"status.json",dict(phase="complete"))
        original=dict(study=review.retention.STUDY,version=1,models={c:{} for c in review.CONDITIONS},
            data_root=str(self.args.data_root),project_root=str(review.ROOT),
            source_summary=str(self.root/"semantic/summary.json"),scenes=[self.scene])
        self.write(source/"plan.json",original)
        run=source/"runs/ucity/render-fixture"
        self.write(run/"_SUCCESS",b"done");self.write(run/"manifest.json",dict(files={"frames.csv":"x"}))
        with patch.object(review.retention,"validate_sources"),patch.object(review.retention,"source_models",return_value=original["models"]),patch.object(review.retention,"checked_entry") as verify:
            p=review.build_plan(self.args)
        self.assertEqual(p["scenes"],original["scenes"])
        self.assertEqual(p["models"],original["models"])
        self.assertEqual(p["head_policy"],"same h head for every z/memory/bias term; no dedicated z head in attribution")
        self.assertEqual(p["source_review_plan_sha256"],review.sha256_file(source/"plan.json"))
        verify.assert_called_once()


if __name__=="__main__":unittest.main()
