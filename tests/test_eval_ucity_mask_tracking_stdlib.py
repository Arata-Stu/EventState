"""UCity runner checks against the actual archived clock, without server dependencies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from event_state.dense.protocol import sha256_file
from tools import eval_ucity_mask_tracking as tracking


class UCityMaskRunnerTest(TestCase):
    archived_plan = tracking.ROOT / "docs/evaluation_records/20261209_sequence_retention_plan_received.json"

    def test_uses_the_archived_ucity_clip(self):
        scene = tracking.ucity_scene(tracking.source_plan(self.archived_plan))
        self.assertEqual(scene["frames"], 1516)
        self.assertEqual((scene["q1_start_us"], scene["q1_end_us"]), (257560000, 308200000))
        self.assertEqual(tracking.POLICIES, ("z", "z_fixed_mask", "z_flow_mask"))

    def test_follow_forwards_absolute_paths(self):
        source = Path("source/plan.json").resolve()
        output = Path("output/compare").resolve()
        with mock.patch.object(tracking, "launch_and_follow", return_value=0) as follow:
            result = tracking.main(["--follow", "--source-plan", "source/plan.json", "--output", "output/compare"])
        self.assertEqual(result, 0)
        command, log = follow.call_args.args
        self.assertEqual(command[4:8], ["--source-plan", str(source), "--output", str(output)])
        self.assertEqual(log, output.with_name("compare.log"))

    def test_focus_interval_pools_counts_before_computing_recall(self):
        onset = 250_000_000
        stamps = [onset + 6_000_000, onset + 7_000_000, onset + 21_000_000]
        scope = tracking.EpisodeMetrics(tracking.POLICIES, dict(timestamps_us=stamps,
            q1_start_us=onset, q1_end_us=onset + 20_000_000))
        for start, stamp, tp, road in zip([onset, *stamps], stamps, [3, 2, 0], [0, 95, 1]):
            matrix = [[0] * 11 for _ in range(11)]
            matrix[8][8], matrix[8][5] = tp, road
            scope.update(stamp, start, confusions=dict.fromkeys(tracking.POLICIES, matrix), disagreements={},
                         valid_pixels=tp + road)
        result = tracking.scope_report(scope)
        self.assertEqual(result["focus_intervals"]["5-20"]["metrics"]["z"]["car_recall"], .05)
        self.assertEqual(result["groups"]["recovery"]["frames"], 1)

    def test_one_gpu_job_publishes_matched_result_and_preserves_completed_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source" / "plan.json"
            source.parent.mkdir()
            plan = tracking.source_plan(self.archived_plan)
            plan.update(source_summary=str(root / "semantic" / "summary.json"), data_root=str(root / "data"))
            tracking.save(source, plan)
            digest = sha256_file(source)
            scene = tracking.ucity_scene(plan)
            output = root / "output"
            args = SimpleNamespace(source_plan=source, output=output, gpus=("2", "0"))

            def run(jobs, gpus, *, worker_command, **_):
                self.assertEqual([job["name"] for job in jobs], ["ucity"])
                self.assertEqual(gpus, ("2", "0"))
                command = worker_command(jobs[0], root / "status.json", root / "result.json")
                self.assertIn(digest, command)
                stage = Path(command[command.index("--output") + 1])
                scope = dict(processed_frames=scene["frames"], groups={}, focus_intervals={})
                tracking.save(stage / "metrics.json", dict(scene=scene, source_plan_sha256=digest,
                    tracking_parameters=tracking.TRACKING_PARAMETERS, flow_parameters=tracking.FLOW_PARAMETERS,
                    scopes={"image": scope, "fixed_car_roi": scope},
                    first_seed=None, tracking_actions={}, fixed_car_roi=list(tracking.UCITY_ROI), pre_onset_saved_mask=None))
                (stage / "frames.csv").write_text("timestamp_us\n")
                return {"ucity": {"files": {name: sha256_file(stage / name) for name in tracking.FILES}}}

            with (mock.patch.object(tracking, "validate_sources"),
                  mock.patch.object(tracking, "source_assets", return_value={}),
                  mock.patch.object(tracking, "run_parallel", side_effect=run),
                  mock.patch.dict(tracking.os.environ)):
                tracking.execute(args)
                self.assertEqual(tracking.read(output / "summary.json")["policies"], list(tracking.POLICIES))
                self.assertTrue((output / "_SUCCESS").is_file())
                with self.assertRaises(FileExistsError):
                    tracking.execute(args)
