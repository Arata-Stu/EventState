"""Plan and GPU-dispatch contract tests without Torch or server assets."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from event_state.dense.protocol import sha256_file
from tools import eval_sequence_activity_gate as gate


class ActivityGateRunnerTest(TestCase):
    archived = gate.ROOT / "docs/evaluation_records/20261209_sequence_retention_plan_received.json"

    def test_archived_scene_clock_and_parameter_validation(self):
        plan = gate.source_plan(self.archived)
        frames = {scene["sequence"]: scene["frames"] for scene in plan["scenes"]}
        self.assertEqual(frames, {gate.UCITY: 1516, "car_urban_day_rittenhouse": 1001})
        for half, radius in [(float("nan"), 1), (0, 1), (1.1, 1), (.01, -1)]:
            with self.assertRaises(ValueError):
                gate.validate_gate(half, radius)

    def test_follow_resolves_relative_paths_before_launch_changes_directory(self):
        source = Path("relative/source/plan.json").resolve()
        output = Path("relative/results").resolve()
        with mock.patch.object(gate, "launch_and_follow", return_value=0) as follow:
            self.assertEqual(gate.main(["--follow", "--source-plan", "relative/source/plan.json",
                "--output", "relative/results", "--gpus", "2,0", "--half-occupancy", ".2", "--radius", "4"]), 0)
        command, log = follow.call_args.args
        self.assertEqual(command[4:], ["--source-plan", str(source), "--output", str(output),
            "--half-occupancy", "0.2", "--radius", "4", "--gpus", "2,0"])
        self.assertEqual(log, output.with_name("results.log"))

    def test_dispatch_collects_both_verified_results_and_protects_completed_output(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "source" / "plan.json"
            source.parent.mkdir()
            plan = gate.source_plan(self.archived)
            plan.update(source_summary=str(path / "semantic" / "summary.json"), data_root=str(path / "dataset"))
            gate.save(source, plan)
            digest = sha256_file(source)
            output = path / "new"
            args = mock.Mock(source_plan=source, output=output, half_occupancy=.01, radius=1, gpus=("0", "1"))

            def dispatch(jobs, gpus, *, worker_command, on_complete, **_):
                self.assertEqual(gpus, ("0", "1"))
                for job, scene in zip(jobs, plan["scenes"], strict=True):
                    command = worker_command(job, path / "status.json", path / "result.json")
                    self.assertEqual(command[2], str(Path(gate.__file__).resolve()))
                    self.assertIn(digest, command)
                    episode = output / job["name"]
                    episode.mkdir()
                    (episode / "frames.csv").write_text("timestamp\n")
                    (episode / "_SUCCESS").touch()
                    gate.save(episode / "metrics.json", dict(source_plan_sha256=digest, scene=scene,
                        models=dict(gate=dict(half_occupancy=.01, radius_patches=1)), scopes={}))
                    on_complete(job["name"], dict(scene=job["name"], files={name: sha256_file(episode / name)
                        for name in ("frames.csv", "metrics.json")}))

            with mock.patch.object(gate, "validate_sources"), mock.patch.object(gate, "source_assets", return_value={}), \
                    mock.patch.object(gate, "run_parallel", side_effect=dispatch), mock.patch.dict(gate.os.environ):
                gate.execute(args)
                self.assertTrue((output / "_SUCCESS").is_file())
                summary = gate.read(output / "summary.json")
                self.assertEqual(len(summary["episodes"]), 2)
                self.assertEqual((summary["condition"], summary["half_occupancy"], summary["radius_patches"]),
                                 (gate.CONDITION, .01, 1))
                with self.assertRaises(FileExistsError):
                    gate.execute(args)
