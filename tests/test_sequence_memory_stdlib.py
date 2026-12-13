"""CLI, training provenance and two-scene dispatch without ML dependencies."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from tools import eval_sequence_memory as runner


class MemoryRunnerTest(TestCase):
    archive = runner.ROOT / "docs/evaluation_records/20261209_sequence_retention_plan_received.json"

    def test_modes_and_thresholds(self):
        self.assertEqual(runner.policies(event_only=False, learned=False), ("D0", "D0h", "D1", "D2", "D3", "D4"))
        self.assertEqual(runner.policies(event_only=True, learned=True), ("D0", "D0h", "D1", "D2", "D5"))
        for occupancy, stability in [(float("nan"), .9), (0, .9), (.5, float("nan")), (1.2, .9), (.5, -2)]:
            with self.assertRaises(ValueError):
                runner.validate_thresholds(occupancy, stability)
        stream = StringIO()
        with redirect_stdout(stream):
            runner.main(["--plan", "--event-only", "--controller", "run/controller.pt"])
        self.assertIn("D5 学習済みゲート", stream.getvalue())
        self.assertNotIn("Oracle", stream.getvalue())

    def test_follow_keeps_arguments(self):
        flags = ["--source-plan", "source/plan.json", "--controller", "train/controller.pt",
                 "--output", "result", "--event-only", "--reseed-onset", "--gpus", "2,0"]
        with mock.patch.object(runner, "launch_and_follow", return_value=0) as launch:
            runner.main(["--follow", *flags])
        command, log = launch.call_args.args
        self.assertEqual(log, Path("result.log").resolve())
        for arg in ("--event-only", "--reseed-onset", "2,0", str(Path("source/plan.json").resolve()),
                    str(Path("train/controller.pt").resolve()), str(Path("result").resolve())):
            self.assertIn(arg, command)
        self.assertNotIn("--teacher-source", command)

    def test_reject_invalid_or_incomplete_controller(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "controller.pt"
            path.write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "completed"):
                runner.controller_info(path, "plan", "backbone")
            (root / "_SUCCESS").touch()
            info = dict(study="sequence_memory_train", condition=runner.CONDITION, seed=0, steps=5,
                format_version=1, dim=384, backbone_sha256="backbone", source_plan_sha256="plan",
                training_sequences=runner.load_common("m3ed")["splits"]["train"], teacher_source="auto",
                max_frames_per_sequence=None, controller_sha256=runner.sha256_file(path), supervision={})
            runner.save(root / "summary.json", info)
            checked = runner.controller_info(path, "plan", "backbone")
            self.assertEqual(checked["steps"], 5)
            for change in (dict(training_sequences=[runner.UCITY]), dict(controller_sha256="stale"),
                           dict(backbone_sha256="stale"), dict(source_plan_sha256="stale"),
                           dict(steps=0), dict(max_frames_per_sequence=32)):
                runner.save(root / "summary.json", {**info, **change})
                with self.subTest(change=change), self.assertRaises(ValueError):
                    runner.controller_info(path, "plan", "backbone")

    def test_dispatches_both_scenes_checks_coverage_and_separates_event_mode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "source" / "plan.json"
            source.parent.mkdir()
            plan = runner.source_plan(self.archive)
            plan.update(source_summary=str(root / "semantic" / "summary.json"), data_root=str(root / "data"))
            runner.save(source, plan)

            def dispatch(jobs, gpus, *, worker_command, scratch, **kwargs):
                self.assertEqual(gpus, ("1", "2"))
                self.assertEqual(len(jobs), 2)
                result = {}
                identity = runner.read(scratch / "plan.json")
                for key in ("scenes", "source_assets"):
                    identity.pop(key)
                for job, scene in zip(jobs, plan["scenes"]):
                    command = worker_command(job, root / "status", root / "result")
                    name = scene["id"]
                    self.assertEqual(job["name"], name)
                    self.assertIn(identity["source_plan_sha256"], command)
                    self.assertIn(str(scratch / name), command)
                    self.assertEqual("--event-only" in command, identity["teacher_source"] is None)
                    self.assertEqual("--reseed-onset" in command, identity["reseed_onset"])
                    child = scratch / name
                    child.mkdir()
                    (child / "_SUCCESS").touch()
                    (child / "frames.csv").write_text("timestamp\n")
                    teacher = None
                    if identity["teacher_source"] is not None:
                        count = scene["frames"] + scene["warmup_frames_before_start"]
                        if scratch.name == "short":
                            count -= 1
                        teacher = dict(source=identity["teacher_source"],
                                       sequences={scene["sequence"]: dict(split="val", reads=count)})
                    model = dict(backbone_sha256=identity["backbone_sha256"], policies=identity["policies"],
                                 reseed_us=scene["q1_start_us"] if identity["reseed_onset"] else None)
                    row = dict(mIoU=.1, car_IoU=.2, car_recall=.3, car_to_road_fraction=.4,
                               car_false_positive_rate=None)
                    groups = {k: dict(frames=scene["frames"], metrics=dict.fromkeys(identity["policies"], row))
                              for k in ("all", "q1", "hold_5_20", "recovery")}
                    scopes = {"image": dict(groups=groups)}
                    if scene["sequence"] == runner.UCITY:
                        scopes["fixed_car_roi"] = dict(groups=groups)
                    runner.save(child / "metrics.json", dict(scene=scene, identity=identity, teacher=teacher,
                                                             models=model, scopes=scopes))
                    result[name] = dict(scene=name, files={f: runner.sha256_file(child / f)
                                                           for f in ("frames.csv", "metrics.json")})
                    if scratch.name == "changed":
                        (child / "frames.csv").write_text("changed")
                return result

            flags = ["--source-plan", str(source), "--gpus", "1,2", "--output"]
            with mock.patch.object(runner, "_run"), mock.patch.object(runner, "validate_sources"), \
                    mock.patch.object(runner, "source_assets", return_value={}), mock.patch.dict(runner.os.environ), \
                    mock.patch.object(runner, "run_parallel", side_effect=dispatch), redirect_stdout(StringIO()):
                for name in ("short", "changed"):
                    with self.assertRaises(ValueError):
                        runner.main([*flags, str(root / name)])
                    self.assertFalse((root / name / "_SUCCESS").exists())
                for name, args in [("event", ["--event-only"]), ("oracle", ["--reseed-onset"])]:
                    output = root / name
                    runner.main([*flags, str(output), *args])
                    self.assertTrue((output / "_SUCCESS").exists())
                    report = runner.read(output / "summary.json")
                    self.assertEqual(len(report["episodes"]), 2)
                    self.assertEqual("D3" in report["policies"], name == "oracle")
                    self.assertIn("固定車体ROI", (output / "comparison.txt").read_text())
                    with self.assertRaises(FileExistsError):
                        runner.main([*flags, str(output), *args])
