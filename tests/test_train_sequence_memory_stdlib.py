"""D5 train split, schedule and dispatch checks without ML dependencies or external assets."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from tools import train_sequence_memory as runner


class MemoryTrainingTest(TestCase):
    def test_plan_and_smoke_output(self):
        with redirect_stdout(StringIO()) as out:
            runner.main(["--plan", "--max-frames-per-sequence", "4"])
        self.assertIn("sequence_memory_train_20261213_smoke", out.getvalue())
        self.assertIn(runner.LABEL, out.getvalue())
        for sequence in runner.TRAIN:
            self.assertIn(sequence, out.getvalue())
        for flag, value in [("--seed", "-1"), ("--epochs", "0"), ("--tbptt", "0"),
                            ("--lr", "nan"), ("--lr", "inf"), ("--max-frames-per-sequence", "1")]:
            with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                runner.main(["--plan", flag, value])

    def test_follow_keeps_parameters_and_paths(self):
        flags = ["--teacher-source", "png-rb", "--gpus", "2,0", "--seed", "7", "--epochs", "2",
                 "--lr", "0.0001", "--tbptt", "3", "--max-frames-per-sequence", "5"]
        with mock.patch.object(runner, "launch_and_follow", return_value=0) as follow:
            runner.main(["--follow", "--source-plan", "source/plan.json", "--output", "run", *flags])
        command, log = follow.call_args.args
        self.assertEqual(log, Path("run.log").resolve())
        for flag, value in zip(flags[::2], flags[1::2]):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn(str(Path("source/plan.json").resolve()), command)
        self.assertIn(str(Path("run").resolve()), command)

    def test_train_only_windows_and_clock(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(len(runner.TRAIN), 3)
            for sequence, count in zip(runner.TRAIN, [3, 4, 5]):
                (root / sequence).mkdir()
                path = root / sequence / "metadata.json"
                runner.save(path, dict(sequence_name=sequence, dataset="M3ED", frame_count=count,
                                       timestamps=list(range(count))))
            for limit, counts in [(None, [2, 3, 4]), (3, [2, 3, 3])]:
                inputs = runner.training_inputs(root, limit)
                self.assertEqual([item["frames"] for item in inputs.values()], counts)
            meta = runner.read(path)
            meta["timestamps"][-1] = meta["timestamps"][-2]
            runner.save(path, meta)
            with self.assertRaisesRegex(ValueError, "timeline"):
                runner.training_inputs(root, None)

    def test_single_worker_verifies_outputs_and_preserves_partial_runs(self):
        archived = runner.ROOT / "docs/evaluation_records/20261209_sequence_retention_plan_received.json"
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "source" / "plan.json"
            source.parent.mkdir()
            plan = runner.source_plan(archived)
            plan.update(data_root=str(root / "data"), source_summary=str(root / "semantic" / "summary.json"))
            runner.save(source, plan)

            def dispatch(jobs, gpus, *, worker_command, **kwargs):
                self.assertEqual(gpus, ("0", "2"))
                self.assertEqual([job["name"] for job in jobs], ["D5"])
                command = worker_command(jobs[0], root / "status.json", root / "result.json")
                self.assertIn("--worker", command)
                self.assertIn(runner.sha256_file(source), command)
                output = Path(command[command.index("--output") + 1])
                (output / "controller.pt").write_bytes(b"weights")
                (output / "train.jsonl").touch()
                result = runner.read(output / "plan.json")
                result.update(format_version=1, dim=384, steps=3, frames=9,
                              controller_sha256=runner.sha256_file(output / "controller.pt"),
                              train_log_sha256=runner.sha256_file(output / "train.jsonl"),
                              inputs={seq: dict(frames=3, metadata_sha256="meta") for seq in runner.TRAIN},
                              teacher=dict(sequences={seq: dict(split="train", reads=3, prepared_metadata_sha256="meta")
                                                      for seq in runner.TRAIN}))
                if output.name == "changed":
                    (output / "controller.pt").write_bytes(b"tampered")
                if output.name == "wrong-split":
                    result["teacher"]["sequences"][runner.TRAIN[0]]["split"] = "val"
                return {"D5": result}

            flags = ["--source-plan", str(source), "--gpus", "0,2", "--output"]
            with mock.patch.object(runner, "_run"), mock.patch.object(runner, "validate_sources"), \
                    mock.patch.object(runner, "source_assets", return_value={}), mock.patch.dict(runner.os.environ), \
                    mock.patch.object(runner, "run_parallel", side_effect=dispatch):
                for name in ("changed", "wrong-split"):
                    output = root / name
                    with self.assertRaisesRegex(ValueError, "Inconsistent"):
                        runner.main([*flags, str(output)])
                    self.assertFalse((output / "_SUCCESS").exists())
                    with self.assertRaises(FileExistsError):
                        runner.main([*flags, str(output)])
                runner.main([*flags, str(root / "valid")])
                self.assertTrue((root / "valid/_SUCCESS").is_file())
                summary = runner.read(root / "valid/summary.json")
                self.assertEqual((summary["frames"], summary["steps"], summary["seed"]), (9, 3, 0))
