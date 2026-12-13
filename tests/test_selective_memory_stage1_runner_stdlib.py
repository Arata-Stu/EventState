"""Portable checks for the matched Stage 1 launcher. No model, server data or GPU required."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import digest, sha256_file
from tools import run_selective_memory_stage1 as runner


def overrides(command):
    pairs = [arg.lstrip("+").split("=", 1) for arg in command if "=" in arg]
    if len(dict(pairs)) != len(pairs):
        raise AssertionError("duplicate Hydra override")
    return dict(pairs)


class Stage1RunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = runner.parser().parse_args([
            "--output-root", str(self.root / "out"), "--data-root", str(self.root),
            "--teacher-checkpoint", str(self.root / "dino.pth"), "--statistics-dir", str(self.root),
        ])

    def test_plan_is_read_only_and_has_four_matched_arms(self):
        expected = {"M1": ("no_memory", "selective_memory"), "M2": ("four_stage_lstm", "selective_memory"),
                    "E0": ("no_memory", "gep_baseline"), "E1": ("four_stage_lstm", "h_distill_lstm")}
        for stage, steps in (("smoke", 99), ("full", 99999)):
            jobs = runner.plan(self.args, stage)
            self.assertEqual({job["condition"] for job in jobs}, expected.keys())
            self.assertEqual(len(set(job["checkpoint"] for job in jobs)), 4)
            for job in jobs:
                cfg = overrides(job["command"])
                condition = job["condition"]
                self.assertEqual((cfg["model"], cfg["experiment"]), expected[condition])
                self.assertEqual(cfg.get("model.temporal.after_blocks"), "[12]" if job["lstm"] else None)
                self.assertEqual(cfg.get("model.temporal.residual_skip"), "true" if job["lstm"] else None)
                self.assertEqual(json.loads(cfg["dataset.train_sequences"]), load_common("m3ed")["splits"]["train"])
                self.assertEqual(cfg["teacher.checkpoint"], cfg["model.event_encoder.checkpoint"])
                self.assertNotIn("training.initialize_from", cfg)
                self.assertEqual(job["planned_frames"], steps * 64)
                self.assertIsNone(job["statistics_sha256"])
                self.assertEqual(cfg["training.max_steps"], str(steps))
                self.assertEqual(cfg["training.resume"], "null")
                self.assertEqual(cfg["seed"], "0")
                self.assertEqual(cfg["dataset.val_sequences"], "null")
                self.assertEqual(cfg["training.validation_enabled"], "false")
                self.assertEqual(cfg["training.sampling.batching"], "joined")
                self.assertEqual(cfg["training.sampling.stream_batch_size"], "1")
                self.assertEqual(cfg["training.sampling.random_batch_size"], "1")
                self.assertEqual(cfg["dataset.sequence_length"], "32")
        self.assertFalse(self.args.output_root.exists())

    def test_cpu_uses_only_the_m3ed_manifest_and_valid_normalization(self):
        protocol = load_common("m3ed")
        self.args.teacher_checkpoint.write_bytes(b"fresh initial weights")
        for name in ("half_dagr", "dinov3_vits16_640x352"):
            (self.root / "m3ed_cache" / name).mkdir(parents=True)
        stats = self.root / "m3ed_common.json"
        values = dict(protocol_sha256=digest(protocol), sequences=protocol["splits"]["train"],
                      normalize_mean=[.1, .2, .3], normalize_std=[.2, .3, .4])
        runner.save(stats, values)
        jobs = runner.plan(self.args, "full", check_inputs=True)
        for job in jobs:
            self.assertEqual(job["statistics_sha256"], sha256_file(stats))
            self.assertEqual(job["initializer_sha256"], sha256_file(self.args.teacher_checkpoint))
        values["sequences"].append(protocol["splits"]["val"][0])
        runner.save(stats, values)
        with self.assertRaisesRegex(ValueError, "common train pool"):
            runner.plan(self.args, "full", check_inputs=True)

    def test_follow_detaches_with_same_flags_and_log(self):
        root = self.args.output_root
        with patch.object(runner, "launch_and_follow", return_value=0) as launch:
            runner.main(["--follow", "--smoke-only", "--gpus", "2,1", "--output-root", str(root)])
        command, logfile = launch.call_args.args
        self.assertEqual(logfile, Path(str(root.resolve()) + ".log"))
        self.assertIn("--execute", command)
        self.assertNotIn("--follow", command)
        self.assertIn("--smoke-only", command)
        self.assertIn("2,1", command)
        self.assertFalse(root.exists())

    def test_partial_full_checkpoint_uses_train_only_provenance(self):
        job = runner.plan(self.args, "full")[0]
        final = Path(job["checkpoint"])
        final.parent.mkdir(parents=True)
        latest = final.parent / "step_00009999.pt"
        latest.touch()
        cfg = overrides(runner.command_for_run(job))
        self.assertEqual(cfg["training.resume"], str(latest))
        for sequence in job["protocol"]["splits"]["train"]:
            self.assertIn(sequence, cfg["pretraining_history"])
        self.assertEqual(overrides(job["command"])["training.resume"], "null")
        final.touch()
        with self.assertRaisesRegex(FileExistsError, "Unverified"):
            runner.command_for_run(job)

    def test_smoke_rerun_rechecks_files_and_active_gradients(self):
        self.args.smoke_steps = 2
        jobs = runner.plan(self.args, "smoke")
        root = self.args.output_root / "smoke"
        root.mkdir(parents=True)
        runner.save(root / "plan.json", jobs)
        for job in jobs:
            final = Path(job["checkpoint"])
            final.parent.mkdir(parents=True)
            final.write_bytes(b"verified")
            summary = dict(successful_updates=2, optimizer_attempts=3, input_frames_seen=192,
                           optimizer_skips=1, world_size=1)
            runner.save(final.parent.parent / "training_summary.json", summary)
            log = root / (job["name"] + ".log")
            metrics = ("loss=1 grad_norm/event_encoder=1 grad_norm/h_projector=1 grad_norm/z_projector=1 "
                       "grad_norm/temporal=1 grad_norm/selective_memory=1 memory_supervised_fraction=0.8 "
                       "grad_norm/lstm=1 skip_alpha=0.3 memory_read=0.5 memory_write=0.2 memory_past_weight=0.4 "
                       "z_distill_loss=0.9 h_distill_loss=0.8 z_projected_cosine=0.7 h_projected_cosine=0.8 "
                       "y_projected_cosine=0.9 "
                       "memory_read_bce=0.3 memory_write_bce=0.1 y_distill_loss=0.7")
            log.write_text("".join(f"[train] step={step} {metrics}\n" for step in (1, 2)))
            last = runner.last_update(job, log)
            self.assertEqual("skip_alpha" in last, job["lstm"])
            self.assertEqual("y_distill_loss" in last, job["memory"])
            self.assertEqual("z_distill_loss" in last, job["condition"] == "E0")
            value = dict(checkpoint=str(final), checkpoint_sha256=sha256_file(final), log=str(log),
                         last_update=last, training_summary=summary, smoke_health=runner.smoke_health(job, log))
            runner.save(final.parent.parent / "verified.json", value)
        with patch.object(runner, "run_parallel") as run, redirect_stdout(io.StringIO()):
            runner.run_stage(self.args, jobs, None)
            run.assert_not_called()
        self.assertTrue((root / "_SUCCESS").is_file())
        log = root / (jobs[0]["name"] + ".log")
        log.write_text(log.read_text().replace("grad_norm/selective_memory=1", "grad_norm/selective_memory=0"))
        with self.assertRaisesRegex(ValueError, "grad_norm/selective_memory"):
            runner.run_stage(self.args, jobs, None)
        self.assertFalse((root / "_SUCCESS").exists())

    def test_argument_bounds_and_preview(self):
        self.args.steps = 1
        with self.assertRaises(ValueError):
            runner.plan(self.args, "full")
        text = io.StringIO()
        with redirect_stdout(text):
            runner.main(["--plan", "--smoke-only", "--smoke-steps", "5"])
        self.assertEqual(text.getvalue().count("5更新"), 4)
        self.assertNotIn("full ", text.getvalue())


if __name__ == "__main__":
    unittest.main()
