"""Portable sequence-study alias, receipt, and dispatch checks; no Torch."""
from contextlib import redirect_stderr, redirect_stdout
from copy import copy, deepcopy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_memory_ablation_semantic as memory
from tools import run_sequence_length_semantic as suite
from tests import test_encoder_only_semantic_launcher_stdlib as encoder_tests


class SequenceSemanticTests(unittest.TestCase):
    head_config = encoder_tests.EncoderOnlyLauncherTests.head_config

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.output, self.scratch = self.root / "new", self.root / "scratch"
        self.flags = ["--output", str(self.output), "--scratch", str(self.scratch), "--data", str(self.root / "data"),
                      "--stage1-root", str(self.root / "stage1"),
                      "--baseline-semantic-root", str(self.root / "old_semantic")]
        self.a = suite.configure(suite.parser().parse_args(self.flags))
        self.references = memory.reference_rows()
        self.checkpoints = {}
        for condition in suite.CONDITIONS:
            path = self.write(self.root / "weights" / (condition + ".pt"), condition.encode())
            meta = dict(suite.conditions.sequence_recipe(condition), steps=10000, planned_frames=640000,
                        seed=0, semantic_split="m3ed_semantic_common_v1",
                        training_summary=dict(successful_updates=10000, optimizer_attempts=10004,
                                              optimizer_skips=4, input_frames_seen=640256, world_size=1))
            self.checkpoints[f"m3ed_{condition}"] = dict(checkpoint=str(path), backbone_sha256=suite.sha256_file(path),
                initial_checkpoint_sha256="b" * 64, initialized_from="initial.pt", global_step=10000, seed=0,
                mask_recipe=suite.conditions.mask_recipe(condition), loss_recipe=suite.conditions.loss_recipe(condition),
                training_metadata=meta)
        control = self.write(self.root / "E0/control.pt", b"e0")
        self.write(control.parent / "config.json", self.head_config("m3ed", "z"))
        recipe, _ = memory.head_recipe("m3ed", "z", control)
        self.baseline = dict(m3ed=dict(dataset="m3ed", condition="E0", head_recipe=recipe,
                                      mIoU=dict.fromkeys(suite.GROUPS, .5)))
        self.snapshots = dict(m3ed={})

    def write(self, path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value) if isinstance(value, bytes) else path.write_text(json.dumps(value))
        return path

    def attempt(self, a, condition, feature, checkpoint, score=.52):
        key = suite.job_key("m3ed", condition, feature)
        directory = a.output / key / "run-fixture"
        head = self.write(directory / feature / "best.pt", f"{condition}:{feature}".encode())
        config = self.head_config("m3ed", feature)
        config["feature_cache_dir"] = str(a.scratch / key / "run-fixture")
        if feature == "z":
            config.update(encoder_only=True, readout="encoder_only_z", backbone_sha256=checkpoint["backbone_sha256"])
        self.write(head.parent / "config.json", config)
        activity = deepcopy(self.references["m3ed", "E1"])
        activity.update(activity_manifest=dict(manifest_sha256=activity.pop("manifest_sha256")),
                        condition_label=memory.readout_label(a, condition, feature), head_sha256=suite.sha256_file(head))
        for group in activity["groups"].values():
            group["metrics"]["mIoU"] = score
        report = dict(feature=feature, role="validation", mIoU=score, activity_evaluation=activity)
        if feature == "z":
            report.update(encoder_only=True, readout="encoder_only_z", backbone_sha256=checkpoint["backbone_sha256"])
        self.write(directory / feature / "activity_groups.json", report)
        self.write(directory / "_SUCCESS", b"complete")
        proof = dict(checkpoint_sha256=checkpoint["backbone_sha256"], feature=feature,
                     readout="encoder_only_z" if feature == "z" else "continuous_h",
                     metadata_sha256={"sequence": "c" * 64}, identity=None)
        with patch.object(memory, "cache_provenance", return_value=proof):
            result = memory.verify_head(a, "m3ed", condition, feature, checkpoint, "run-fixture")
        if feature == "h":
            reference = self.references["m3ed", "E1"]
            reset = {g: value - .01 for g, value in result["mIoU"].items()}
            history = dict(state_policy="reset_each_window", learned_skip_scales={"12": .5}, learned_skip_scale=.5,
                head_sha256=result["head_sha256"], backbone_sha256=result["backbone_sha256"],
                activity_manifest_sha256=reference["manifest_sha256"],
                comparison_hashes={k: reference[k] for k in memory.HASHES},
                continuous_report=result["report"], continuous_mIoU=result["mIoU"], reset_each_window_mIoU=reset,
                continuous_minus_reset_pp={g: 100 * (v - reset[g]) for g, v in result["mIoU"].items()})
            history_path = self.write(directory / "history.json", dict(identity=dict(head_sha256=result["head_sha256"],
                backbone_sha256=result["backbone_sha256"], continuous_report_sha256=result["report_sha256"]), evaluation=history))
            result.update(history=history, history_path=str(history_path), history_sha256=suite.sha256_file(history_path))
        self.write(a.output / key / "verified.json", result)
        return result

    def source_heads(self):
        old = memory.parser().parse_args([])
        old.output, old.scratch = self.a.baseline_semantic_root, self.root / "old_cache"
        old.stage1_root, old.data = self.root / "old_stage1", self.a.data
        old.datasets, old.conditions = ["m3ed"], [suite.SOURCE_CONDITION]
        old.project_root = memory.ROOT
        original = deepcopy(self.checkpoints[f"m3ed_{suite.CONDITIONS[0]}"])
        original.pop("training_metadata")
        original["stage1_plan_sha256"] = "d" * 64
        for feature in ("h", "z"):
            self.attempt(old, suite.SOURCE_CONDITION, feature, original)
        self.write(old.output / "_SUCCESS", b"all source jobs complete")
        self.write(old.output / ".lock", b"")
        identity = dict(study=memory.STUDY, steps=old.steps, cross_weight=old.cross_weight,
            scratch=str(old.scratch), paths={k: str(getattr(old, k)) for k in memory.PATH_ARGS if k not in ("output", "scratch")},
            baseline=self.baseline, checkpoints={f"m3ed_{suite.SOURCE_CONDITION}": original}, data_snapshots=self.snapshots)
        self.write(old.output / "inputs.json", identity)
        return old, original

    def source_patches(self, original):
        return (patch.object(memory, "checked_checkpoints", return_value={f"m3ed_{suite.SOURCE_CONDITION}": original}),
                patch.object(memory, "load_control", return_value=self.baseline["m3ed"]))

    def test_dry_plan_status_and_invalid_scope_are_torch_free(self):
        before = "torch" in sys.modules
        with redirect_stdout(io.StringIO()) as out, patch.object(suite, "checked_checkpoints", side_effect=AssertionError):
            suite.main(self.flags)
            suite.main([*self.flags, "--status"])
        self.assertEqual(out.getvalue().count("| checkpoint:"), 6)
        self.assertIn("0/6", out.getvalue())
        self.assertIn("No natural-onset reset", out.getvalue())
        self.assertFalse(self.output.exists())
        self.assertEqual(before, "torch" in sys.modules)
        for invalid in (("--datasets", "dsec"), ("--cross-weight", "2"), ("--gpus", "0,0"),
                        ("--conditions", suite.CONDITIONS[0], suite.CONDITIONS[0])):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                suite.main([*self.flags, *invalid])

    def test_explicit_context_does_not_modify_memory_study_labels_or_registry(self):
        previous = memory.label(memory.CONDITIONS[0], "h")
        condition = suite.CONDITIONS[1]
        for feature in ("z", "h"):
            result = self.attempt(self.a, condition, feature, self.checkpoints[f"m3ed_{condition}"])
            memory.verify_saved(self.a, "m3ed", condition, feature, self.checkpoints[f"m3ed_{condition}"])
            self.assertEqual(result["training_metadata"]["sequence_length"], 32)
            self.assertEqual(result["history_condition"], "E1_b12_skip")
        self.assertEqual(memory.label(memory.CONDITIONS[0], "h"), previous)
        self.assertNotIn(condition, memory.CONDITIONS)

    def test_stage1_receipt_and_actual_frame_budget_are_bound_to_each_model(self):
        initial = self.write(self.root / "initial.pt", b"shared initialization")
        initial_sha = suite.sha256_file(initial)
        jobs, receipts = [], {}
        for condition in suite.CONDITIONS:
            checkpoint = self.checkpoints[f"m3ed_{condition}"]
            name = f"m3ed_{condition}_w1"
            directory = self.a.stage1_root / name
            receipt = dict(dataset="m3ed", condition=condition, global_step=10000,
                checkpoint_sha256=checkpoint["backbone_sha256"], initial_checkpoint=str(initial),
                training_summary=checkpoint["training_metadata"]["training_summary"])
            receipts[name] = receipt
            self.write(directory / "verified.json", receipt)
            jobs.append(dict(name=name, dataset="m3ed", condition=condition, stage="full", steps=10000,
                output_directory=str(directory), checkpoint=checkpoint["checkpoint"], planned_frames=640000,
                mask_recipe=checkpoint["mask_recipe"], loss_recipe=checkpoint["loss_recipe"],
                initial_checkpoint_sha256=initial_sha, **suite.conditions.sequence_recipe(condition)))
        self.write(self.a.stage1_root / "plan.json", jobs)
        self.write(self.a.stage1_root / "_SUCCESS", b"complete")
        with patch("tools.run_sequence_length_stage1.reuse_completed", side_effect=lambda j: receipts[j["name"]]):
            checked = suite.checked_checkpoints(self.a)
            meta = checked[f"m3ed_{suite.CONDITIONS[0]}"]["training_metadata"]
            self.assertEqual(meta["planned_frames"], 640000)
            self.assertEqual(meta["training_summary"]["input_frames_seen"], 640256)
            Path(meta["stage1_receipt"]).unlink()
            with self.assertRaisesRegex(ValueError, "final Stage 1 receipt"):
                suite.checked_checkpoints(self.a)

    def test_complete_source_heads_are_aliased_read_only_with_hash_proof(self):
        old, original = self.source_heads()
        before = {str(p): p.read_bytes() for p in old.output.rglob("*") if p.is_file()}
        p1, p2 = self.source_patches(original)
        with p1, p2:
            for feature in ("h", "z"):
                condition = suite.CONDITIONS[0]
                checkpoint = self.checkpoints[f"m3ed_{condition}"]
                alias = suite.baseline_alias(self.a, "m3ed", condition, feature, checkpoint, self.baseline, self.snapshots)
                self.assertEqual(alias["condition"], condition)
                self.assertEqual(alias["artifact_condition"], suite.SOURCE_CONDITION)
                self.assertIn(str(old.output), alias["head"])
                self.assertEqual(alias["reused_from"]["receipt_sha256"], suite.sha256_file(alias["reused_from"]["receipt"]))
                self.write(self.output / suite.job_key("m3ed", condition, feature) / "verified.json", alias)
                self.assertEqual(suite.verify_saved(self.a, "m3ed", condition, feature, checkpoint, self.baseline, self.snapshots), alias)
        self.assertEqual(before, {str(p): p.read_bytes() for p in old.output.rglob("*") if p.is_file()})

    def test_only_absent_source_directory_falls_back_partial_and_mismatch_fail_closed(self):
        condition = suite.CONDITIONS[0]
        checkpoint = self.checkpoints[f"m3ed_{condition}"]
        self.assertIsNone(suite.baseline_alias(self.a, "m3ed", condition, "z", checkpoint, self.baseline, self.snapshots))
        path = self.a.baseline_semantic_root / suite.job_key("m3ed", suite.SOURCE_CONDITION, "z")
        path.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "Partial"):
            suite.baseline_alias(self.a, "m3ed", condition, "z", checkpoint, self.baseline, self.snapshots)
        old, original = self.source_heads()
        changed = dict(original, initial_checkpoint_sha256="e" * 64)
        p1, p2 = self.source_patches(changed)
        with p1, p2, self.assertRaisesRegex(ValueError, "differs"):
            suite.baseline_alias(self.a, "m3ed", condition, "z", checkpoint, self.baseline, self.snapshots)

    def test_alias_rechecks_original_report_inputs_and_receipt(self):
        old, original = self.source_heads()
        condition = suite.CONDITIONS[0]
        checkpoint = self.checkpoints[f"m3ed_{condition}"]
        p1, p2 = self.source_patches(original)
        with p1, p2:
            alias = suite.baseline_alias(self.a, "m3ed", condition, "z", checkpoint, self.baseline, self.snapshots)
            self.write(self.output / suite.job_key("m3ed", condition, "z") / "verified.json", alias)
            report_path = Path(alias["report"])
            report = memory.read(report_path)
            self.write(report_path, dict(report, mIoU=.99))
            with self.assertRaises(ValueError):
                suite.verify_saved(self.a, "m3ed", condition, "z", checkpoint, self.baseline, self.snapshots)
            self.write(report_path, report)
            changed = deepcopy(self.snapshots)
            changed["m3ed"]["different-input"] = dict(size=1, sha256="f" * 64)
            with self.assertRaisesRegex(ValueError, "input hashes"):
                suite.baseline_alias(self.a, "m3ed", condition, "z", checkpoint, self.baseline, changed)

    def test_input_hashes_allow_an_identical_statistics_copy_without_mtime_equivalence(self):
        old = copy(self.a)
        old.statistics = self.root / "old_stats/m3ed_common.json"
        self.a.statistics = self.root / "new_stats/m3ed_common.json"
        before = {str(old.statistics): dict(size=100, sha256="a" * 64, mtime_ns=10)}
        after = {str(self.a.statistics): dict(size=100, sha256="a" * 64, mtime_ns=20)}
        self.assertEqual(suite.input_content_identity(old, before), suite.input_content_identity(self.a, after))
        after[str(self.a.statistics)]["sha256"] = "b" * 64
        self.assertNotEqual(suite.input_content_identity(old, before), suite.input_content_identity(self.a, after))

    def test_preflight_reuses_heads_without_output_mutations(self):
        old, original = self.source_heads()
        p1, p2 = self.source_patches(original)
        with p1, p2, patch.object(suite, "checked_checkpoints", return_value=self.checkpoints), \
             patch.object(memory, "load_baselines", return_value=self.baseline), \
             patch.object(memory, "data_snapshot", return_value={}), patch.object(memory.subprocess, "run") as execute, \
             redirect_stdout(io.StringIO()):
            suite.main([*self.flags, "--preflight"])
        self.assertFalse(self.output.exists())
        self.assertFalse(self.scratch.exists())
        self.assertEqual(execute.call_count, 4)
        self.assertTrue(all(call.args[0][-1] == "--preflight" for call in execute.call_args_list))

    def test_six_heads_reuse_two_and_finish_only_after_each_h_reset(self):
        old, original = self.source_heads()
        submitted = []
        def schedule(jobs, gpus, *, worker_command, on_complete, **kwargs):
            for job in jobs:
                self.assertFalse((self.output / "_SUCCESS").exists())
                command = worker_command(job, self.root / "status", self.root / "result")
                self.assertIn("--baseline-semantic-root", command)
                checkpoint = self.checkpoints[f"m3ed_{job['condition']}"]
                result = self.attempt(self.a, job["condition"], job["feature"], checkpoint)
                submitted.append(job["name"])
                on_complete(job["name"], result)
                self.assertFalse((self.output / "_SUCCESS").exists())
        p1, p2 = self.source_patches(original)
        with p1, p2, patch.dict(os.environ), patch.object(suite, "checked_checkpoints", return_value=self.checkpoints), \
             patch.object(memory, "load_baselines", return_value=self.baseline), patch.object(memory, "data_snapshot", return_value={}), \
             patch.object(memory, "estimate_bytes", return_value=100), patch.object(suite, "run_parallel", side_effect=schedule) as queue, \
             redirect_stdout(io.StringIO()):
            suite.main([*self.flags, "--execute"])
            self.assertEqual(queue.call_count, 1)
            suite.main([*self.flags, "--execute"])
            self.assertEqual(queue.call_count, 1)
        self.assertEqual(len(submitted), 4)
        summary = suite.read(self.output / "summary.json")
        self.assertEqual(len(summary["semantic"]), 6)
        self.assertEqual(len(summary["reused_jobs"]), 2)
        self.assertEqual(len(summary["comparisons"]), 3)
        self.assertFalse(summary["natural_low_activity_onset_evaluated"])
        self.assertFalse(summary["object_tracking_evaluated"])
        self.assertEqual(summary["training"][f"m3ed_{suite.CONDITIONS[0]}"]["training_summary"]["optimizer_skips"], 4)
        self.assertTrue((self.output / "_SUCCESS").is_file())
        comparison = summary["comparisons"][f"m3ed_{suite.CONDITIONS[0]}"]
        self.assertAlmostEqual(comparison["history_gain_pp"]["all"], 1.)
        self.assertAlmostEqual(comparison["h_minus_z_pp"]["all"], 0.)

    def test_interrupted_pending_jobs_preserve_verified_heads_without_success(self):
        calls = []
        def fail_once(jobs, gpus, *, on_complete, **kwargs):
            for job in jobs:
                checkpoint = self.checkpoints[f"m3ed_{job['condition']}"]
                result = self.attempt(self.a, job["condition"], job["feature"], checkpoint)
                calls.append(job["name"])
                on_complete(job["name"], result)
                if len(calls) == 1:
                    raise RuntimeError("synthetic interruption")
        with patch.dict(os.environ), patch.object(suite, "checked_checkpoints", return_value=self.checkpoints), \
             patch.object(memory, "load_baselines", return_value=self.baseline), patch.object(memory, "data_snapshot", return_value={}), \
             patch.object(memory, "estimate_bytes", return_value=100), patch.object(suite, "run_parallel", side_effect=fail_once), \
             redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                suite.main([*self.flags, "--execute"])
            self.assertFalse((self.output / "_SUCCESS").exists())
            suite.main([*self.flags, "--execute"])
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(set(calls)), 6)
        self.assertTrue((self.output / "_SUCCESS").is_file())


if __name__ == "__main__":
    unittest.main()
