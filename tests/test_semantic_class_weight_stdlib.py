"""Portable regression checks for the four-arm class-weighted Semantic study."""
from copy import deepcopy
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import run_semantic_joint as runner
from tools import semantic_joint_protocol as protocol


ARMS = ("ce_keep", "ce_reset", "weighted_keep", "weighted_reset")


class ClassWeightedSemanticPortableTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def plan(self):
        return dict(
            study="semantic_joint_class_weight", version=1,
            source=dict(condition=protocol.SOURCE, checkpoint="/weights.pt",
                        head="/head.pt", head_config="/config.json"),
            split=dict(train=list(protocol.TRAIN), validation=list(protocol.VALIDATION)),
            training=dict(steps=3, smoke_steps=3, sequence_length=32,
                          random_batch_size=1, stream_batch_size=1, frames_per_update=64,
                          seed=0, precision="fp32", encoder_lr=1e-5, head_lr=1e-4,
                          weight_decay=.01, gradient_clip=1.),
            paths=dict(prepared_root="/data"),
            arms=protocol.make_arms(class_weight_study=True),
        )

    def budget(self):
        return dict(successful_updates=3, optimizer_attempts=3, input_frames_seen=192,
                    schedule_sha256="schedule", input_tensors_sha256="inputs",
                    label_support_sha256="targets", initial_checkpoint_sha256="backbone",
                    initial_head_sha256="head")

    def test_fixed_four_arm_axes_and_class_order(self):
        plan = self.plan()
        protocol.validate_plan(plan)
        self.assertEqual(tuple(protocol.plan_arm_keys(plan)), ARMS)
        self.assertEqual(tuple(protocol.CLASS_WEIGHT_ARMS), ARMS)
        self.assertEqual(set(protocol.WORKER_CONDITIONS), {*protocol.POLICIES, *ARMS})
        for arm in ARMS:
            actual = plan["arms"][arm]
            expected_policy = "keep" if arm.endswith("keep") else "reset"
            self.assertEqual(protocol.arm_policy(plan, arm), expected_policy)
            expected = [1.] * 11
            if arm.startswith("weighted"):
                expected[0] = expected[5] = .5
            self.assertEqual(list(protocol.arm_class_weights(plan, arm)), expected)
            self.assertEqual(actual["normalization"], "sum_target_weights_R1S1")
            self.assertEqual(actual["loss_name"], "weighted_ce" if arm.startswith("weighted") else "ce")
            self.assertIn("E1", actual["condition_id"])
            self.assertIn("Semantic", actual["label"])

    def test_plan_rejects_missing_arm_and_training_loss_mutations(self):
        original = self.plan()
        mutations = (
            lambda p: p["arms"].pop("ce_reset"),
            lambda p: p["arms"]["ce_keep"].update(policy="reset"),
            lambda p: p["arms"]["weighted_keep"]["class_weights"].__setitem__(0, .25),
            lambda p: p["arms"]["weighted_keep"]["class_weights"].__setitem__(5, 1.),
            lambda p: p["arms"]["weighted_keep"]["class_weights"].__setitem__(8, .5),
            lambda p: p["arms"]["ce_keep"]["class_weights"].__setitem__(0, .5),
            lambda p: p["arms"]["weighted_keep"].update(normalization="valid_pixels"),
            lambda p: p["arms"]["weighted_reset"].update(loss_name="ce"),
            lambda p: p["arms"]["ce_keep"].update(condition_id="other_condition"),
            lambda p: p["arms"]["weighted_keep"].update(class_weights=[1.] * 10),
        )
        for mutation in mutations:
            value = deepcopy(original)
            mutation(value)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                protocol.validate_plan(value)

    def test_legacy_two_arm_contract_retains_its_original_identity(self):
        plan = self.plan()
        plan.update(study=protocol.STUDY, arms=protocol.make_arms())
        protocol.validate_plan(plan)
        self.assertEqual(tuple(protocol.plan_arm_keys(plan)), protocol.POLICIES)
        for arm in protocol.POLICIES:
            self.assertEqual(protocol.arm_policy(plan, arm), arm)
            self.assertEqual(plan["arms"][arm]["condition_id"], "E1_b12_skip_semft_" + arm)

    def test_dry_plan_is_torch_free_and_lists_all_four_conditions(self):
        command = (
            "from tools.run_semantic_joint import main; import sys; "
            "main(['--class-weight-study','--plan']); assert 'torch' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-S", "-c", command], cwd=runner.ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for arm in self.plan()["arms"].values():
            self.assertIn(arm["condition_id"], result.stdout)
        self.assertIn("1000 updates/arm", result.stdout)
        self.assertIn("no files written", result.stdout)

    def test_new_output_does_not_collide_with_old_two_arm_experiment(self):
        old = runner.configure(runner.parser().parse_args([]))
        new = runner.configure(runner.parser().parse_args(["--class-weight-study"]))
        self.assertNotEqual(old.output, new.output)
        self.assertIn("20261210", str(new.output))

    def test_follow_retains_study_flag_options_and_separate_log_prefix(self):
        with patch.object(runner, "launch_and_follow", return_value=17) as launch:
            result = runner.main(["--class-weight-study", "--follow", "--tag", "fixture",
                                  "--gpus", "0,2", "--steps", "7"])
        self.assertEqual(result, 17)
        command, logfile = launch.call_args.args
        self.assertIn("--class-weight-study", command)
        self.assertIn("--execute", command)
        self.assertNotIn("--follow", command)
        self.assertEqual(command[command.index("--gpus") + 1], "0,2")
        self.assertEqual(command[command.index("--steps") + 1], "7")
        self.assertEqual(logfile.name, "semantic_class_weight_fixture.log")

    def test_completed_artifact_cannot_be_reused_for_another_weight_arm(self):
        plan_path = self.root / "plan.json"
        protocol.save(plan_path, self.plan())
        output = self.root / "artifact"
        output.mkdir()
        files = ("checkpoint.pt", "training_summary.json", "train.jsonl")
        for name in files:
            (output / name).write_text("fixture")
        protocol.save(output / "manifest.json", dict(
            study="semantic_joint_class_weight", version=1, phase="full", condition="ce_keep",
            plan_sha256=protocol.sha256_file(plan_path),
            files={name: protocol.sha256_file(output / name) for name in files}))
        (output / "_SUCCESS").write_text("complete")
        protocol.checked_artifact(output, plan_path, "full", "ce_keep")
        with self.assertRaises(ValueError):
            protocol.checked_artifact(output, plan_path, "full", "weighted_keep")
        (output / "checkpoint.pt").write_text("changed")
        with self.assertRaises(ValueError):
            protocol.checked_artifact(output, plan_path, "full", "ce_keep")

    def test_every_training_arm_must_match_the_same_input_and_update_budget(self):
        reference = self.budget()
        for arm in ARMS:
            value = self.budget()
            self.assertEqual(protocol.compare_training(reference, value, steps=3)["input_frames_seen"], 192)
            for key, bad in (("input_tensors_sha256", arm), ("label_support_sha256", arm),
                             ("initial_checkpoint_sha256", arm), ("initial_head_sha256", arm),
                             ("input_frames_seen", 191), ("optimizer_attempts", 4)):
                changed = dict(value, **{key: bad})
                with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                    protocol.compare_training(reference, changed, steps=3)

    def test_four_evaluation_jobs_use_the_shared_three_gpu_pool(self):
        plan = self.plan()
        protocol.save(self.root / "plan.json", plan)
        arguments = SimpleNamespace(output=self.root, gpus=("0", "1", "2"))
        trained = {arm: self.root / "full" / arm for arm in ARMS}
        calls = []

        def parallel(jobs, devices, **kwargs):
            calls.append((jobs, devices))
            for job in jobs:
                kwargs["on_complete"](job["name"], {})

        with patch.object(runner, "verify_plan_files"), patch.object(runner, "find_completed", return_value=None), \
                patch.object(runner, "checked_artifact"), patch.object(runner, "run_parallel", side_effect=parallel):
            result = runner.dispatch(arguments, plan, "evaluation", 0, trained)
        self.assertEqual(set(result), set(ARMS))
        jobs, devices = calls[0]
        self.assertEqual(tuple(devices), ("0", "1", "2"))
        self.assertEqual(len(jobs), 4)
        self.assertEqual({j["policy"] for j in jobs}, set(ARMS))
        for job in jobs:
            command = runner.worker_command(job, self.root / "status", self.root / "result", self.root / "plan.json")
            self.assertEqual(command[command.index("--condition") + 1], job["policy"])
            self.assertEqual(command[command.index("--device") + 1], "cuda:0")

    def test_progress_retains_all_four_condition_ids_and_three_gpu_limit(self):
        plan = self.plan()
        protocol.save(self.root / "plan.json", plan)
        directory = self.root / "logs" / "full"
        directory.mkdir(parents=True)
        jobs = {"full_" + arm: str(self.root / "full" / arm / "attempt-fixture") for arm in ARMS}
        protocol.save(self.root / "status.json", dict(phase="full", dispatch=str(directory), jobs=jobs))
        for arm in ARMS:
            metadata = plan["arms"][arm]
            protocol.save(directory / ("full_" + arm + ".status.json"),
                          dict(phase="training", remaining_seconds=3600,
                               condition_id=metadata["condition_id"], label=metadata["label"]))
        lines, done = runner.snapshot(self.root, 3, 0)
        text = "\n".join(lines)
        self.assertFalse(done)
        self.assertIn("3 GPU", text)
        for arm in plan["arms"].values():
            self.assertIn(arm["condition_id"], text)
        self.assertIn("全体終了時刻は未確定", text)
        self.assertIn("JST", text)

    def queued_progress_fixture(self, *, reset_measured=True):
        directory = self.root / "logs" / "full"
        directory.mkdir(parents=True)
        jobs = {"full_" + arm: str(self.root / "full" / arm / "attempt-fixture") for arm in ARMS}
        protocol.save(self.root / "status.json", dict(phase="full", dispatch=str(directory), jobs=jobs))
        remaining = {"ce_keep": 3600, "ce_reset": 1800, "weighted_keep": 7200}
        if not reset_measured:
            remaining.pop("ce_reset")
        for arm, seconds in remaining.items():
            protocol.save(directory / ("full_" + arm + ".status.json"),
                          dict(phase="training", successful_updates=50, total_updates=100,
                               remaining_seconds=seconds))

    def test_queued_weighted_reset_eta_uses_reset_speed_and_available_gpu_slots(self):
        self.queued_progress_fixture()
        lines, done = runner.snapshot(self.root, 3, 0)
        text = "\n".join(lines)
        self.assertFalse(done)
        # Reset full duration is 1 h. It starts after 0.5 h on the first free GPU;
        # the already-running 2 h keep job still sets the current-phase finish.
        self.assertIn("現工程の概算残り2.00時間", text)
        self.assertIn("待機条件は同じ履歴方針の実測から推定", text)
        self.assertIn("E1_b12_skip_semft_weighted_reset", text)
        self.assertIn("終了見込み01/01 11:00 JST", text)

    def test_queued_reset_has_no_invented_eta_before_any_reset_arm_is_measured(self):
        self.queued_progress_fixture(reset_measured=False)
        lines, _ = runner.snapshot(self.root, 3, 0)
        text = "\n".join(lines)
        self.assertNotIn("現工程の概算残り", text)
        self.assertIn("GPU待ち／起動待ち", text)

    def summary_fixture(self):
        plan = self.plan()
        trained, evaluated = {}, {}
        support = {key: key + "-same" for key in (
            "samples_sha256", "samples_targets_sha256",
            "activity_assignments_sha256", "validity_support_sha256")}

        def scores(score):
            return dict(groups={g: dict(mIoU=score, class_IoU=[score] * 11,
                                       car_precision=score, car_recall=score)
                                for g in protocol.GROUPS},
                        activity_evaluation=support.copy())

        values = {"ce_keep": (.40, .30), "ce_reset": (None, .25),
                  "weighted_keep": (.46, .32), "weighted_reset": (None, .29)}
        for arm in ARMS:
            train = self.root / "full" / arm
            train.mkdir(parents=True)
            evaluation = self.root / "evaluation" / arm
            evaluation.mkdir(parents=True)
            metadata = plan["arms"][arm]
            training = dict(self.budget(), condition=arm, condition_id=metadata["condition_id"],
                            class_weights=metadata["class_weights"], loss_name=metadata["loss_name"],
                            loss_normalization=metadata["normalization"])
            (train / "checkpoint.pt").write_text(arm)
            protocol.save(train / "training_summary.json", training)
            keep, reset = values[arm]
            policies = {"frame_reset": scores(reset)}
            if keep is not None:
                policies["continuous"] = scores(keep)
            protocol.save(evaluation / "report.json", dict(
                condition=metadata, checkpoint=str(train / "checkpoint.pt"),
                checkpoint_sha256=protocol.sha256_file(train / "checkpoint.pt"),
                training=training, full_validation=dict(policies=policies)))
            trained[arm], evaluated[arm] = train, evaluation
        return plan, trained, evaluated

    def test_four_arm_summary_separates_rebalancing_from_history_training(self):
        plan, trained, evaluated = self.summary_fixture()
        result = runner.summarize(plan, trained, evaluated)
        self.assertEqual(result["study"], plan["study"])
        self.assertEqual(set(result["arms"]), set(ARMS))
        comparisons = result["comparison"]
        for group in protocol.GROUPS:
            self.assertAlmostEqual(comparisons["ce"]["history_gain_pp"][group], 10.)
            self.assertAlmostEqual(comparisons["ce"]["keep_vs_reset_training_pp"][group], 15.)
            self.assertAlmostEqual(comparisons["weighted_ce"]["history_gain_pp"][group], 14.)
            self.assertAlmostEqual(comparisons["weighted_ce"]["keep_vs_reset_training_pp"][group], 17.)
            change = comparisons["weighted_minus_ce_pp"]
            self.assertAlmostEqual(change["keep_primary"][group], 6.)
            self.assertAlmostEqual(change["keep_same_head_reset"][group], 2.)
            self.assertAlmostEqual(change["reset_trained_primary"][group], 4.)
            self.assertAlmostEqual(change["history_gain_pp"][group], 4.)
            self.assertAlmostEqual(change["keep_vs_reset_training_pp"][group], 2.)
        self.assertEqual(result["arms"]["weighted_keep"]["report"]["full_validation"]
                         ["policies"]["continuous"]["groups"]["p00_20"]["class_IoU"], [.46] * 11)

    def test_four_arm_summary_checks_all_targets_and_training_loss_identity(self):
        plan, trained, evaluated = self.summary_fixture()
        path = evaluated["weighted_reset"] / "report.json"
        original = protocol.read(path)
        changed = deepcopy(original)
        changed["full_validation"]["policies"]["frame_reset"]["activity_evaluation"]["samples_targets_sha256"] = "other-targets"
        protocol.save(path, changed)
        with self.assertRaisesRegex(ValueError, "different samples"):
            runner.summarize(plan, trained, evaluated)
        protocol.save(path, original)
        path = trained["weighted_keep"] / "training_summary.json"
        changed = protocol.read(path)
        changed["class_weights"] = [1.] * 11
        protocol.save(path, changed)
        with self.assertRaises(ValueError):
            runner.summarize(plan, trained, evaluated)

    def test_export_preserves_all_class_and_group_scores_without_training_weights(self):
        plan, trained, evaluated = self.summary_fixture()
        summary = runner.summarize(plan, trained, evaluated)
        # An undefined IoU remains missing; it must not be turned into zero.
        summary["arms"]["weighted_keep"]["report"]["full_validation"]["policies"] \
            ["continuous"]["groups"]["p00_20"]["class_IoU"][0] = None
        with redirect_stdout(io.StringIO()):
            runner.write_comparison_tables(self.root, summary)
        with (self.root / "comparison.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)  # Six inference readouts, six activity groups.
        self.assertEqual({r["group"] for r in rows}, set(protocol.GROUPS))
        self.assertEqual({r["condition_id"] for r in rows},
                         {arm["condition_id"] for arm in plan["arms"].values()})
        selected = next(r for r in rows if r["condition_id"] == plan["arms"]["weighted_keep"]["condition_id"]
                        and r["readout"] == "continuous" and r["group"] == "p00_20")
        self.assertEqual(selected["IoU_background_percent"], "")
        self.assertAlmostEqual(float(selected["IoU_road_percent"]), 46.)
        self.assertAlmostEqual(float(selected["car_precision_percent"]), 46.)
        self.assertEqual(len([key for key in selected if key.startswith("IoU_")]), 11)

    def execute_fixture(self, *, fail_evaluation=False, smoke_only=False):
        (self.root / "env" / "bin").mkdir(parents=True)
        (self.root / "env" / "bin" / "python").write_text("fixture")
        calls = []
        monitor = Mock()

        def dispatch(arguments, plan, phase, lock_fd, trained=None):
            calls.append(phase)
            protocol.save(arguments.output / "status.json", dict(phase=phase))
            if phase == "evaluation" and fail_evaluation:
                raise RuntimeError("evaluation did not finish")
            return {arm: self.root / phase / arm for arm in ARMS}

        with patch.object(runner, "ROOT", self.root):
            argv = ["--class-weight-study"] + (["--smoke-only"] if smoke_only else [])
            arguments = runner.configure(runner.parser().parse_args(argv))
            with patch.object(runner.subprocess, "run"), \
                    patch.object(runner.subprocess, "Popen", return_value=monitor) as launched, \
                    patch.object(runner, "dispatch", side_effect=dispatch), \
                    patch.object(runner, "summarize", return_value=dict(study=self.plan()["study"])), \
                    patch.object(runner, "write_comparison_tables"), \
                    redirect_stdout(io.StringIO()):
                if fail_evaluation:
                    with self.assertRaisesRegex(RuntimeError, "evaluation did not finish"):
                        runner.execute(arguments, self.plan())
                else:
                    self.assertEqual(runner.execute(arguments, self.plan()), 0)
            command = launched.call_args.args[0]
        return arguments.output, calls, command

    def test_completion_is_published_only_after_all_training_and_evaluation_phases(self):
        output, calls, monitor = self.execute_fixture()
        self.assertEqual(calls, ["smoke", "full", "evaluation"])
        self.assertTrue((output / "_SUCCESS").is_file())
        self.assertEqual(protocol.read(output / "status.json")["phase"], "complete")
        self.assertIn("--class-weight-study", monitor)

    def test_failed_evaluation_never_publishes_parent_success(self):
        output, calls, _ = self.execute_fixture(fail_evaluation=True)
        self.assertEqual(calls, ["smoke", "full", "evaluation"])
        self.assertFalse((output / "_SUCCESS").exists())
        self.assertEqual(protocol.read(output / "status.json")["phase"], "failed")

    def test_smoke_only_does_not_launch_training_or_evaluation(self):
        output, calls, _ = self.execute_fixture(smoke_only=True)
        self.assertEqual(calls, ["smoke"])
        self.assertFalse((output / "_SUCCESS").exists())
        self.assertEqual(protocol.read(output / "status.json")["phase"], "smoke_complete")


if __name__ == "__main__":
    unittest.main()
