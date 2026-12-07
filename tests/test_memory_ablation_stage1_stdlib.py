"""Portable protocol guards; no Torch/Hydra imports or training on the Mac."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from event_state.dense.common_protocol import load_common
from event_state.dense.protocol import digest
from tools.memory_ablation_conditions import CONDITIONS, loss_recipe, mask_recipe
from tools.run_memory_ablation_stage1 import execute, plan, parser, reuse_completed, smoke_health, ROOT

# The training package imports Torch. Load this dependency-free validator alone.
spec = importlib.util.spec_from_file_location("portable_warm_start", ROOT / "event_state/training/warm_start.py")
warm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(warm)


def source_config(dataset="m3ed"):
    protocol = load_common(dataset)
    stats = dict(protocol_sha256=digest(protocol), sequences=protocol["splits"]["train"],
                 normalize_mean=[0., 0., 0.], normalize_std=[1., 1., 1.])
    branch, clip = (4, 8) if dataset == "dsec" else (2, 16)
    return dict(seed=0, dataset=dict(name=dataset, common_stage1=True, sequence_length=clip,
        train_sequences=protocol["splits"]["train"], val_sequences=None, augmentation=dict(enabled=False),
        activity_mask=False, normalization_provenance=stats,
        representation=dict(type="gep_rgb", normalize_mean=stats["normalize_mean"], normalize_std=stats["normalize_std"])),
        model=dict(event_encoder=dict(architecture="dinov3_vits16", in_channels=3, pretrained_init=True),
                   temporal=dict(type="four_stage_lstm", after_blocks=[12], residual_skip=True,
                                 input_dim=384, hidden_dim=384, output_dim=384)),
        loss=dict(h_distill=dict(enabled=True, cosine_weight=1., mse_weight=1.),
                  z_objective=dict(type="none", weight=0.)),
        training=dict(max_steps=99999, validation_enabled=False, batch_size=2 * branch,
                      precision="fp16", gradient_accumulation=1, gradient_clip=1., resume=None,
                      event_dropout=dict(enabled=False), sampling=dict(mode="mixed", batching="joined",
                      random_batch_size=branch, stream_batch_size=branch, random_weight=1., stream_weight=1.,
                      shuffle_sequences=True, stream_segments_per_sequence=1 if dataset == "dsec" else 2)),
        optimizer=dict(type="adamw", lr=.0001), teacher=dict(type="dinov3_vits16", checkpoint="teacher.pt"))


def destination(source):
    current = copy.deepcopy(source)
    current["training"].update(max_steps=10000, initialize_from="step_00099999.pt", initialize_sha256="a" * 64,
                               observation_mask=mask_recipe(CONDITIONS[1]))
    current["loss"].update(kind="cosine_relation", intra_weight=0., cross_weight=0.)
    return current


class MemoryWarmStartTests(unittest.TestCase):
    def test_only_seed0_completed_common_final_skip_is_accepted(self):
        for dataset in ("m3ed", "dsec"):
            source = source_config(dataset)
            self.assertEqual(warm.validate_source_config(source, 99999, dataset), source)
            for section, field, value in (("training", "max_steps", 10000), ("training", "batch_size", 99),
                                           ("dataset", "sequence_length", 99)):
                bad = copy.deepcopy(source)
                bad[section][field] = value
                with self.assertRaises(ValueError):
                    warm.validate_source_config(bad, 99999, dataset)
            for mutate in (lambda c: c.update(seed=1),
                           lambda c: c["model"]["temporal"].update(after_blocks=[3, 6, 9, 12]),
                           lambda c: c["model"]["temporal"].update(residual_skip=False),
                           lambda c: c["loss"]["z_objective"].update(type="direct_dino", weight=1.),
                           lambda c: c["training"]["event_dropout"].update(enabled=True),
                           lambda c: c["training"]["sampling"].update(mode="random"),
                           lambda c: c["dataset"]["train_sequences"].append(load_common(dataset)["splits"]["val"][0])):
                bad = copy.deepcopy(source)
                mutate(bad)
                with self.assertRaises(ValueError):
                    warm.validate_source_config(bad, 99999, dataset)
            with self.assertRaises(ValueError):
                warm.validate_source_config(source, 10000, dataset)

    def test_fresh_optimizer_policy_preserves_input_model_and_teacher(self):
        source = source_config()
        current = destination(source)
        warm.validate_initialization_config(current, source, 99999)
        for mutate in (lambda c: c["training"].update(resume="some.pt"),
                       lambda c: c["optimizer"].update(lr=.001),
                       lambda c: c["model"]["temporal"].update(hidden_dim=768),
                       lambda c: c["teacher"].update(checkpoint="other.pt"),
                       lambda c: c["dataset"]["representation"].update(normalize_std=[2., 2., 2.])):
            bad = copy.deepcopy(current)
            mutate(bad)
            with self.assertRaises(ValueError):
                warm.validate_initialization_config(bad, source, 99999)

    def test_missing_or_changed_digest_is_rejected_before_loading_torch(self):
        current = destination(source_config())
        current["training"]["initialize_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "explicit SHA256"):
            warm.initialize_student(object(), current)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step_00099999.pt"
            path.write_bytes(b"checkpoint fixture")
            current["training"].update(initialize_from=str(path), initialize_sha256="a" * 64)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                warm.initialize_student(object(), current)
        self.assertIsNone(warm.initialize_student(object(), dict(training={})))
        with self.assertRaises(ValueError):
            warm.initialize_student(object(), dict(training=dict(initialize_sha256="a" * 64)))


class MemoryStage1PlanTests(unittest.TestCase):
    def arguments(self, root, *extra):
        root = Path(root)
        return parser().parse_args(["--data-root", str(root / "data"), "--source-root", str(root / "source"),
            "--statistics-dir", str(root / "statistics"), "--teacher-checkpoint", str(root / "teacher.pt"),
            "--output-root", str(root / "output"), *extra])

    def test_default_is_four_matched_m3ed_jobs_and_smoke_restarts_original_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.arguments(tmp)
            smoke = plan(a)
            a.stage = "full"
            full = plan(a)
            self.assertEqual([j["condition"] for j in full], list(CONDITIONS))
            self.assertEqual({j["planned_frames"] for j in full}, {10000 * 4 * 16})
            self.assertEqual({j["initial_checkpoint"] for j in smoke}, {j["initial_checkpoint"] for j in full})
            self.assertTrue(all("step_00099999.pt" in j["initial_checkpoint"] for j in full))
            self.assertEqual([(j["mask_recipe"]["enabled"], j["loss_recipe"]["cross_weight"]) for j in full],
                             [(False, 0.), (True, 0.), (False, 4.), (True, 4.)])
            for job in full:
                self.assertIn("training.resume=null", job["command"])
                self.assertIn("scheduler.warmup_steps=99", job["command"])
                self.assertIn("++model.temporal.after_blocks=[12]", job["command"])
                self.assertIn("++loss.kind=cosine_relation", job["command"])
                self.assertFalse(job["loss_recipe"]["relation_gradient_diagnostics"])
                self.assertTrue(job["source_config"] is None)
            self.assertTrue(all(j["loss_recipe"]["relation_gradient_diagnostics"] for j in smoke))

    def test_explicit_validation_binds_real_source_and_stats_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.arguments(tmp)
            for path in (a.data_root / "m3ed_cache/half_dagr", a.data_root / "m3ed_cache/dinov3_vits16_640x352",
                         a.statistics_dir):
                path.mkdir(parents=True)
            initial = a.source_root / "m3ed_E1_b12_skip_w1/checkpoints/step_00099999.pt"
            initial.parent.mkdir(parents=True)
            initial.write_bytes(b"fixture")
            a.teacher_checkpoint.write_bytes(b"teacher")
            source = source_config()
            stats = dict(source["dataset"]["normalization_provenance"], event_window_us=None, extra_provenance="allowed")
            stats_path = a.statistics_dir / "m3ed_common.json"
            stats_path.write_text(json.dumps(stats))
            jobs = plan(a, check_inputs=True, metadata_loader=lambda p: source)
            self.assertEqual(len({j["initial_checkpoint_sha256"] for j in jobs}), 1)
            self.assertEqual(jobs[0]["initial_checkpoint_sha256"], warm.checkpoint_sha256(initial))
            self.assertEqual(jobs[0]["source_config"], source)
            stats["normalize_mean"] = [1., 1., 1.]
            stats_path.write_text(json.dumps(stats))
            with self.assertRaisesRegex(ValueError, "statistics"):
                plan(a, check_inputs=True, metadata_loader=lambda p: source)

    def test_dsec_and_invalid_prefix_budget_and_custom_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.arguments(tmp, "--datasets", "dsec", "m3ed", "--mask-fraction", ".3",
                               "--mask-suffix-windows", "3", "--mask-recovery-windows", "2")
            jobs = plan(a)
            self.assertEqual(len(jobs), 8)
            self.assertEqual({j["mask_recipe"]["patch_fraction"] for j in jobs}, {.3})
            a.suffix_windows = 7
            with self.assertRaises(ValueError):
                plan(a)
            a.suffix_windows = 3
            a.seed = 1
            with self.assertRaises(ValueError):
                plan(a)

    def test_partial_output_is_preserved_and_receipt_is_reverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.arguments(tmp)
            job = plan(a)[0]
            directory = Path(job["checkpoint"]).parent.parent
            self.assertIsNone(reuse_completed(job))
            directory.mkdir(parents=True)
            partial = directory / "partial.pt"
            partial.write_bytes(b"retain")
            with self.assertRaisesRegex(FileExistsError, "new --output-root"):
                reuse_completed(job)
            self.assertEqual(partial.read_bytes(), b"retain")
            actual = dict(checkpoint_sha256="a" * 64)
            (directory / "verified.json").write_text(json.dumps(actual))
            with patch("tools.run_memory_ablation_stage1.verified_job", return_value=actual):
                self.assertEqual(reuse_completed(job), actual)
            with patch("tools.run_memory_ablation_stage1.verified_job", return_value=dict(checkpoint_sha256="b" * 64)):
                with self.assertRaisesRegex(ValueError, "changed"):
                    reuse_completed(job)

    def test_stale_success_marker_is_removed_before_partial_output_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.arguments(tmp)
            jobs = plan(a)
            a.output_root.mkdir()
            (a.output_root / "plan.json").write_text(json.dumps(jobs))
            marker = a.output_root / "_SUCCESS"
            marker.write_text("stale completion")
            directory = Path(jobs[0]["checkpoint"]).parent.parent
            directory.mkdir()
            partial = directory / "partial.pt"
            partial.write_bytes(b"retain")
            with self.assertRaisesRegex(FileExistsError, "new --output-root"):
                execute(a, jobs, ("0",))
            self.assertFalse(marker.exists())
            self.assertEqual(partial.read_bytes(), b"retain")

    def test_dry_plan_does_not_import_torch_or_create_output(self):
        command = "from tools.run_memory_ablation_stage1 import main; import sys; main(['--stage','full']); assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", command], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("UNVERIFIED", result.stdout)
        self.assertEqual(result.stdout.count("+10000 updates"), 4)

    def write_smoke_log(self, job, *, mask=True, cross=True, nonfinite=False, missing=False):
        logfile = Path(job["checkpoint"]).parent.parent.parent / "logs/dispatch-test" / (job["name"] + ".log")
        logfile.parent.mkdir(parents=True, exist_ok=True)
        cross_value = .01 if cross else 0.
        fields = dict(loss=.1, h_distill_loss=.1, h_base_loss=.09, grad_norm=.2,
                      **{"grad_norm/event_encoder": .1, "grad_norm/temporal": .1},
                      h_projected_base_grad_norm_loss=.01, h_projected_cross_grad_norm_loss=cross_value,
                      h_projected_weighted_cross_grad_norm_loss=cross_value,
                      h_cross_loss=cross_value, h_weighted_cross_loss=cross_value)
        if job["mask_recipe"]["enabled"]:
            fields.update(observation_mask_applied_clip_fraction=.5 if mask else 0.,
                          observation_mask_fraction=.04 if mask else 0.)
        if nonfinite:
            fields["grad_norm"] = float("nan")
        if missing:
            fields.pop("h_projected_cross_grad_norm_loss")
        logfile.write_text("".join(f"[train] step={i} " + " ".join(f"{k}={v}" for k, v in fields.items()) + "\n"
                                   for i in range(1, job["steps"] + 1)))
        return logfile

    def test_smoke_health_requires_actual_observation_mask_and_cross_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = plan(self.arguments(tmp))
            for job in jobs:
                active = job["loss_recipe"]["cross_weight"] > 0
                logfile = self.write_smoke_log(job, cross=active)
                health = smoke_health(job, logfile)
                self.assertEqual(health["mask_exercised"], job["mask_recipe"]["enabled"])
                self.assertEqual(health["cross_exercised"], active)
                self.assertTrue(health["all_logged_metrics_finite"])
            job = jobs[3]
            with self.assertRaisesRegex(ValueError, "never masked"):
                smoke_health(job, self.write_smoke_log(job, mask=False))
            with self.assertRaisesRegex(ValueError, "Cross smoke"):
                smoke_health(job, self.write_smoke_log(job, cross=False))

    def test_smoke_health_rejects_nonfinite_missing_and_incomplete_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = plan(self.arguments(tmp))[3]
            for option in (dict(nonfinite=True), dict(missing=True)):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    smoke_health(job, self.write_smoke_log(job, **option))
            logfile = self.write_smoke_log(job)
            logfile.write_text(logfile.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(ValueError, "one complete train record"):
                smoke_health(job, logfile)


if __name__ == "__main__":
    unittest.main()
