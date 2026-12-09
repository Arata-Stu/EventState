"""Loss-arm routing and matched Semantic/reset comparisons without Torch or GPU data."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_placement_semantic as suite


class RelationSemanticTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.baselines = suite.baseline_results()

    def config(self, condition, intra=10., cross=4.):
        iw, cw = suite.relation_weights(condition, intra, cross)
        return dict(dataset=dict(name="dsec", activity_mask=False), seed=0,
            training=dict(max_steps=99999),
            model=dict(temporal=dict(type="four_stage_lstm", after_blocks=[12], residual_skip=True,
                                    input_dim=384, hidden_dim=384, output_dim=384)),
            loss=dict(kind="cosine_relation", intra_weight=iw, cross_weight=cw, gram_row_chunk_size=128,
                h_distill=dict(enabled=True, cosine_weight=1., mse_weight=1.),
                z_objective=dict(type="none", weight=0.)))

    def test_all_four_arms_require_the_same_base_recipe_and_exact_relation_coefficients(self):
        with patch.object(suite, "audit_common"):
            for condition in suite.RELATION_LOSS_SUITE:
                cfg = self.config(condition, 2., 3.)
                suite.validate_config(cfg, "dsec", condition, intra_weight=2., cross_weight=3.)
                for field, wrong in (("kind", "scale_event"), ("intra_weight", 99.),
                                     ("cross_weight", 99.), ("gram_row_chunk_size", 256)):
                    bad = deepcopy(cfg)
                    bad["loss"][field] = wrong
                    with self.subTest(condition=condition, field=field), self.assertRaises(ValueError):
                        suite.validate_config(bad, "dsec", condition, intra_weight=2., cross_weight=3.)
                bad = deepcopy(cfg)
                bad["dataset"]["activity_mask"] = True
                with self.assertRaisesRegex(ValueError, "activity mask"):
                    suite.validate_config(bad, "dsec", condition, intra_weight=2., cross_weight=3.)

    def test_dry_plan_and_worker_preserve_suite_coefficients_and_output_paths(self):
        with redirect_stdout(io.StringIO()) as out:
            suite.main(["--relation-loss-suite"])
        self.assertEqual(out.getvalue().count("| Semantic | GPU pool 0,1,2"), 8)
        condition = suite.RELATION_LOSS_SUITE[-1]
        with patch.object(suite, "run_worker") as worker:
            suite.main(["--relation-loss-suite", "--conditions", condition, "--datasets", "dsec",
                        "--intra-weight", "2", "--cross-weight", "3", "--worker-result", "worker.json",
                        "--execute"])
        args, ds, actual = worker.call_args.args
        self.assertEqual((ds, actual), ("dsec", condition))
        self.assertEqual(args.stage1_root.name, "stage1_relation_loss_full_20261202")
        self.assertEqual(args.output.name, "stage2_relation_loss_semantic_20261202")
        cmd = suite.worker_command(args, dict(condition=condition, dataset=ds), "s", "r", 18)
        self.assertIn("--relation-loss-suite", cmd)
        self.assertEqual(cmd[cmd.index("--intra-weight")+1], "2.0")
        self.assertEqual(cmd[cmd.index("--cross-weight")+1], "3.0")
        with patch.object(suite, "replacement_control", side_effect=AssertionError("old heads not needed")):
            self.assertEqual(suite.archive_controls(args, [(ds, condition)], self.baselines)[ds, "E1"]["condition"], "E1")
        for flags in (["--skip-placement-suite"], ["--final-skip-suite"], ["--intra-weight", "0"],
                      ["--cross-weight", "nan"], ["--cross-weight", "inf"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                suite.main(["--relation-loss-suite", *flags])

    def test_summary_keeps_heads_and_waits_for_all_histories_and_workers(self):
        a = SimpleNamespace(output=self.root, relation_loss_suite=True, conditions=suite.RELATION_LOSS_SUITE,
                            intra_weight=10., cross_weight=4.)
        histories = {}
        for ds in suite.DATASETS:
            for i, condition in enumerate(suite.RELATION_LOSS_SUITE):
                score = .50 + i * .01
                values = {g: score for g in self.baselines[ds]["groups"]}
                row = dict(condition=condition, dataset=ds, mIoU=values,
                           loss_recipe=suite.relation_recipe(condition, 10., 4.))
                suite.save(self.root / f"{ds}_{condition}/verified.json", row)
                histories[ds, condition] = dict(reset_each_window_mIoU={g: .48 for g in values},
                                                continuous_minus_reset_pp={g: 100*(score-.48) for g in values})
        ready = set()
        def history(_a, ds, row):
            return histories[ds, row["condition"]] if (ds, row["condition"]) in ready else None
        with patch.object(suite, "skip_history", side_effect=history):
            suite.write_summary(a, self.baselines)
            saved = suite.read(self.root / "summary.json")
            self.assertEqual(len(saved["semantic"]), 8)
            self.assertFalse(saved["relation_comparisons"])
            self.assertFalse((self.root / "_SUCCESS").exists())
            ready.add(("dsec", suite.RELATION_LOSS_SUITE[1]))
            suite.write_summary(a, self.baselines)
            self.assertFalse(suite.read(self.root / "summary.json")["relation_comparisons"])
            ready.update(histories)
            suite.write_summary(a, self.baselines, workers_finished=False)
            self.assertFalse((self.root / "_SUCCESS").exists())
            suite.write_summary(a, self.baselines)
        saved = suite.read(self.root / "summary.json")
        self.assertEqual(len(saved["relation_comparisons"]), 8)
        both = saved["relation_comparisons"][f"dsec_{suite.RELATION_LOSS_SUITE[-1]}"]
        self.assertAlmostEqual(both["delta_from_relation_baseline_pp"]["all"], 3.)
        self.assertEqual(both["reset_delta_from_relation_baseline_pp"]["all"], 0.)
        self.assertAlmostEqual(both["history_gain_delta_from_relation_baseline_pp"]["all"], 3.)
        self.assertTrue((self.root / "_SUCCESS").exists())
        bad = self.root / f"dsec_{suite.RELATION_LOSS_SUITE[1]}/verified.json"
        row = suite.read(bad)
        row["loss_recipe"]["intra_weight"] = 9.
        suite.save(bad, row)
        with patch.object(suite, "skip_history", side_effect=history), self.assertRaisesRegex(ValueError, "coefficients differ"):
            suite.write_summary(a, self.baselines)
