"""Observation-mask configuration checks without importing Torch on the Mac."""

import ast
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("observation_mask_stdlib", ROOT / "event_state/training/observation_mask.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def config():
    return dict(
        dataset=dict(name="m3ed", sequence_length=16, input_height=32, input_width=32,
                     representation=dict(type="gep_rgb", normalize_mean=[.4, .5, .6], normalize_std=[.2, .3, .4])),
        training=dict(observation_mask=dict(enabled=True), event_dropout=dict(enabled=False)),
        model=dict(event_encoder=dict(in_channels=3)), teacher=dict(patch_size=16),
        loss=dict(kind="cosine_relation", h_distill=dict(enabled=True), z_objective=dict(type="none")),
    )


class ObservationMaskConfigurationTests(unittest.TestCase):
    def test_default_prefix_fits_both_established_clip_lengths(self):
        for clip, prefix in ((8, 3), (16, 11)):
            options = module.observation_mask_options(dict(enabled=True), sequence_length=clip)
            self.assertEqual(clip-options["suffix_windows"]-options["recovery_windows"], prefix)
            self.assertEqual(options["patch_fraction"], .25)
        module.validate_observation_mask_config(config())

    def test_invalid_mask_budget_and_evidence_are_rejected(self):
        changes = dict(enabled="true", probability=float("nan"), patch_fraction=0,
                       suffix_windows=0, recovery_windows=0, min_prefix_windows=1,
                       min_active_pixels=257, min_active_frames=12)
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                module.observation_mask_options(dict(enabled=True, **{key: value}) if key != "enabled"
                                                else {key: value}, sequence_length=16)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            module.observation_mask_options(dict(enabled=True), sequence_length=6)

    def test_unsupported_protocol_or_loss_weight_changes_are_rejected(self):
        changes = (("dataset", "name", "gen1"), ("dataset", "activity_mask", True),
                   ("teacher", "patch_size", 14), ("teacher", "type", "vjepa2_1_vit_base_384"),
                   ("loss", "kind", "scale_event"))
        for group, key, value in changes:
            current = config()
            current[group][key] = value
            with self.subTest(group=group, key=key), self.assertRaises(ValueError):
                module.validate_observation_mask_config(current)
        current = config()
        current["training"]["event_dropout"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "event_dropout"):
            module.validate_observation_mask_config(current)
        current = config()
        current["loss"]["z_objective"]["type"] = "direct_dino"
        with self.assertRaisesRegex(ValueError, "no z objective"):
            module.validate_observation_mask_config(current)
        current = config()
        current["dataset"]["representation"]["normalize_std"][0] = float("inf")
        with self.assertRaisesRegex(ValueError, "normalization"):
            module.validate_observation_mask_config(current)

    def test_training_warm_start_precedes_optimizer_and_evaluation_does_not_load_it(self):
        tree = ast.parse((ROOT / "event_state/training/factory.py").read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        def calls(function, name):
            return sorted(node.lineno for node in ast.walk(function)
                          if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name)
        build = functions["build_runtime"]
        self.assertLess(calls(build, "_build_model")[0], calls(build, "initialize_student")[0])
        self.assertLess(calls(build, "initialize_student")[0], calls(build, "build_optimizer")[0])
        self.assertFalse(calls(functions["build_evaluation_runtime"], "initialize_student"))


if __name__ == "__main__":
    unittest.main()
