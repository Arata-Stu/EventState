"""Portable M3ED readout and artifact checks. No model weights or Torch required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from event_state.evaluation import m3ed_readouts as replay
from tools import run_encoder_only_semantic as study


class ReadoutTests(unittest.TestCase):
    def test_only_h_keeps_history_and_both_h_branches_share_current_z(self):
        class Encoder:
            def encode_event(self, x):
                return x + 1

        class Recurrent:
            def __init__(self):
                self.calls = []

            def encode_event(self, x):
                return x * 2

            def update_state(self, z, previous):
                self.calls.append((z, previous))
                value = z + (previous or 0)
                return value, value

        models = {"E0": Encoder(), "E1": Recurrent()}
        for _ in range(2):
            first, state = replay._readouts(models, 3, None)
            self.assertEqual(first, {"E0_z": 4, "E1_z": 6, "E1_h": 6, "E1_reset": 6})
            second, state = replay._readouts(models, 1, state)
            self.assertEqual(second, {"E0_z": 2, "E1_z": 2, "E1_h": 8, "E1_reset": 2})
            self.assertEqual(state, 8)
            self.assertEqual(models["E1"].calls[-4:], [(6, None), (6, None), (2, 6), (2, None)])

    def test_predict_reuses_the_h_head_only_for_reset(self):
        backend = object.__new__(replay.ReadoutBackend)
        backend.device = SimpleNamespace(type="cpu")
        backend.heads = {k: MagicMock() for k in ("E0_z", "E1_z", "E1_h")}
        inputs = {k: MagicMock() for k in (*backend.heads, "E1_reset")}
        with patch.dict("sys.modules", {"torch": MagicMock()}):
            masks = backend.predict(inputs)
            self.assertEqual(set(inputs), set(masks))
            self.assertEqual({k: head.call_count for k, head in backend.heads.items()},
                             {"E0_z": 1, "E1_z": 1, "E1_h": 2})
            inputs.pop("E1_z")
            with self.assertRaisesRegex(ValueError, "three readouts"):
                backend.predict(inputs)

    def test_target_does_not_carry_over_a_previous_pseudo_label(self):
        backend = object.__new__(replay.ReadoutBackend)
        backend.labeled = {"seq": {10, 30}}
        backend.targets = Mock()
        self.assertEqual(backend.expected_gt_frames("seq"), 2)
        self.assertIsNone(backend.target("seq", 20))
        backend.targets.get.assert_not_called()
        backend.targets.get.return_value = None
        with self.assertRaisesRegex(ValueError, "Missing pseudo-label"):
            backend.target("seq", 30)

    def test_sources_require_the_evaluated_heads_and_matching_encoder_only_receipt(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            outputs = root / "outputs"
            stage = outputs / "stage1_joined_baseline_full_20261107"
            refs = study.reference_rows()
            split = study.load_common("m3ed")["splits"]
            config = dict(seed=0, split_manifest="tools/manifests/m3ed_semantic_common_v1.yaml",
                          num_classes=11, in_channels=384, head_type="linear", loss="ce", precision="fp16",
                          batch_size=8, learning_rate=2e-4, weight_decay=.05, horizontal_flip_probability=.5,
                          ignore_index=255, label_size=[352, 640], epochs=50, validate_every=5,
                          evaluation_role="validation", training_sequences=split["train"],
                          validation_sequences=split["val"])

            def weights(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(str(path).encode())
                return study.sha256_file(path)

            for condition, feature in (("E0", "z"), ("E1", "h")):
                path = stage / f"m3ed_{condition}_w1/checkpoints/step_00099999.pt"
                checkpoint = dict(checkpoint=str(path), backbone_sha256=weights(path))
                head = outputs / "stage2_m3ed_semantic_linear_20261109" / condition / feature / "best.pt"
                refs["m3ed", condition]["head_sha256"] = weights(head)
                study.save(head.parent / "config.json", dict(config, feature=feature))

            ref = refs["m3ed", "E1"]
            previous = dict(source="review", e1_reference=dict(manifest="manifest.json",
                            backbone_sha256=checkpoint["backbone_sha256"], head_sha256=ref["head_sha256"]))
            args = SimpleNamespace(output=outputs / "stage2_encoder_only_semantic_20261206")
            directory = args.output / "m3ed_E1/run-good"
            z = directory / "z/best.pt"
            provenance = dict(encoder_only=True, readout="encoder_only_z", backbone_sha256=checkpoint["backbone_sha256"])
            activity = dict(ref, activity_manifest=dict(manifest_sha256=ref["manifest_sha256"]),
                            condition_label=study.label("E1"), head_sha256=weights(z))
            study.save(z.parent / "config.json", dict(config, feature="z", **provenance))
            study.save(z.parent / "activity_groups.json",
                       dict(feature="z", role="validation", mIoU=ref["groups"]["all"]["metrics"]["mIoU"],
                            activity_evaluation=activity, **provenance))
            (directory / "_SUCCESS").touch()
            receipt = study.verified_result(args, "m3ed", "E1", checkpoint, ref, directory.name)
            study.save(directory.parent / "verified.json", receipt)
            with patch.object(study, "reference_rows", return_value=refs), patch.object(replay, "_read", return_value=previous):
                sources = replay.resolve_sources(root)
                self.assertEqual(set(sources["heads"]), {"E0_z", "E1_z", "E1_h"})
                self.assertEqual(sources["heads"]["E1_z"]["head_sha256"], activity["head_sha256"])
                self.assertEqual(sources["heads"]["E1_h"]["head_sha256"], ref["head_sha256"])
                self.assertEqual(sources["backbones"]["E0"]["backbone_evidence"], "recipe_and_path_only")
                original = head.read_bytes()
                head.write_bytes(b"wrong h head")
                with self.assertRaisesRegex(ValueError, "Different E1 Semantic head"):
                    replay.resolve_sources(root)
                head.write_bytes(original)
                z.write_bytes(b"wrong encoder-only head")
                with self.assertRaisesRegex(ValueError, "encoder-only Semantic report/head"):
                    replay.resolve_sources(root)


if __name__ == "__main__":
    unittest.main()
