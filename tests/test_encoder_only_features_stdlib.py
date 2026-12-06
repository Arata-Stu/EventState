"""Portable guards for stateless z extraction; no Torch imports on the Mac."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


def functions_from(relative, names):
    tree = ast.parse((ROOT / relative).read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names):
        raise AssertionError("Missing guarded source functions")
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
                         names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    namespace = {"json": json, "Path": Path}
    exec(compile(ast.fix_missing_locations(module), str(relative), "exec"), namespace)
    return namespace


guards = functions_from("event_state/dense/common_features.py",
                        {"validate_encoder_only", "encoder_only_identity"})
complete = functions_from("tools/cache_dsec_semantic_features.py", {"_complete"})["_complete"]


class EncoderOnlyGuards(unittest.TestCase):
    def test_supported_final_stage_models_and_e0(self):
        for kind in ("identity", "lstm", "convlstm"):
            guards["validate_encoder_only"]({"model": {"temporal": {"type": kind}}}, ("z",))
        for temporal in ({"type": "four_stage_lstm", "after_blocks": [12]},
                         {"type": "four_stage_lstm", "first_stage": 4}):
            guards["validate_encoder_only"]({"model": {"temporal": temporal}}, ["z"])

    def test_intermediate_memory_is_not_relabelled_as_final_z(self):
        for blocks in ([3], [6], [9], [3, 6, 9, 12], [9, 12]):
            with self.assertRaisesRegex(ValueError, "final-layer-only"):
                guards["validate_encoder_only"]({"model": {"temporal": {
                    "type": "four_stage_lstm", "after_blocks": blocks}}}, ("z",))
        with self.assertRaisesRegex(ValueError, "final-layer-only"):
            guards["validate_encoder_only"]({"model": {"temporal": {
                "type": "four_stage_lstm"}}}, ("z",))

    def test_h_and_concat_cannot_enter_stateless_cache(self):
        config = {"model": {"temporal": {"type": "lstm"}}}
        for keys in ((), ("h",), ("z", "h"), ("stages",)):
            with self.assertRaisesRegex(ValueError, "features z only"):
                guards["validate_encoder_only"](config, keys)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            guards["validate_encoder_only"]({"model": {"temporal": {"type": "unknown"}}}, ("z",))

    def test_encoder_only_and_legacy_cache_are_not_interchangeable(self):
        identity = guards["encoder_only_identity"]
        self.assertEqual(identity(False), {})
        self.assertEqual(identity(True), {"encoder_only": True, "readout": "encoder_only_z"})
        with TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "000001.pt").write_bytes(b"feature fixture")
            legacy = {"format_version": 2, "state_policy": "continuous", "features": ["z"]}

            def save(metadata):
                (root / "metadata.json").write_text(json.dumps(dict(
                    metadata, cached_frame_indices=[1], cached_frame_count=1,
                    missing_labeled_frame_indices=[])))

            save(legacy)
            self.assertTrue(complete(root, legacy, {1}))
            modern = dict(legacy, **identity(True))
            self.assertFalse(complete(root, modern, {1}))
            save(modern)
            self.assertTrue(complete(root, modern, {1}))
            self.assertFalse(complete(root, legacy, {1}))
            bad_readout = dict(modern, readout="temporal")
            save(bad_readout)
            self.assertFalse(complete(root, modern, {1}))


if __name__ == "__main__":
    unittest.main()
