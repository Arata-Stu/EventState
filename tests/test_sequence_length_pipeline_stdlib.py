"""Portable orchestration, budget and resource-isolation checks."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import run_sequence_length as pipeline
from tools.placement_gpu import PROJECT, semantic_worker_gpus


class PipelineTests(unittest.TestCase):
    def test_plan_has_three_conditions_and_isolated_outputs(self):
        a = pipeline.parser().parse_args([])
        config = pipeline.configuration(a)
        self.assertEqual(config["datasets"], ["m3ed"])
        self.assertEqual(len(config["conditions"]), 3)
        self.assertEqual(config["frames_per_update"], 64)
        self.assertFalse(config["mask_enabled"])
        self.assertEqual(config["cross_weight"], 0)
        other = pipeline.configuration(pipeline.parser().parse_args(["--tag", "20261208_retry"]))
        for name in ("root", "smoke_root", "stage1_root", "semantic_root", "scratch"):
            self.assertNotEqual(config[name], other[name])
        for name in ("source_root", "baseline_smoke_root", "baseline_stage1_root", "baseline_semantic_root"):
            self.assertEqual(config[name], other[name])

    def test_only_intended_arguments_reach_stage1_and_semantic_launchers(self):
        from tools.run_sequence_length_stage1 import parser as stage1_parser
        from tools.run_sequence_length_semantic import parser as semantic_parser
        a = pipeline.parser().parse_args(["--gpus", "2,1", "--tag", "contract"])
        config = pipeline.configuration(a)
        for phase in ("smoke", "full"):
            command = pipeline.stage1_command(a, config, phase)
            parsed = stage1_parser().parse_args(command[3:])
            self.assertTrue(parsed.execute)
            self.assertEqual(parsed.stage, phase)
            self.assertEqual(parsed.steps, 10000)
            self.assertEqual(parsed.smoke_steps, 99)
            self.assertEqual(parsed.baseline_stage1_root, Path(config["baseline_stage1_root"]))
            self.assertEqual(parsed.source_root, Path(config["source_root"]))
        command = pipeline.semantic_command(a, config)
        parsed = semantic_parser().parse_args(command[3:])
        self.assertTrue(parsed.execute)
        self.assertEqual(parsed.steps, 10000)
        self.assertEqual(parsed.baseline_semantic_root, Path(config["baseline_semantic_root"]))
        self.assertEqual(parsed.statistics, Path(config["statistics_dir"]) / "m3ed_common.json")
        self.assertNotIn("--cross-weight", command)

    def test_invalid_tag_budget_and_duplicate_dataset_are_rejected(self):
        for arguments in (("--tag", "../escape"), ("--steps", "1"), ("--smoke-steps", "0"),
                          ("--datasets", "m3ed", "m3ed"), ("--interval", "61"), ("--num-workers", "-1")):
            with self.assertRaises(ValueError):
                pipeline.configuration(pipeline.parser().parse_args(arguments))

    def fixture(self, root):
        (root / "env/bin").mkdir(parents=True)
        (root / "env/bin/python").touch()
        a = pipeline.parser().parse_args(["--execute"])
        return a, pipeline.configuration(a)

    def test_success_requires_both_stage1_phases_and_semantic(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "ROOT", Path(tmp)):
            a, config = self.fixture(Path(tmp))
            calls = []
            def run(command, **kwargs):
                calls.append(command)
                self.assertFalse((Path(config["root"]) / "_SUCCESS").exists())
                if "pytest" in command:
                    self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
                    self.assertIn("tests/test_sequence_length_server.py", command)
                if "--execute" in command:
                    key = "--output-root" if "--stage" in command else "--output"
                    directory = Path(command[command.index(key) + 1])
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "_SUCCESS").touch()
            with patch.object(pipeline, "_run", side_effect=run), patch.object(pipeline.subprocess, "Popen") as monitor:
                self.assertEqual(pipeline.execute(a, config), 0)
                monitor.return_value.terminate.assert_called_once()
            self.assertTrue((Path(config["root"]) / "_SUCCESS").is_file())
            self.assertEqual(sum("--execute" in command for command in calls), 3)
            self.assertEqual(sum("--preflight" in command for command in calls), 2)

    def test_missing_final_marker_stops_before_downstream(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "ROOT", Path(tmp)):
            a, config = self.fixture(Path(tmp))
            calls = []
            with patch.object(pipeline, "_run", side_effect=lambda command, **kw: calls.append(command)), \
                    patch.object(pipeline.subprocess, "Popen"):
                with self.assertRaisesRegex(RuntimeError, "Stage 1 smoke"):
                    pipeline.execute(a, config)
            self.assertFalse((Path(config["root"]) / "_SUCCESS").exists())
            self.assertFalse(any("run_sequence_length_semantic.py" in str(command) for command in calls))
            state = json.loads((Path(config["root"]) / "status.json").read_text())
            self.assertEqual(state["phase"], "failed")

    def test_preflight_failure_is_visible_without_starting_workers(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "ROOT", Path(tmp)):
            a, config = self.fixture(Path(tmp))
            with patch.object(pipeline, "_run", side_effect=ValueError("source mismatch")), \
                    patch.object(pipeline.subprocess, "Popen") as monitor:
                with self.assertRaisesRegex(ValueError, "source mismatch"):
                    pipeline.execute(a, config)
                monitor.assert_not_called()
            self.assertEqual(json.loads((Path(config["root"]) / "status.json").read_text())["phase"], "failed")

    def test_smoke_only_never_trains_full_or_semantic(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "ROOT", Path(tmp)):
            a, config = self.fixture(Path(tmp))
            a.smoke_only = True
            calls = []
            def run(command, **kwargs):
                calls.append(command)
                if "--execute" in command:
                    directory = Path(config["smoke_root"])
                    directory.mkdir(parents=True)
                    (directory / "_SUCCESS").touch()
            with patch.object(pipeline, "_run", side_effect=run), patch.object(pipeline.subprocess, "Popen"):
                self.assertEqual(pipeline.execute(a, config), 0)
            self.assertEqual(sum("--execute" in command for command in calls), 1)
            self.assertFalse((Path(config["root"]) / "_SUCCESS").exists())

    def test_cpu_phases_reserve_the_assigned_physical_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, name in enumerate(("run_sequence_length_stage1.py", "run_sequence_length_semantic.py")):
                process = root / str(100 + index)
                process.mkdir()
                argv = [b"python", str(PROJECT / "tools" / name).encode(), b"--worker-result", b"result.json"]
                (process / "cmdline").write_bytes(b"\0".join(argv) + b"\0")
                (process / "environ").write_bytes(f"CUDA_VISIBLE_DEVICES={index}\0".encode())
            self.assertEqual(semantic_worker_gpus(root), {"0", "1"})

    def test_all_sequence_arms_are_valid_final_layer_history_controls(self):
        from tools.evaluate_b3_skip_history import validate_skip_scales
        from tools.placement_conditions import PLACEMENT_BLOCKS, placement_label
        for condition in pipeline.CONDITIONS:
            self.assertEqual(PLACEMENT_BLOCKS[condition], (12,))
            self.assertIn("E1 Encoder＋LSTM（h蒸留）", placement_label(condition))
            validate_skip_scales({"learned_skip_scales": {"12": -.7}, "learned_skip_scale": -.7}, condition)
            with self.assertRaises(ValueError):
                validate_skip_scales({"learned_skip_scales": {"3": -.7}}, condition)


if __name__ == "__main__":
    unittest.main()
