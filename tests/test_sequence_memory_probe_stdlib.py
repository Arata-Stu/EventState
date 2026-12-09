"""Portable search, artifact, input identity and launcher regression tests."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools.placement_gpu import PROJECT, semantic_worker_gpus

from tools import sequence_memory_protocol as protocol
from tools import probe_sequence_memory as launcher


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.search = dict(min_length=32, max_length=1024, resolution=16, refine=True)

    def row(self, length, status):
        return dict(sequence_length=length, status=status, gpu_name="fixture", device_total_bytes=32*2**30)

    def test_doubling_then_cap_pass_is_no_global_maximum(self):
        values = []
        for length in (32, 64, 128, 256, 512, 1024):
            self.assertEqual(protocol.search_state(values, self.search)["next_length"], length)
            values.append(self.row(length, "ok"))
        final = protocol.search_state(values, self.search)
        self.assertEqual(final["termination"], "tested_cap_passed")
        self.assertIsNone(final["smallest_observed_oom_length"])
        self.assertIsNone(final["next_length"])

    def test_bisection_uses_unobserved_multiples_of16(self):
        values = [self.row(32, "ok"), self.row(64, "ok"), self.row(128, "oom")]
        for length, result in ((96, "ok"), (112, "oom")):
            self.assertEqual(protocol.search_state(values, self.search)["next_length"], length)
            values.append(self.row(length, result))
        final = protocol.search_state(values, self.search)
        self.assertEqual(final["largest_tested_successful_length"], 96)
        self.assertEqual(final["smallest_observed_oom_length"], 112)
        self.assertEqual(final["termination"], "observed_oom_bracket")

    def test_first_oom_has_no_successful_lower_bound(self):
        final = protocol.search_state([self.row(32, "oom")], self.search)
        self.assertEqual(final["termination"], "below_tested_minimum")
        self.assertIsNone(final["largest_tested_successful_length"])

    def test_timeout_error_host_oom_are_not_capacity_observations(self):
        for status in ("timeout", "error", "host_oom"):
            with self.assertRaises(ValueError):
                protocol.search_state([self.row(32, status)], self.search)

    def test_data_length_bound_is_no_oom(self):
        final = protocol.search_state([self.row(32, "ok"), self.row(64, "unsupported_length")], self.search)
        self.assertEqual(final["termination"], "training_input_length_bound")
        self.assertIsNone(final["smallest_observed_oom_length"])

    def test_no_refine_and_non_power_of_two_cap(self):
        s = dict(self.search, max_length=80, refine=False)
        self.assertEqual(protocol.search_state([self.row(32, "ok"), self.row(64, "ok")], s)["next_length"], 80)
        self.assertEqual(protocol.search_state([self.row(32, "ok"), self.row(64, "oom")], s)["termination"], "observed_oom_bracket")

    def test_duplicates_contradictions_and_hardware_drift_fail(self):
        a = self.row(32, "ok")
        for rows in ([a, a], [self.row(32, "oom"), self.row(64, "ok")],
                     [a, dict(self.row(64, "ok"), gpu_name="different")]):
            with self.assertRaises(ValueError):
                protocol.search_state(rows, self.search)


class StreamLayoutTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(stream_policy=protocol.STREAM_POLICY,
            split=dict(train=list(protocol.TRAIN)),
            source=dict(config=dict(training=dict(sampling=dict(stream_segments_per_sequence=2)))))
        self.counts = dict(zip(protocol.TRAIN, (8500, 1500, 4500)))

    def test_low_t_keeps_original_two_segment_input_schedule(self):
        layout = protocol.stream_layout(self.plan, 512, self.counts)
        self.assertTrue(layout["supported"])
        self.assertEqual(layout["segments_per_sequence"], 2)
        self.assertEqual(layout["full_clips_by_sequence"][protocol.TRAIN[1]], 2)

    def test_t1024_falls_back_to_one_and_native_sampler_carries_state(self):
        from event_state.dense.stream_lanes import FullStreamBatchSampler, segments
        length = 1024
        layout = protocol.stream_layout(self.plan, length, self.counts)
        self.assertTrue(layout["supported"])
        self.assertEqual(layout["segments_per_sequence"], 1)
        records = [(name, 1+index*length, length) for name in protocol.TRAIN
                   for index in range(self.counts[name]//length)]
        with self.assertRaisesRegex(ValueError, "too few clips for 2"):
            segments(records, 2)
        groups = segments(records, layout["segments_per_sequence"])
        native = iter(FullStreamBatchSampler(groups, 1, 10000))
        first, second = next(native)[0][0], next(native)[0][0]
        self.assertEqual(records[first][0], records[second][0])
        self.assertEqual(records[second][1]-records[first][1], length)

    def test_insufficient_input_or_no_consecutive_clip_is_not_cuda_oom(self):
        layout = protocol.stream_layout(self.plan, 2048, self.counts)
        self.assertFalse(layout["supported"])
        self.assertIn("one full clip", layout["reason"])
        layout = protocol.stream_layout(self.plan, 1024, {name:1100 for name in protocol.TRAIN})
        self.assertFalse(layout["supported"])
        self.assertIn("state-carry", layout["reason"])

    def test_two_clips_use_one_segment_so_state_carry_remains_measurable(self):
        layout = protocol.stream_layout(self.plan, 1024, {name:2100 for name in protocol.TRAIN})
        self.assertEqual(layout["segments_per_sequence"], 1)
        self.assertTrue(layout["supported"])

    def test_legacy_fixed_parts_are_identified_without_changing_recipe(self):
        self.plan.pop("stream_policy")
        layout = protocol.stream_layout(self.plan, 1024, self.counts)
        self.assertFalse(layout["supported"])
        self.assertEqual(layout["segments_per_sequence"], 2)
        self.assertIn("Fixed source", layout["reason"])

    def test_input_counts_must_cover_exact_common_train(self):
        for counts in ({}, {name:-1 for name in protocol.TRAIN}):
            with self.assertRaises(ValueError):
                protocol.stream_layout(self.plan, 1024, counts)


class IdentityTests(unittest.TestCase):
    def test_prefix_comparison_tolerates_different_skip_counts_not_changed_inputs(self):
        a = dict(sequence_length=32, steps=[dict(inputs=[dict(branch="random", events_sha256="a"),
                                                       dict(branch="stream", events_sha256="b")])])
        b = deepcopy(a)
        b["steps"].append(deepcopy(a["steps"][0]))
        b["steps"][0]["inputs"].reverse()
        self.assertEqual(protocol.compare_input_prefixes([a, b])["compared_attempts"], 1)
        b["steps"][0]["inputs"][0]["events_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "Input tensors"):
            protocol.compare_input_prefixes([a, b])

    def test_verified_trial_budget_hash_and_partial_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan_path = root / "plan.json"
            protocol.save(plan_path, dict(source=dict(checkpoint_sha256="c"),
                measurement=dict(successful_steps=3, max_attempts=12)))
            run = root / "attempt"
            run.mkdir()
            result = dict(status="ok", plan_sha256=protocol.sha256_file(plan_path),
                source_checkpoint_sha256="c", profile="joined", sequence_length=32,
                successful_updates=3, optimizer_attempts=4, optimizer_skips=1,
                frames_per_update=64, input_frames_seen=256)
            protocol.save(run / "result.json", result)
            manifest = dict(study=protocol.STUDY, version=1, profile="joined", sequence_length=32,
                plan_sha256=result["plan_sha256"], files={"result.json":protocol.sha256_file(run/"result.json")})
            protocol.save(run / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                protocol.checked_trial(run, plan_path, "joined", 32)
            (run / "_SUCCESS").touch()
            self.assertEqual(protocol.checked_trial(run, plan_path, "joined", 32)["successful_updates"], 3)
            result["successful_updates"] = 0
            protocol.save(run / "result.json", result)
            with self.assertRaisesRegex(ValueError, "Changed"):
                protocol.checked_trial(run, plan_path, "joined", 32)
            manifest["files"]["result.json"] = protocol.sha256_file(run/"result.json")
            protocol.save(run/"manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "budget"):
                protocol.checked_trial(run, plan_path, "joined", 32)

    def test_cli_plan_needs_no_torch_and_rejects_invalid_lengths(self):
        self.assertEqual(launcher.main(["--plan"]), 0)
        for args in (["--max-length", "31"], ["--min-length", "33"], ["--successful-steps", "1"],
                     ["--timeout-minutes", "nan"], ["--tag", "../unsafe"]):
            with self.assertRaises(ValueError):
                launcher.configure(launcher.parser().parse_args(args))

    def test_existing_output_without_plan_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "unidentified.json"
            artifact.write_text("preserve")
            with self.assertRaises(FileExistsError):
                launcher.execute(SimpleNamespace(output=root, gpus=("0",)), {})
            self.assertEqual(artifact.read_text(), "preserve")
            self.assertFalse((root / "plan.json").exists())

    def test_old_success_is_removed_when_resume_revalidation_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol.save(root / "plan.json", {})
            (root / "_SUCCESS").touch()
            with patch.object(launcher.subprocess, "run", side_effect=RuntimeError("fixture revalidation failed")):
                with self.assertRaisesRegex(RuntimeError, "fixture revalidation"):
                    launcher.execute(SimpleNamespace(output=root, gpus=("0",)), {})
            self.assertFalse((root / "_SUCCESS").exists())
            self.assertEqual(protocol.read(root / "status.json")["phase"], "failed")

    def test_probe_reserves_assigned_gpu_during_cpu_input_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            process = Path(directory) / "1212"
            process.mkdir()
            (process / "cmdline").write_bytes(b"python\0" + str(PROJECT / "tools/probe_sequence_memory_worker.py").encode()
                                               + b"\0--worker-result\0result.json\0")
            (process / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=2\0")
            self.assertEqual(semantic_worker_gpus(process.parent), {"2"})

    def test_status_reports_unknown_total_and_measured_current_eta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = root / "w.status.json"
            protocol.save(status, dict(phase="AdamW", remaining_seconds=60))
            protocol.save(root / "status.json", dict(phase="measuring", worker_statuses={"joined_T32":str(status)}))
            lines, done = launcher.snapshot(root, now=0)
            self.assertFalse(done)
            self.assertTrue(any("JST" in v for v in lines))
            self.assertTrue(any("全体終了時刻は未確定" in v for v in lines))


if __name__ == "__main__":
    unittest.main()
