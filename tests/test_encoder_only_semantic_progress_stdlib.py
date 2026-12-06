"""Portable checks for probe identities and honest progress estimates."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import encoder_only_semantic_progress as progress
from tools.placement_gpu import PROJECT, semantic_worker_gpus


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "portable_readout_identity", ROOT / "event_state/segmentation/readout_provenance.py")
identity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(identity)


class ReadoutIdentityTests(unittest.TestCase):
    def test_encoder_identity_is_explicit_and_binds_backbone(self):
        source = dict(encoder_only=True, readout="encoder_only_z",
                      checkpoint_sha256="a" * 64, state_policy="continuous")
        provenance = identity.encoder_only_provenance(source, "z")
        self.assertEqual(provenance, dict(encoder_only=True, readout="encoder_only_z",
                                          backbone_sha256="a" * 64))
        self.assertTrue(identity.matches_encoder_only(source, provenance))
        for key, value in (("encoder_only", False), ("readout", "temporal"),
                           ("checkpoint_sha256", "b" * 64), ("state_policy", "frame")):
            self.assertFalse(identity.matches_encoder_only(dict(source, **{key: value}), provenance))

    def test_legacy_is_compatible_but_mislabeled_or_corrupt_cache_is_rejected(self):
        self.assertEqual(identity.encoder_only_provenance({}, "z"), {})
        valid = dict(encoder_only=True, readout="encoder_only_z",
                     checkpoint_sha256="a" * 64, state_policy="continuous")
        for feature in ("h", "concat", "stages"):
            with self.assertRaises(ValueError):
                identity.encoder_only_provenance(valid, feature)
        for broken in (dict(valid, encoder_only=False), dict(valid, encoder_only=1),
                       dict(valid, checkpoint_sha256="invalid"), dict(valid, state_policy="frame")):
            with self.assertRaises(ValueError):
                identity.encoder_only_provenance(broken, "z")


class ProgressTests(unittest.TestCase):
    def test_new_workers_reserve_gpu_during_cpu_only_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            process = proc / "1234"
            process.mkdir()
            command = [b"python", str(PROJECT / "tools/run_encoder_only_semantic.py").encode(),
                       b"--worker-result", b"result.json"]
            (process / "cmdline").write_bytes(b"\0".join(command) + b"\0")
            (process / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=1\0")
            self.assertEqual(semantic_worker_gpus(proc), {"1"})

    def test_missing_outputs_are_read_only_and_display_all_eight_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "absent"
            lines, done = progress.snapshot(root, 3, 1_800_000_000)
            self.assertFalse(root.exists())
            self.assertFalse(done)
            self.assertEqual(sum(" | " in row for row in lines), 8)
            self.assertIn("0/8", lines[0])
            self.assertIn("暫定", "\n".join(lines))
            self.assertIn("5.2時間", "\n".join(lines))
            self.assertIn("JST", "\n".join(lines))

    def test_completion_needs_matching_receipts_and_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = dict(name="m3ed_E1", condition="E1", dataset="m3ed", label="E1 Encoder＋LSTM（h蒸留）")
            (root / "plan.json").write_text(json.dumps({"jobs": [job]}))
            (root / "_SUCCESS").touch()
            self.assertFalse(progress.snapshot(root, 1, 1_800_000_000)[1])
            directory = root / job["name"]
            directory.mkdir()
            receipt = dict(dataset="m3ed", feature="z", encoder_only=True,
                           readout="encoder_only_z", wall_seconds=100.)
            (directory / "verified.json").write_text(json.dumps(receipt))
            self.assertTrue(progress.snapshot(root, 1, 1_800_000_000)[1])

    def test_past_duration_overrun_never_claims_job_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = dict(name="dsec_E1", condition="E1", dataset="dsec", label="E1 Encoder＋LSTM（h蒸留）")
            (root / "plan.json").write_text(json.dumps({"jobs": [job]}))
            state = root / "logs/dispatch-test"
            state.mkdir(parents=True)
            (state / "dsec_E1.status.json").write_text(json.dumps(
                dict(started_at=100., gpu="0", phase="training", remaining_cache_bytes=0)))
            (state / "dsec_E1.log").write_bytes(b"train: 50%|---| 5/10 [00:05<00:05, 1.00it/s]\r")
            with patch.object(progress, "running", return_value=True):
                lines, done = progress.snapshot(root, 1, 100_000.)
            self.assertFalse(done)
            self.assertIn("全体の終了見込みは再計測待ち", "\n".join(lines))
            self.assertNotIn("概算残り0.0時間", "\n".join(lines))

    def test_completed_z_duration_replaces_h_proxy_for_queued_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [dict(name=f"dsec_{c}", condition=c, dataset="dsec", label=c)
                    for c in ("E1", "E2")]
            (root / "plan.json").write_text(json.dumps({"jobs": jobs}))
            directory = root / "dsec_E1"
            directory.mkdir()
            (directory / "verified.json").write_text(json.dumps(dict(
                feature="z", encoder_only=True, readout="encoder_only_z", dataset="dsec", wall_seconds=1800.)))
            lines, done = progress.snapshot(root, 1, 1_800_000_000)
            self.assertFalse(done)
            self.assertIn("今回完了したzジョブの実測", "\n".join(lines))
            self.assertIn("概算残り0.5時間", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
