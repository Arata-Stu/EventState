"""Exercise the catalog, launch and resume path without model or video dependencies."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from event_state.evaluation import m3ed_readouts as backend
from event_state.evaluation.m3ed_readout_features import SPACES, calibrate
from tools import render_m3ed_readout_review as review
from tools.placement_gpu import semantic_worker_gpus


class ReviewTests(unittest.TestCase):
    def test_plan_no_io_and_follow_dispatch(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()) as stream:
            out = Path(folder).resolve() / "test"
            review.main(["--output", str(out)])
            self.assertFalse(out.exists())
            self.assertIn("car_urban_day_rittenhouse", stream.getvalue())
            self.assertIn("car_urban_day_ucity_small_loop", stream.getvalue())
            with patch.object(review, "launch_and_follow", return_value=7) as follow:
                self.assertEqual(review.main(["--follow", "--output", str(out), "--gpus", "1,2"]), 7)
            cmd, log = follow.call_args.args
            self.assertIn("--execute", cmd)
            self.assertNotIn("--follow", cmd)
            self.assertEqual(log, out.with_suffix(".log"))
            self.assertIn("1,2", cmd)

    def test_guard_activity_and_pca_timeline(self):
        plan = dict(dataset="m3ed", task="semantic", activity_manifest_sha256="a")
        with self.assertRaisesRegex(ValueError, "activity manifest"):
            review.input_identity(plan, dict(activity_manifest_sha256="b"), "stored", None)
        self.assertEqual(SPACES["E1_h"], ("E1_h", "E1_reset"))
        self.assertEqual(tuple(k for keys in SPACES.values() for k in keys), tuple(review.CONDITIONS))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            calibrate([], 2)
        with self.assertRaisesRegex(ValueError, "in order"):
            calibrate([(1, None, {}, None)], 2)

    def test_dispatch_both_reuse_and_detect_tampering(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            out = Path(folder).resolve()
            a = SimpleNamespace(output=out, gpus=("0", "1"), rgb_order="swap-rb")
            sequences, _ = review.eligible_sequences("m3ed", "semantic")
            scenes = {seq: dict(id="m3ed_semantic_" + seq, sequence=seq, frames=2,
                                start_us=100, end_us=135, timestamps_us=[100, 120], duration_us=35)
                      for seq in sequences}
            plan = dict(dataset="m3ed", task="semantic", scenes=list(scenes.values()), activity_manifest_sha256="a")
            ident = review.input_identity(plan, dict(activity_manifest_sha256="a"), a.rgb_order, None)
            batches = []

            def dispatch(jobs, gpus, *, worker_command, on_complete, **kw):
                self.assertEqual(gpus, ("0", "1"))
                batches.append([item["name"] for item in jobs])
                for job in jobs:
                    seq = job["name"]
                    scene = scenes[seq]
                    result = out / "result.json"
                    cmd = worker_command(job, out / "status", result)
                    self.assertIn("--worker-result", cmd)
                    proc = out / "proc" / "123"
                    proc.mkdir(parents=True, exist_ok=True)
                    (proc / "cmdline").write_bytes(b"\0".join(os.fsencode(x) for x in cmd))
                    (proc / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=1\0")
                    self.assertEqual(semantic_worker_gpus(proc.parent), {"1"})
                    src = out / "prepared" / seq
                    (src / "aligned_rgb").mkdir(exist_ok=True, parents=True)
                    (src / "aligned_rgb/100.png").touch()
                    review.save(src / "metadata.json", {})
                    model = SimpleNamespace(prepared_root=src.parent, close=lambda: None)

                    def render(_, __, ___, dest, identity, status):
                        self.assertEqual(identity, ident)
                        review.save(dest / "projection.json", {"fit": True})
                        (dest / "comparison.mp4").write_bytes(b"mock")
                        with (dest / "frames.csv").open("w", newline="") as stream:
                            writer = csv.writer(stream)
                            writer.writerow(review.COLUMNS)
                            writer.writerows([[100, 0, 1, 10, 100000], [120, .00002, 0, 20, 0]])
                        return dict(original_frames=2, prediction_frames=2, rgb_frames=1, target_frames=1)

                    with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1"),
                          patch.object(backend, "ReadoutBackend", return_value=model),
                          patch.object(review, "select_recording", return_value=(scene, None, [{"timestamp": 100}])),
                          patch.object(review, "validate_activity_source"), patch.object(review, "render", render)):
                        review.main(cmd[3:])
                    on_complete(seq, review.read(result))

            with (patch.object(review, "run_parallel", dispatch), (out / ".lock").open("a") as lock,
                  patch("event_state.evaluation.comparison_timing.verify_video_timestamps")):
                review.execute(a, plan, ident, lock)
                self.assertTrue((out / "_SUCCESS").is_file())
                html = (out / "index.html").read_text()
                self.assertTrue(all(seq in html for seq in sequences))
                self.assertIn("E1 Encoder＋LSTM", html)
                self.assertIn("R/B交換", html)
                self.assertIn("E0 Encoder", html)
                review.execute(a, plan, ident, lock)
                self.assertEqual(batches, [list(sequences)])
                next((out / sequences[0]).rglob("frames.csv")).write_text("tampered")
                review.execute(a, plan, ident, lock)
                self.assertEqual(batches[-1], [sequences[0]])
                with self.assertRaisesRegex(ValueError, "Inputs"):
                    review.execute(a, plan, dict(ident, rgb_order="stored"), lock)
