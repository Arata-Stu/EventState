"""D5 playback clock, provenance and saved chart alignment without CUDA."""
import csv
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from event_state.evaluation import d5_video as video
from tools import eval_sequence_memory as runner


class D5VideoTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.scene = dict(id="ucity", sequence=video.UCITY, frames=3, q1_start_us=100000,
                          q1_end_us=180000, reset_input_us=140000, duration_us=120000,
                          end_us=220000, timestamps_us=[100000, 140000, 180000],
                          window_start_us=[60000, 100000, 140000])
        self.identity = dict(labels=runner.LABELS, video=dict(font=None, rgb_order="swap-rb"))

    def fixture(self, scene):
        path = self.root / scene["id"]
        path.mkdir()
        for filename in video.video_files(scene):
            (path / filename).touch()
        scopes = ["image", "fixed_car_roi"] if scene["sequence"] == video.UCITY else ["image"]
        with (path / "frames.csv").open("w", newline="") as f:
            table = csv.writer(f)
            cols = [f"{scope}_{policy}_{k}" for scope in scopes for policy in video.SHOWN
                    for k in video.METRICS + video.GATES]
            table.writerow(["source_timestamp_us", "window_start_us", "event_count", *cols])
            for index, stamp in enumerate(scene["timestamps_us"]):
                values = [None if index == 0 and col.endswith(video.METRICS) else
                          2.5 if col.endswith("age_s") else .5 if col.startswith("fixed") else .2 for col in cols]
                table.writerow([stamp, stamp - 40000, 4, *values])
        return path

    def test_follow_keeps_video_separate_and_teacher_off(self):
        with patch.object(runner, "launch_and_follow", return_value=0) as launch:
            runner.main(["--follow", "--d5-video", "--rgb-order", "stored", "--gpus", "1,2"])
        command, log = launch.call_args.args
        self.assertIn("--d5-video", command)
        self.assertNotIn("--teacher-source", command)
        self.assertNotIn("--event-only", command)
        self.assertIn("1,2", command)
        self.assertIn("stored", command)
        self.assertIn(str(runner.ROOT / "outputs/sequence_memory_train_20261213/controller.pt"), command)
        self.assertEqual(log.name, "d5_video_20261215.log")
        for opts in (["--reseed-onset"], ["--occupancy", ".02"], ["--teacher-source", "cache"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                runner.main(["--plan", "--d5-video", *opts])

    def test_video_clock_gaps_and_reference(self):
        folder = self.fixture(self.scene)
        prior = self.root / "prior"
        prior.mkdir()
        (prior / "_SUCCESS").touch()
        (prior / "comparison.txt").write_text("original\n")
        runner.save(prior / "summary.json", dict(labels=runner.LABELS, episodes={
            "ucity": dict(files={"frames.csv": runner.sha256_file(folder / "frames.csv")})}))
        with patch.object(video, "verify_video_timestamps") as verify, redirect_stdout(StringIO()):
            data = video.video_entry(self.root, self.scene)
            verify.assert_called_once_with(folder / "comparison.mp4", self.scene["timestamps_us"], 220000)
            self.assertEqual(data["rates_hz"], [100, 100, 100])
            self.assertEqual(data["memory"]["roi_D5_car_recall"], [None, .5, .5])
            self.assertEqual(data["memory"]["D1_car_false_positive_rate"], [None, .2, .2])
            self.assertEqual(data["memory"]["D5_age_s"], [2.5] * 3)
            self.assertNotIn("D1_write", data["memory"])
            check = video.publish_review(self.root, [self.scene], self.identity, prior, "original")
            self.assertTrue(check["same_inputs"] and check["same_displayed_metrics"])
            self.assertEqual(check["same_frame_tables"], {"ucity": True})
            check = video.publish_review(self.root, [self.scene], self.identity, prior, "changed")
            self.assertFalse(check["same_displayed_metrics"])
        page = (self.root / "index.html").read_text()
        self.assertNotIn(str(self.root), page)
        self.assertIn("ucity/comparison.mp4", page)
        self.assertIn('"roi_D5_car_recall":[null,0.5,0.5]', page)
        self.assertIn("再推論時の値", page)
        self.assertNotIn("__REVIEW_DATA__", page)

    def test_only_ucity_has_fixed_region_and_reject_drift(self):
        scene = dict(self.scene, id="r", sequence="car_urban_day_rittenhouse")
        self.fixture(scene)
        with patch.object(video, "verify_video_timestamps"):
            data = video.video_entry(self.root, scene)
            self.assertFalse(any(k.startswith("roi_") for k in data["memory"]))
            with self.assertRaisesRegex(ValueError, "timestamps"):
                video.video_entry(self.root, dict(scene, window_start_us=[0, 100000, 140000]))
        for invalid in ("nan", "-0.1", "1.2", ""):
            with self.assertRaises(ValueError):
                video._series([{"v": invalid}], "v", "past_weight")

    def test_video_and_stills_bound_to_worker_receipt(self):
        folder = self.fixture(self.scene)
        (folder / "metrics.json").touch()
        (folder / "_SUCCESS").touch()
        hashes = runner.artifact_hashes(folder, self.scene, self.identity)
        self.assertIn("comparison.mp4", hashes)
        self.assertEqual(set(runner.artifact_hashes(folder, self.scene, {})), {"metrics.json", "frames.csv"})
        (folder / "comparison.mp4").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            runner.collect(folder, self.scene, self.identity, dict(scene="ucity", files=hashes))


if __name__ == "__main__":
    unittest.main()
