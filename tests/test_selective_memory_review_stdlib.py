"""Exercise the replay protocol, archived clocks and portable index without ML packages."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from event_state.evaluation import selective_memory_review as replay
from tools import render_selective_memory_review as review


ARCHIVE = review.RECORDS / "20261209_sequence_retention_plan_received.json"
if not ARCHIVE.is_file():
    ARCHIVE = review.SOURCE_PLAN


class ReviewTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.rows = {}
        for key, label in review.LABELS.items():
            name = f"m3ed_{key}_w1"
            path = self.root / name / "checkpoints" / "step_00099999.pt"
            path.parent.mkdir(parents=True)
            path.write_text(key)
            self.rows[name] = dict(condition=key, label=label, checkpoint=str(path),
                                   checkpoint_sha256=review.sha256_file(path),
                                   training_summary=dict(successful_updates=99999, world_size=1,
                                       optimizer_attempts=100000, optimizer_skips=1, input_frames_seen=6400000))
        self.summary = self.root / "summary.json"
        review.save(self.summary, self.rows)
        (self.root / "_SUCCESS").touch()
        self.args = SimpleNamespace(summary=self.summary, source_plan=ARCHIVE, rgb_order="swap-rb",
                                    teacher_source="auto", font=None, output=self.root / "review", gpus=("2",))
        self.plan = review.resolve_plan(self.args, preview=True)
        self.scenes = {s["sequence"]: s for s in self.plan["scenes"]}

    def test_matched_training_only(self):
        self.assertEqual(tuple(review.checkpoints(self.summary, check_files=True)), ("E0", "E1", "M1", "M2"))
        Path(self.rows["m3ed_M2_w1"]["checkpoint"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "outside this run or changed"):
            review.checkpoints(self.summary, check_files=True)
        self.rows["m3ed_M1_w1"]["training_summary"]["successful_updates"] = 100
        review.save(self.summary, self.rows)
        with self.assertRaisesRegex(ValueError, "Training summary"):
            review.checkpoints(self.summary, check_files=False)
        self.args.summary = self.root / "typo.json"
        with self.assertRaises(FileNotFoundError):
            review.resolve_plan(self.args, preview=True)

    def test_anchored_times_and_support(self):
        self.assertEqual([s["frames"] for s in self.scenes.values()], [1516, 1001])
        for seq, scene in self.scenes.items():
            self.assertEqual(scene["intervention"], "none")
            marks = replay.landmarks(scene)
            self.assertEqual(marks[500]["filename"], "hold_15s.png")
            self.assertEqual(marks[126]["relative_s"], .04)
            self.assertEqual(1250 in marks, seq == review.UCITY)
            first = replay.teacher_frame(scene, 0)
            self.assertEqual(first["frame_index"], 6314 if seq == review.UCITY else 6269)
            self.assertEqual(first["previous_timestamp"], first["timestamp"] - 40000)
            rows = []
            for stamp in scene["timestamps_us"]:
                label = replay.phase(scene, stamp)
                rows.append(dict(phase=label, relative_s=(stamp - scene["q1_start_us"]) / 1e6,
                                 activity_group="Q1" if label == "low" else "Q2", M1_delta=.25))
            groups = replay.summarize(rows, ("M1_delta",))
            self.assertEqual(groups["low"]["frames"], scene["q1_frames"])
            self.assertEqual(groups["before"]["frames"], 126)
            self.assertEqual(groups["hold_5_20"], dict(frames=375, mean=dict(M1_delta=.25)))
            self.assertEqual(groups["late_40_end"]["frames"], 266 if seq == review.UCITY else 0)
            self.assertIsNone(groups["Q5"]["mean"])

    def test_warmup_and_no_onset_reset(self):
        scene = dict(sequence="a", warmup_frames_before_start=2, frames=3, timestamps_us=[3, 4, 5],
                     window_start_us=[2, 3, 4], q1_start_us=3, q1_end_us=4)
        frames = [dict(sequence_name="a", frame_index=i, previous_timestamp=i-1, timestamp=i,
                       event_count=i) for i in range(1, 7)]
        activity = SimpleNamespace(lookup=lambda seq, t: dict(previous_timestamp=t-1, event_count=t,
                                   group="p00_20" if t == 4 else "p60_80"))
        backend = Mock()
        progress = SimpleNamespace(inputs=iter)
        def run(stream):
            return list(replay.aligned_inputs(scene, stream, activity, backend, progress))
        self.assertEqual([i for i, *_ in run(frames)], [0, 1, 2])
        self.assertEqual([c.kwargs["emit"] for c in backend.step.call_args_list], [False]*2 + [True]*3)
        backend.reset.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            run(frames[:4])
        with self.assertRaisesRegex(ValueError, "activity manifest"):
            run([dict(frames[0], frame_index=2)])
        with self.assertRaisesRegex(ValueError, "assignment changed"):
            scene["q1_start_us"] = 2
            run(frames)

    def test_verified_resume_portable_links_and_tampering(self):
        out = self.args.output
        out.mkdir()
        digest = review.canonical_sha256(self.plan)
        for seq, scene in self.scenes.items():
            run = out / seq / "render-001"
            run.mkdir(parents=True)
            for name in review.artifacts(scene):
                (run / name).touch()
            review.save(run / "metrics.json", dict(sequence=seq))
            with (run / "frames.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                fields = list(replay.stats_keys())
                if seq == review.UCITY:
                    fields += ["roi_" + k for k in fields]
                writer.writerow(["source_timestamp_us", "event_count", "window_us", "event_rate_hz", *fields])
                for t in scene["timestamps_us"]:
                    writer.writerow([t, 1, 40000, 25, *([.1] * len(fields))])
            review.save(run / "manifest.json", dict(plan_sha256=digest,
                        files={name: review.sha256_file(run / name) for name in review.artifacts(scene)}))
            (run / "_SUCCESS").touch()
        review.save(out / "plan.json", self.plan)
        with (patch.object(review, "run_parallel") as launch,
              patch.object(review, "resolve_plan", return_value=self.plan),
              patch.object(review, "verify_video_timestamps") as verify):
            review.execute(self.args, self.plan, None)
            self.assertTrue((out / "_SUCCESS").is_file())
            launch.assert_not_called()
            self.assertEqual(verify.call_count, 2)
            (run / "hold_15s.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                review.execute(self.args, self.plan, None)
            self.assertFalse((out / "_SUCCESS").exists())
        page = (out / "index.html").read_text()
        self.assertNotIn(str(out), page)
        self.assertNotIn("__REVIEW_DATA__", page)
        self.assertIn('render-001/hold_45s.png', page)
        self.assertIn('"roi_M2_delta":[0.1', page)
        self.assertIn('"roi_E1_cos":[0.1', page)
        self.assertIn("seekFrame(mark.index)", page)
        self.assertEqual(set(review.read(out / "summary.json")["episodes"]), set(self.scenes))

    def test_follow_forwards_display_and_teacher_options_independently(self):
        with patch.object(review, "launch_and_follow") as launch:
            review.main(["--follow", "--gpus", "2", "--output", str(self.args.output),
                         "--rgb-order", "stored", "--teacher-source", "cache"])
        command, logfile = launch.call_args.args
        self.assertIn("--execute", command)
        self.assertEqual(command[command.index("--teacher-source") + 1], "cache")
        self.assertEqual(command[command.index("--rgb-order") + 1], "stored")
        self.assertEqual(command[command.index("--gpus") + 1], "2")
        self.assertEqual(logfile, self.root / "review.log")


if __name__ == "__main__":
    unittest.main()
