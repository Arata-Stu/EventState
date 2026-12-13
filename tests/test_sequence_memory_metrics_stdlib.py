"""Physical time bins and pooled semantic counts without the ML environment."""
from collections import defaultdict
from unittest import TestCase

from event_state.evaluation.sequence_memory_metrics import _diagnostics, _report, summary_lines
from event_state.evaluation.sequence_retention_metrics import CAR_CLASS, ROAD_CLASS, NUM_CLASSES, EpisodeMetrics


def matrix(*, true=0, missed=0, false=0, road=0):
    value = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    value[CAR_CLASS][CAR_CLASS], value[CAR_CLASS][ROAD_CLASS] = true, missed
    value[ROAD_CLASS][CAR_CLASS], value[ROAD_CLASS][ROAD_CLASS] = false, road
    return value


class MemorySummaryTest(TestCase):
    def test_hold_and_late_have_open_left_edges_and_sum_pixel_counts(self):
        frames = [
            (0, matrix(road=2), None),
            (5_000_000, matrix(missed=100), 0.),
            (5_000_001, matrix(true=1), 0.25),
            (6_000_000, None, 1.),
            (20_000_000, matrix(missed=9), None),
            (20_000_001, matrix(true=100), 0.),
            (40_000_000, matrix(false=100), 1.),
            (40_000_001, matrix(false=1, road=2), 1.),
            (40_640_000, matrix(road=7), 0.),
            (41_000_000, matrix(false=4), 0.),
        ]
        policies = ("D0", "D5")
        scene = dict(timestamps_us=[f[0] for f in frames], q1_start_us=0, q1_end_us=40_640_000)
        accumulator = EpisodeMetrics(policies, scene)
        diagnostics = defaultdict(list)
        previous = -1
        for stamp, counts, read in frames:
            record = accumulator.update(stamp, previous, gt_available=counts is not None,
                confusions=dict.fromkeys(policies, counts) if counts else {}, disagreements={},
                valid_pixels=sum(map(sum, counts)) if counts else 0)
            previous = stamp
            values = dict(D0=dict(read=None), D5=dict(read=read))
            diagnostics["all"].append(values)
            diagnostics[record["phase"]].append(values)
            if record["phase"] == "q1":
                diagnostics[record["q1_elapsed_bin"]].append(values)
        report = _report(accumulator, diagnostics, ("read",))
        groups, bins = report["groups"], report["elapsed_bins"]
        self.assertEqual([groups[k]["frames"] for k in ("all", "prefix", "q1", "recovery")], [10, 1, 8, 1])
        self.assertEqual((bins[-1]["end_s"], bins[-1]["frames"]), (40.64, 2))
        self.assertEqual(bins[5]["frames"], 2)
        self.assertIsNone(bins[0]["metrics"]["D0"]["mIoU"])
        hold = groups["hold_5_20"]
        self.assertEqual((hold["frames"], hold["evaluated_frames"], hold["gt_missing_frames"]), (3, 2, 1))
        self.assertEqual(hold["diagnostic_frames"], {"D0": {"read": 0}, "D5": {"read": 2}})
        self.assertEqual(hold["diagnostics"], {"D0": {"read": None}, "D5": {"read": 0.625}})
        metric = hold["metrics"]["D5"]
        self.assertEqual((metric["car_gt_pixels"], metric["car_true_positive_pixels"]), (10, 1))
        self.assertEqual((metric["car_recall"], metric["car_to_road_fraction"]), (.1, .9))
        self.assertEqual((metric["mIoU"], metric["car_IoU"]), (.05, .1))
        self.assertIsNone(metric["car_false_positive_rate"])
        late = groups["late_40_end"]["metrics"]["D5"]
        self.assertEqual((late["noncar_gt_pixels"], late["car_false_positive_rate"]), (10, .1))
        self.assertEqual(groups["recovery"]["metrics"]["D5"]["car_false_positive_rate"], 1.)
        lines = summary_lines(dict(image=report, fixed_car_roi=report), dict(D0="基準", D5="学習済み"))
        self.assertTrue(lines[1].startswith("D5 学習済み"))
        self.assertIn("固定車体ROI", lines[1])
        self.assertIn("車→道路 90.000%", lines[1])
        self.assertIn("回復時 車偽陽性率 100.000%", lines[1])

    def test_short_sequence_has_no_late_interval_and_empty_support_is_na(self):
        scene = dict(timestamps_us=[30_040_000], q1_start_us=0, q1_end_us=30_040_000)
        accumulator = EpisodeMetrics(("D0",), scene)
        accumulator.update(30_040_000, 0, confusions={}, disagreements={}, valid_pixels=0, gt_available=False)
        diagnostics = defaultdict(list)
        for key in ("all", "q1", 30):
            diagnostics[key].append(dict(D0=dict(read=None)))
        report = _report(accumulator, diagnostics, ("read",))
        self.assertNotIn("late_40_end", report["groups"])
        line, = summary_lines(dict(image=report), dict(D0="基準"))
        self.assertIn("全画面", line)
        self.assertIn("車再現率 N/A", line)
        self.assertNotIn("40秒", line)

    def test_inapplicable_diagnostics_are_explicit(self):
        for value in ({}, {"D0": {}}, {"D0": {"read": float("nan")}}, {"D0": {"read": float("inf")}}):
            with self.assertRaises(ValueError):
                _diagnostics(value, ("D0",), ("read",))
        values = {"D0": {"read": None}}
        self.assertEqual(_diagnostics(values, ("D0",), ("read",)), values)
