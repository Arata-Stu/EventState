import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from event_state.dense.protocol import digest, load_protocol, sha256_file
from tools import skip_depth_comparison as comparison
from tools.placement_depth_comparison import baseline_record


class SkipDepthComparisonTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.weights = "a" * 64

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def make_arm(self, dataset, condition, source):
        root = self.root / condition
        name = f"{dataset}_{condition}"
        head = root / "heads" / name / "stages"
        head.mkdir(parents=True)
        (head / "_SUCCESS").write_text("complete\n")
        best = head / "best.pt"
        best.write_text(f"fake head for {name}")
        checkpoint = root / "step_00099999.pt"
        checkpoint.write_text(f"fake backbone for {name}")
        protocol = load_protocol(dataset + "_f3")
        identity = dict(protocol_sha256=digest(protocol), head_sha256=sha256_file(best),
                        backbone_sha256=sha256_file(checkpoint), task="depth", role="val",
                        feature="stages", state_policy="continuous")
        config = dict(comparison.RECIPE, backbone_sha256=identity["backbone_sha256"],
                      protocol=protocol, protocol_sha256=identity["protocol_sha256"],
                      decoder_initialization_sha256=self.weights, normalization_audit={"status": "declared"},
                      low_activity_metric="pixel_fraction", low_activity_threshold=0.01)
        self.write(head / "config.json", config)
        self.write(root / "run.json", dict(weights=self.weights, conditions={name: identity["backbone_sha256"]}))
        label = f"{condition} E1 Encoder＋LSTM（h蒸留）"
        activity = dict(copy.deepcopy(source), condition_label=label,
                        activity_manifest=dict(manifest_sha256=source["manifest_sha256"]))
        report = {**identity, **{key: config[key] for key in (
            "protocol", "minimum", "maximum", "scale_alignment", "selection", "geometry",
            "normalization_audit", "low_activity_metric", "low_activity_threshold")}}
        report.update(units="meters", metric_aggregation="valid-pixel pooled; lower errors are better",
                      samples_targets_sha256=source["samples_targets_sha256"],
                      validity_sha256=source["validity_sha256"], activity_evaluation=activity,
                      depth_frame_metric_protocol=source["depth_frame_metric_protocol"],
                      metrics={"all": copy.deepcopy(activity["groups"]["all"]["metrics"])},
                      metrics_frame_mean_f3={"all": copy.deepcopy(activity["groups"]["all"]["metrics_frame_mean_f3"])})
        path = head / "activity_continuous.json"
        self.write(path, report)
        if dataset == "dsec":
            score = dict(role="public_val", window_ms=None, model=identity, mean_sequence_mae_px=2.0,
                         sequences={seq: dict(frames=10, valid_pixels=100, mae_px=2.0)
                                    for seq in protocol["splits"]["val"]})
            self.write(head / "disparity_val.json", score)
        return SimpleNamespace(root=root, name=name, label=label, head=head, checkpoint=checkpoint,
                               path=path, report=report)

    def control(self, dataset, condition, arm):
        activity = arm.report["activity_evaluation"]
        activity_index = SimpleNamespace(identity=activity["activity_manifest"],
                                         groups=[group for group in activity["groups"] if group != "all"])
        return comparison.load_control(dataset=dataset, condition=condition, baseline_root=arm.root,
                                       checkpoint=arm.checkpoint, weights_sha256=self.weights,
                                       activity_index=activity_index, label=arm.label)

    def pair(self, dataset, skip):
        source = copy.deepcopy(baseline_record(dataset))
        condition = comparison.SKIP_CONTROLS[skip]
        control = self.make_arm(dataset, condition, source)
        arm = self.make_arm(dataset, skip, source)
        job = dict(dataset=dataset, name=arm.name, label=arm.label,
                   head=str(arm.head), backbone=str(arm.checkpoint), activity_report=str(arm.path),
                   skip_control=self.control(dataset, condition, control))
        result = dict(condition=arm.label, activity_groups=arm.report["activity_evaluation"]["groups"])
        if dataset == "dsec":
            result["mae_px"] = 2.0
        return job, result, arm

    def test_matched_pooled_frame_and_disparity_deltas(self):
        for dataset, condition in zip(("dsec", "m3ed"), comparison.FINAL_SKIP_SUITE):
            with self.subTest(dataset=dataset):
                job, result, arm = self.pair(dataset, condition)
                result["activity_groups"]["p00_20"]["metrics"]["mae"] += 1.25
                result["activity_groups"]["p00_20"]["metrics_frame_mean_f3"]["mae"] -= 0.75
                self.write(arm.path, arm.report)
                if dataset == "dsec":
                    path = arm.head / "disparity_val.json"
                    disparity = json.loads(path.read_text())
                    for row in disparity["sequences"].values():
                        row["mae_px"] += 0.5
                    disparity["mean_sequence_mae_px"] = result["mae_px"] = 2.5
                    self.write(path, disparity)
                restored_job = json.loads(json.dumps(job, allow_nan=False))
                summary = comparison.attach_skip_comparison(restored_job, result)["comparison_to_no_skip"]
                self.assertEqual(summary["conditions"]["no_skip"], comparison.SKIP_CONTROLS[condition])
                self.assertEqual(summary["matched_hashes"].keys(), {"manifest_sha256", *comparison.HASHES})
                self.assertEqual(summary["groups"].keys(), result["activity_groups"].keys())
                self.assertAlmostEqual(summary["groups"]["p00_20"]["pooled_mae_m"]["delta_m"], 1.25)
                self.assertAlmostEqual(summary["groups"]["p00_20"]["frame_mean_mae_m"]["delta_m"], -0.75)
                self.assertEqual(summary["groups"]["all"]["pooled_mae_m"]["delta_m"], 0)
                if dataset == "dsec":
                    self.assertEqual(summary["disparity_mae_px"], dict(no_skip=2.0, skip=2.5, delta_px=0.5))
                else:
                    self.assertNotIn("disparity_mae_px", summary)

    def test_loads_frame_metric_sibling_when_original_is_pooled_only(self):
        arm = self.make_arm("m3ed", "E1", baseline_record("m3ed"))
        sibling = arm.head / "activity_continuous_frame_mean.json"
        self.write(sibling, arm.report)
        legacy = copy.deepcopy(arm.report)
        legacy.pop("depth_frame_metric_protocol")
        self.write(arm.path, legacy)
        control = self.control("m3ed", "E1", arm)
        self.assertEqual(control["provenance"]["activity_report"], str(sibling))
        self.assertEqual(json.loads(arm.path.read_text()), legacy)

    def test_wrong_backbone_receipt_head_and_disparity_are_rejected(self):
        arm = self.make_arm("dsec", "E1", baseline_record("dsec"))
        for relative, key, value in (
            ("run.json", "weights", "wrong"),
            ("run.json", "conditions", {arm.name: "wrong"}),
            ("heads/dsec_E1/stages/config.json", "epochs", 49),
            ("heads/dsec_E1/stages/config.json", "seed", False),
            ("heads/dsec_E1/stages/activity_continuous.json", "head_sha256", "wrong"),
            ("heads/dsec_E1/stages/disparity_val.json", "window_ms", 10),
        ):
            with self.subTest(key=key):
                path = arm.root / relative
                original = path.read_text()
                self.write(path, dict(json.loads(original), **{key: value}))
                with self.assertRaises(ValueError):
                    self.control("dsec", "E1", arm)
                path.write_text(original)

    def test_gt_digests_group_support_protocol_and_disparity_support_are_required(self):
        job, result, arm = self.pair("dsec", "E1_b12_skip")
        original = copy.deepcopy(arm.report)
        for field in (*comparison.HASHES, "depth_frame_metric_protocol", "sequence_frames", "metrics_frame_mean_f3"):
            with self.subTest(field=field):
                report = copy.deepcopy(original)
                activity = report["activity_evaluation"]
                if field == "sequence_frames":
                    activity["groups"]["p80_100"][field] = {"unexpected": 1}
                elif field == "metrics_frame_mean_f3":
                    activity["groups"]["p80_100"][field]["mae"] = None
                else:
                    activity[field] = "f" * 64
                    if field in report and field != "depth_frame_metric_protocol":
                        report[field] = activity[field]
                self.write(arm.path, report)
                result["activity_groups"] = activity["groups"]
                with self.assertRaises(ValueError):
                    comparison.attach_skip_comparison(job, result)
        self.write(arm.path, original)
        result["activity_groups"] = original["activity_evaluation"]["groups"]
        path = arm.head / "disparity_val.json"
        disparity = json.loads(path.read_text())
        next(iter(disparity["sequences"].values()))["frames"] += 1
        self.write(path, disparity)
        with self.assertRaisesRegex(ValueError, "disparity support"):
            comparison.attach_skip_comparison(job, result)
