"""Pure-Python checks for support, onset timing and confusion-count aggregation."""

import ast
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from event_state.evaluation.sequence_retention_metrics import (
    CLASS_NAMES, NUM_CLASSES, CAR_CLASS, ROAD_CLASS, EpisodeMetrics, metrics_from_confusion, validate_roi,
)


def matrix(*cells):
    value = [[0]*NUM_CLASSES for _ in range(NUM_CLASSES)]
    for target, prediction, count in cells:
        value[target][prediction] = count
    return value


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.condition = "E1_b12_skip_seq16"
        self.keys = [self.condition+"_"+mode for mode in ("z", "h_keep", "h_onset_reset")]
        self.scene = dict(timestamps_us=[0, 1_000_000, 2_000_000, 3_000_000],
                          q1_start_us=0, q1_end_us=2_000_000)

    def test_class_ids_match_existing_semantic_label_order_without_importing_torch(self):
        source = Path(__file__).resolve().parents[1] / "event_state/segmentation/data.py"
        for node in ast.parse(source.read_text()).body:
            if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=="DSEC_SEMANTIC_11_CLASSES" for t in node.targets):
                self.assertEqual(CLASS_NAMES, ast.literal_eval(node.value))
                break
        else:
            self.fail("Existing class order was not found")
        self.assertEqual((CAR_CLASS,ROAD_CLASS),(8,5))

    def test_car_iou_recall_and_car_to_road_use_gt_row_and_explicit_support(self):
        value = metrics_from_confusion(matrix((8,8,6),(8,5,3),(8,1,1),(5,8,2),(5,5,8)))
        self.assertEqual(value["car_recall"], .6)
        self.assertEqual(value["car_to_road_fraction"], .3)
        self.assertEqual(value["car_IoU"], .5)
        self.assertEqual(value["supports"]["car_gt"],10)
        self.assertEqual(value["supports"]["car_predicted"],8)
        self.assertEqual(value["supports"]["car_union"],12)
        self.assertEqual(value["evaluated_pixels"],20)

    def test_missing_support_is_none_and_false_positive_car_is_not_hidden(self):
        empty = metrics_from_confusion(matrix())
        self.assertIsNone(empty["mIoU"])
        self.assertIsNone(empty["car_IoU"])
        self.assertIsNone(empty["car_recall"])
        self.assertIsNone(empty["car_to_road_fraction"])
        false_car = metrics_from_confusion(matrix((5,8,4)))
        self.assertEqual(false_car["car_IoU"],0)
        self.assertIsNone(false_car["car_recall"])
        self.assertEqual(false_car["supports"]["car_gt"],0)

    def test_invalid_shape_negative_fractional_and_boolean_counts_are_rejected(self):
        for value in ([], [[0]*10]*11, matrix((8,8,-1)), matrix((8,8,.5)), matrix((8,8,True))):
            with self.subTest(value=value), self.assertRaises(ValueError):
                metrics_from_confusion(value)

    def test_right_closed_onset_bins_and_phases_match_native_input_intervention(self):
        episode = EpisodeMetrics(self.keys,self.scene)
        for index,stamp in enumerate(self.scene["timestamps_us"]):
            episode.update(stamp, stamp-1_000_000,
                confusions={key:matrix((8,8,2)) for key in self.keys},
                disagreements={self.condition:index%2},valid_pixels=2)
        report=episode.summary()
        self.assertEqual(report["groups"]["prefix"]["frames"],1)
        self.assertEqual(report["groups"]["q1"]["frames"],2)
        self.assertEqual(report["groups"]["recovery"]["frames"],1)
        self.assertEqual([row["frames"] for row in report["elapsed_bins"]],[1,1])
        self.assertEqual(report["elapsed_bins"][0]["interval"],"(start_s,end_s]")
        disagreement=report["groups"]["all"]["keep_onset_reset_disagreement"][self.condition]
        self.assertEqual(disagreement["different_pixels"],2)
        self.assertEqual(disagreement["total_pixels"],8)
        self.assertEqual(disagreement["fraction"],.25)

    def test_confusion_counts_are_aggregated_before_iou_not_frame_iou_means(self):
        scene=dict(timestamps_us=[1,2],q1_start_us=0,q1_end_us=2)
        episode=EpisodeMetrics(self.keys,scene)
        for stamp,confusion,pixels in ((1,matrix((8,8,1)),1),(2,matrix((8,5,9)),9)):
            episode.update(stamp,stamp-1,confusions={key:confusion for key in self.keys},
                           disagreements={self.condition:0},valid_pixels=pixels)
        value=episode.summary()["groups"]["q1"]["metrics"][self.keys[0]]
        self.assertEqual(value["car_IoU"],.1)
        self.assertNotEqual(value["car_IoU"],.5)
        self.assertEqual(value["evaluated_pixels"],10)

    def test_missing_gt_keeps_time_support_without_fabricating_scores(self):
        scene=dict(timestamps_us=[1,2],q1_start_us=0,q1_end_us=2)
        episode=EpisodeMetrics(self.keys,scene)
        episode.update(1,0,confusions={},disagreements={},valid_pixels=0,gt_available=False)
        episode.update(2,1,confusions={key:matrix() for key in self.keys},
                       disagreements={self.condition:0},valid_pixels=0,gt_available=True)
        group=episode.summary()["groups"]["q1"]
        self.assertEqual(group["frames"],2)
        self.assertEqual(group["gt_available_frames"],1)
        self.assertEqual(group["evaluated_frames"],0)
        self.assertIsNone(group["metrics"][self.keys[0]]["mIoU"])
        self.assertIsNone(group["keep_onset_reset_disagreement"][self.condition]["fraction"])

    def test_mismatched_support_missing_readout_disagreement_and_incomplete_timeline_fail(self):
        for flags in (dict(confusions={self.keys[0]:matrix()}),
                      dict(confusions={key:matrix((8,8,1)) for key in self.keys},valid_pixels=2),
                      dict(disagreements={self.condition:2},valid_pixels=0),
                      dict(valid_pixels=1,gt_available=False)):
            episode=EpisodeMetrics(self.keys,self.scene)
            args=dict(confusions={key:matrix() for key in self.keys},disagreements={},valid_pixels=0)
            args.update(flags)
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                episode.update(0,-1,**args)
        episode=EpisodeMetrics(self.keys,self.scene)
        with self.assertRaises(ValueError):episode.summary()
        self.assertEqual(episode.summary(require_complete=False)["status"],"partial")
        with self.assertRaises(ValueError):
            episode.update(1,0,confusions={},disagreements={},valid_pixels=0,gt_available=False)

    def test_fixed_roi_is_half_open_and_must_stay_inside_native_image(self):
        self.assertEqual(validate_roi([0,0,640,352],640,352),(0,0,640,352))
        for roi in ((1,2,1,3),(-1,0,10,10),(0,0,641,352),(0,0,1.5,2),(0,0,True,2)):
            with self.assertRaises(ValueError):validate_roi(roi,640,352)

    def test_roi_cli_resolution_is_read_only_and_requires_completed_unique_artifact(self):
        from tools.summarize_sequence_retention_roi import resolve_predictions, main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            directory=root/"ucity"/"render-001"
            directory.mkdir(parents=True)
            source=directory/"predictions.h5"
            source.write_bytes(b"synthetic file; do not import HDF5 for resolution")
            with self.assertRaisesRegex(ValueError,"completed, verified"):
                resolve_predictions(root,"ucity")
            (directory/"_SUCCESS").touch()
            (directory/"manifest.json").write_text(json.dumps(dict(study="sequence_retention_review",version=1,
                episode_id="ucity",scene={},files={"predictions.h5":hashlib.sha256(source.read_bytes()).hexdigest()})))
            self.assertEqual(resolve_predictions(root,"ucity"),source.resolve())
            for episode in ("..","../ucity"):
                with self.assertRaises(ValueError):resolve_predictions(root,episode)
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                main(["--help"])


if __name__=="__main__":unittest.main()
