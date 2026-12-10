"""Portable contracts for fixed-final joint Semantic evaluation."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from event_state.evaluation.semantic_joint_evaluation import policies, semantic_metrics, validate_payload
from tools import eval_m3ed_semantic_joint as worker
from tools.semantic_joint_protocol import CLASS_NAMES, make_arms


def payload_plan():
    plan=dict(source=dict(backbone_sha256="a",head_sha256="b"),training=dict(steps=10),
        arms=dict(keep=dict(condition_id="E1_b12_skip_semft_keep")))
    value=dict(stage="full",plan_sha256="plan",condition=dict(policy="keep",id="E1_b12_skip_semft_keep"),
        source_checkpoint_sha256="a",source_head_sha256="b",training=dict(successful_updates=10),
        config=dict(dataset=dict(name="m3ed"),model=dict(temporal=dict(type="four_stage_lstm",after_blocks=[12],residual_skip=True))),
        head_config=dict(feature="h",head_type="linear",in_channels=384,num_classes=11,label_size=[352,640]),
        model=dict(weight=1),head=dict(weight=1))
    return value,plan


class EvaluationTests(unittest.TestCase):
    def test_reset_trained_model_has_only_its_matched_primary_policy(self):
        self.assertEqual(policies("keep"),("continuous","frame_reset"))
        self.assertEqual(policies("reset"),("frame_reset",))
        with self.assertRaises(ValueError):policies("unknown")

    def test_false_positive_rate_remains_defined_after_car_support_vanishes(self):
        matrix=[[0]*11 for _ in range(11)]
        matrix[5][8]=3;matrix[5][5]=1
        result=semantic_metrics(matrix)
        self.assertEqual(result["car_gt_pixels"],0)
        self.assertIsNone(result["car_recall"])
        self.assertEqual(result["noncar_gt_pixels"],4)
        self.assertEqual(result["car_false_positive_pixels"],3)
        self.assertEqual(result["car_false_positive_rate"],.75)
        self.assertEqual(result["car_precision"],0.)

    def test_named_class_metrics_are_unweighted_and_keep_absent_classes_undefined(self):
        matrix=[[0]*11 for _ in range(11)]
        matrix[5][5]=3;matrix[5][8]=1
        matrix[8][8]=2;matrix[8][5]=1
        result=semantic_metrics(matrix)
        self.assertEqual(result["class_names"],list(CLASS_NAMES))
        self.assertAlmostEqual(result["mIoU"],(.6+.5)/2)
        self.assertEqual(result["class_IoU_by_name"]["car"],.5)
        self.assertIsNone(result["class_IoU_by_name"]["building"])
        self.assertEqual(result["per_class"]["car"]["class_id"],8)
        self.assertEqual(result["per_class"]["car"]["gt_pixels"],3)
        self.assertEqual(result["per_class"]["car"]["predicted_pixels"],3)
        self.assertAlmostEqual(result["car_precision"],2/3)
        self.assertAlmostEqual(result["car_recall"],2/3)
        empty=semantic_metrics([[0]*11 for _ in range(11)])
        self.assertIsNone(empty["mIoU"])
        self.assertIsNone(empty["car_precision"])
        self.assertTrue(all(value is None for value in empty["class_IoU_by_name"].values()))

    def test_fixed_final_full_checkpoint_and_both_weight_sets_are_required(self):
        value,plan=payload_plan();validate_payload(value,plan,"keep","plan")
        for mutate in (lambda p:p.update(stage="smoke"),lambda p:p.update(plan_sha256="other"),
            lambda p:p["training"].update(successful_updates=9),lambda p:p["condition"].update(policy="reset"),
            lambda p:p.update(source_head_sha256="wrong"),lambda p:p.update(head={}),
            lambda p:p["config"]["model"]["temporal"].update(after_blocks=[3,6,9,12])):
            bad=deepcopy(value);mutate(bad)
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):validate_payload(bad,plan,"keep","plan")

    def test_each_class_weight_checkpoint_is_bound_to_its_policy_and_loss(self):
        value,plan=payload_plan();plan["arms"]=make_arms(True)
        for key,arm in plan["arms"].items():
            payload=deepcopy(value)
            payload["condition"]=dict(arm=key,policy=arm["policy"],id=arm["condition_id"])
            payload["training"].update(class_weights=list(arm["class_weights"]),
                loss_name=arm["loss_name"],loss_normalization=arm["normalization"])
            validate_payload(payload,plan,key,"plan")
            for field,bad_value in (("class_weights",[2.]*11),
                    ("loss_name","other"),("loss_normalization","valid_pixels_R1S1")):
                bad=deepcopy(payload);bad["training"][field]=bad_value
                with self.subTest(key=key,field=field),self.assertRaises(ValueError):
                    validate_payload(bad,plan,key,"plan")
            bad=deepcopy(payload);bad["condition"]["arm"]="other"
            with self.subTest(key=key,field="arm"),self.assertRaises(ValueError):
                validate_payload(bad,plan,key,"plan")

    def test_source_support_comparison_checks_every_digest(self):
        expected={k:k for k in ("samples_sha256","samples_targets_sha256","activity_assignments_sha256","validity_support_sha256")}
        worker.check_support(dict(support=expected),dict(source=dict(receipt=dict(comparison_hashes=expected))))
        for name in expected:
            changed=dict(expected);changed[name]="different"
            with self.assertRaises(ValueError):worker.check_support(dict(support=changed),dict(source=dict(receipt=dict(comparison_hashes=expected))))

    def test_csv_policy_and_roi_columns_are_explicit_and_distinct(self):
        for condition in ("keep","reset",*make_arms(True)):
            columns=worker.columns(condition)
            self.assertEqual(len(columns),len(set(columns)))
            self.assertIn("onset_reset_before_this_input",columns)
            self.assertIn("frame_reset_roi_car_false_positive_rate",columns)
            self.assertIn("frame_reset_roi_car_precision",columns)
            keep=condition.endswith("keep")
            self.assertEqual("continuous_full_frame_mIoU" in columns,keep)
            self.assertEqual("onset_reset_roi_car_recall" in columns,keep)

    def test_progress_has_scheduler_reservation_and_current_phase_eta(self):
        ticks=iter((0.,30.,31.))
        progress=worker.Progress(None,100,"fixture")
        with patch.object(worker.time,"time",side_effect=lambda:next(ticks)),patch("builtins.print"):
            progress.report("loading",force=True)
            progress.completed=10;progress.report("full validation native inference",force=True)
            progress.completed=20
            with patch.object(worker,"save") as saved:
                progress.path="status.json";progress.report("full validation native inference",force=True)
                value=saved.call_args.args[1]
        self.assertEqual(value["remaining_cache_bytes"],0)
        self.assertEqual(value["remaining_seconds"],8.)


if __name__=="__main__":unittest.main()
