"""Portable checks for reuse receipts, honest ETAs and visible worker output."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import sequence_length_progress as progress
from tools.sequence_length_conditions import CONDITIONS


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic artifact")
    return str(path)


class ProgressTests(unittest.TestCase):
    def setUp(self):
        progress.OBSERVATIONS.clear()

    def pipeline(self, parent):
        root = parent / "sequence_length_test"
        cfg = dict(study="sequence_length", tag="test", datasets=["m3ed"], conditions=list(CONDITIONS),
                   steps=10000, smoke_steps=99)
        for key, directory in (("smoke_root", "smoke"), ("stage1_root", "full"), ("semantic_root", "semantic"),
                               ("baseline_smoke_root", "old_smoke"), ("baseline_stage1_root", "old_full"),
                               ("baseline_semantic_root", "old_semantic")):
            cfg[key] = str(parent / directory)
        save(root / "pipeline.json", cfg)
        return root, cfg

    def stage(self, directory, condition, target, *, reuse=False):
        name = f"m3ed_{condition}_w1"
        checkpoint = file(directory / name / f"checkpoints/step_{target:08d}.pt")
        job = dict(name=name, dataset="m3ed", condition=condition, steps=target, checkpoint=checkpoint)
        row = dict(dataset="m3ed", condition=condition, global_step=target, checkpoint=checkpoint)
        if reuse:
            source_root = directory.parent / (directory.name + "_source")
            source_receipt = source_root / "m3ed_E1_b12_skip_mem_base_w1/verified.json"
            save(source_receipt, dict(row, condition="E1_b12_skip_mem_base"))
            source_plan = source_root / "plan.json"
            save(source_plan, [dict(job, condition="E1_b12_skip_mem_base")])
            file(source_root / "_SUCCESS")
            proof = dict(path=checkpoint, source_condition="E1_b12_skip_mem_base", receipt=str(source_receipt),
                         receipt_sha256=sha(source_receipt), plan=str(source_plan), plan_sha256=sha(source_plan))
            job["reused_from"] = row["reused_from"] = proof
        save(directory / name / "verified.json", row)
        return job, row

    def semantic(self, directory, condition, feature, *, reuse=False, seconds=None):
        target = directory / f"m3ed_{condition}_{feature}"
        row = dict(dataset="m3ed", condition=condition, feature=feature,
                   mIoU={group: .4 for group in progress.GROUPS},
                   head=file(target / "head.pt"), report=file(target / "report.json"))
        if feature == "z":
            row.update(encoder_only=True, readout="encoder_only_z")
        else:
            row.update(history=dict(state_policy="reset_each_window"), history_path=file(target / "history.json"))
        if seconds is not None:
            row["wall_seconds"] = seconds
        if reuse:
            source = directory.parent / "semantic_source"
            receipt = source / f"m3ed_E1_b12_skip_mem_base_{feature}/verified.json"
            save(receipt, dict(row, condition="E1_b12_skip_mem_base"))
            inputs = source / "inputs.json"
            save(inputs, dict(study="memory_ablation_semantic"))
            file(source / "_SUCCESS")
            row["reused_from"] = dict(study="memory_ablation_semantic", condition="E1_b12_skip_mem_base",
                semantic_root=str(source), receipt=str(receipt), receipt_sha256=sha(receipt),
                inputs=str(inputs), inputs_sha256=sha(inputs), success_marker=str(source / "_SUCCESS"))
        save(target / "verified.json", row)
        return row

    def test_absent_study_is_read_only_and_lists_all_three_conditions_and_six_heads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sequence_length_unstarted"
            lines, done = progress.snapshot(root, 3, 1_800_000_000)
            text = "\n".join(lines)
            self.assertFalse(root.exists())
            self.assertFalse(done)
            self.assertEqual(sum(line.startswith("  Stage 1 ") for line in lines), 6)
            self.assertEqual(sum(line.startswith("  Semantic ") for line in lines), 6)
            self.assertIn("0/3", lines[0]); self.assertIn("0/6", lines[0])
            self.assertIn("h＋同一head履歴reset", text)
            self.assertIn("再利用は照合待ち（未確定）", text)
            self.assertIn("全体終了時刻は未確定", text)
            for condition in CONDITIONS:
                self.assertIn(condition, text)

    def test_markers_and_summary_cannot_replace_missing_worker_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            for name in ("smoke_root", "stage1_root", "semantic_root"):
                file(Path(cfg[name]) / "_SUCCESS")
            file(root / "_SUCCESS")
            save(Path(cfg["semantic_root"]) / "summary.json", dict(semantic={"fake": {"complete": True}}))
            self.assertFalse(progress.snapshot(root, 3, 1_800_000_000)[1])

    def test_reuse_needs_unchanged_source_receipt_plan_and_success_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            stage = Path(cfg["stage1_root"])
            job, row = self.stage(stage, CONDITIONS[0], 10000, reuse=True)
            save(stage / "plan.json", [job])
            lines, done = progress.snapshot(root, 3, 1_800_000_000)
            text = "\n".join(lines)
            self.assertFalse(done)
            self.assertIn("Stage 1 full 1/3（再利用1、未完了2）", text)
            self.assertIn("追加実行0・残時間から除外", text)
            self.assertIn("checkpoint実体: " + job["checkpoint"], text)
            marker = Path(job["reused_from"]["receipt"]).parent.parent / "_SUCCESS"
            marker.unlink()
            self.assertIn("Stage 1 full 0/3", "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0]))
            file(marker)
            Path(job["reused_from"]["plan"]).write_text("[]")
            self.assertIn("Stage 1 full 0/3", "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0]))

    def test_semantic_reuse_needs_original_inputs_and_all_history_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            stage = Path(cfg["semantic_root"])
            self.semantic(stage, CONDITIONS[0], "z", reuse=True, seconds=100)
            h = self.semantic(stage, CONDITIONS[0], "h", reuse=True, seconds=200)
            text = "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0])
            self.assertIn("Semantic z/h・履歴 2/6（再利用2、未完了4）", text)
            Path(h["history_path"]).unlink()
            self.assertIn("Semantic z/h・履歴 1/6", "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0]))
            Path(h["reused_from"]["inputs"]).write_text("{}")
            self.assertIn("Semantic z/h・履歴 0/6", "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0]))

    def test_complete_requires_all_phases_artifacts_and_parent_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            for field, target in (("smoke_root", 99), ("stage1_root", 10000)):
                stage = Path(cfg[field])
                jobs = [self.stage(stage, c, target, reuse=c == CONDITIONS[0])[0] for c in CONDITIONS]
                save(stage / "plan.json", jobs)
                file(stage / "_SUCCESS")
            semantic = Path(cfg["semantic_root"])
            for c in CONDITIONS:
                for feature in ("z", "h"):
                    self.semantic(semantic, c, feature, reuse=c == CONDITIONS[0])
            file(semantic / "_SUCCESS")
            self.assertFalse(progress.snapshot(root, 3, 1_800_000_000)[1])
            file(root / "_SUCCESS")
            self.assertTrue(progress.snapshot(root, 3, 1_800_000_000)[1])
            Path(cfg["stage1_root"], f"m3ed_{CONDITIONS[2]}_w1/checkpoints/step_00010000.pt").unlink()
            self.assertFalse(progress.snapshot(root, 3, 1_800_000_000)[1])

    def test_mem_base_wall_clock_is_preferred_and_seq32_proxy_is_qualified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            base = Path(cfg["baseline_stage1_root"])
            job, row = self.stage(base, "E1_b12_skip_mem_base", 10000)
            save(base / job["name"] / "verified.json", dict(row, wall_seconds=20000))
            file(base / "_SUCCESS")
            with patch.object(progress, "training_proxies", return_value={"m3ed": 999}):
                text = "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0])
            self.assertIn("既存mem_baseの壁時計実測", text)
            self.assertIn("T32は未実測、速度保証なし", text)
            self.assertIn("概算残り5.56時間", text)
            self.assertNotIn("概算残り2775", text)

    def test_semantic_mem_base_duration_includes_reset_and_supersedes_generic_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            base = Path(cfg["baseline_semantic_root"])
            self.semantic(base, "E1_b12_skip_mem_base", "h", seconds=1800)
            self.semantic(base, "E1_b12_skip_mem_base", "z", seconds=900)
            file(base / "_SUCCESS")
            text = "\n".join(progress.snapshot(root, 3, 1_800_000_000)[0])
            self.assertIn("既存mem_baseの同読み出し壁時計実測", text)
            self.assertIn("概算残り0.50時間", text)
            self.assertNotIn("履歴resetは未計測", text)

    def test_live_stage1_log_and_gpu_are_shown_and_measured_updates_get_jst_eta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            save(root / "status.json", dict(phase="full"))
            dispatch = Path(cfg["stage1_root"]) / "logs/dispatch-test"
            name = f"m3ed_{CONDITIONS[1]}_w1"
            log = dispatch / f"{name}.log"
            log.parent.mkdir(parents=True)
            log.write_text("[train] step=100 loss=0.1 clips_per_update=2 samples_per_second=1\n")
            save(dispatch / f"{name}.status.json", dict(phase="Stage 1 additional training", gpu="2"))
            with patch.object(progress, "running", return_value=True):
                text = "\n".join(progress.snapshot(root, 3, log.stat().st_mtime + 1)[0])
            self.assertIn("GPU 2 Stage 1 additional training", text)
            self.assertIn("100/10,000更新", text)
            self.assertIn("今回の学習ログ実測", text)
            self.assertIn("最新log:", text)
            self.assertIn("JST", text)

    def test_semantic_overrun_is_not_completed_and_section_eta_is_not_whole_job_eta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg = self.pipeline(Path(tmp))
            save(root / "status.json", dict(phase="semantic"))
            dispatch = Path(cfg["semantic_root"]) / "logs/dispatch-test"
            name = f"m3ed_{CONDITIONS[1]}_h"
            save(dispatch / f"{name}.status.json", dict(started_at=1, gpu="1", phase="training"))
            (dispatch / f"{name}.log").write_text("validation: 50%|---| 5/10 [00:05<00:05, 1.00it/s]\r")
            with patch.object(progress, "running", return_value=True):
                lines, done = progress.snapshot(root, 3, 100_000)
            text = "\n".join(lines)
            self.assertFalse(done)
            self.assertIn("参考所要時間を超過", text)
            self.assertIn("表示区間のみ残り0.1分", text)
            self.assertIn("全体終了時刻は未確定", text)

    def test_supplied_gpu_pool_is_used_and_cli_validates_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = "\n".join(progress.snapshot(Path(tmp), 4, 1_800_000_000)[0])
            self.assertIn("最大4 GPU", text)
            with self.assertRaises(SystemExit):
                progress.main(["--root", tmp, "--interval", "61"])


if __name__ == "__main__":
    unittest.main()
