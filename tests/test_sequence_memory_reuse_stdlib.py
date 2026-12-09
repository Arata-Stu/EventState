"""Portable reuse migration tests; no Torch, GPU, training, or server data."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from tools import sequence_memory_reuse as reuse
from tools.sequence_memory_protocol import PROFILES, STREAM_POLICY, STUDY, read, save, sha256_file


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.project = self.root / "project"
        self.source = self.root / "old_probe"
        self.source.mkdir()
        (self.source / ".lock").touch()
        mutable = self.project / "tools/probe_sequence_memory_worker.py"
        stable = self.project / "event_state/training/engine.py"
        for path in (mutable, stable):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("known original " + path.name)
        expected = {str(path.relative_to(self.project)):sha256_file(path) for path in (mutable, stable)}
        patcher = patch.object(reuse, "LEGACY_IMPLEMENTATION", expected)
        patcher.start()
        self.addCleanup(patcher.stop)
        checkpoint = self.root / "checkpoint.bin"
        checkpoint.write_bytes(b"same source weights")
        metadata = self.root / "metadata.json"
        metadata.write_text('{"frame_count":4001}')
        stat = metadata.stat()
        implementation = {str(self.project / name):digest for name,digest in expected.items()}
        self.old = dict(study=STUDY, version=1, project_root=str(self.project), data_root=str(self.root),
            source=dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256_file(checkpoint), config={"same":"config", "training":{"sampling":{"stream_segments_per_sequence":2}}}),
            paths=dict(prepared_root=str(self.root)), sampling=dict(random_batch_size=1, stream_batch_size=1),
            measurement=dict(successful_steps=3, max_attempts=12), profiles=deepcopy(PROFILES),
            split=dict(train=["train"], validation=["val"]),
            data_snapshots={str(metadata):dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=sha256_file(metadata))},
            implementation=implementation, assets={**implementation, str(checkpoint):sha256_file(checkpoint),
                str(metadata):sha256_file(metadata)}, search=dict(min_length=32, max_length=1024))
        save(self.source / "plan.json", self.old)
        self.current = deepcopy(self.old)
        self.current["stream_policy"] = STREAM_POLICY
        mutable.write_text("new implementation with the input-length correction")
        self.stable = stable

    def trial(self, profile="joined", length=64, status="ok", marker=True, counts=None, parts=2):
        artifact = self.source / "trials" / profile / f"T{length:05d}" / "attempt-fixture"
        artifact.mkdir(parents=True)
        result = dict(study=STUDY, version=1, status=status, profile=profile, sequence_length=length,
            plan_sha256=sha256_file(self.source / "plan.json"),
            source_checkpoint_sha256=self.old["source"]["checkpoint_sha256"], successful_updates=3,
            optimizer_attempts=3, optimizer_skips=0, input_frames_seen=6*length, frames_per_update=2*length,
            training_input_windows_by_sequence={"train":4000} if counts is None else counts,
            runtime_config=dict(training=dict(sampling=dict(stream_segments_per_sequence=parts))))
        save(artifact / "result.json", result)
        save(artifact / "manifest.json", dict(study=STUDY, version=1, profile=profile, sequence_length=length,
            plan_sha256=result["plan_sha256"], files={"result.json":sha256_file(artifact / "result.json")}))
        if marker:
            (artifact / "_SUCCESS").write_text("measurement recorded\n")
        return artifact

    def imported(self):
        proof = reuse.prepare_reuse(self.source, self.current)
        new = deepcopy(self.current)
        new["reuse"] = proof
        new["assets"].update(proof["assets"])
        return proof, new

    def test_failed_parent_reuses_only_completed_children_read_only(self):
        artifact = self.trial()
        partial = self.trial("separate", 160, marker=False)
        original = {p: p.read_bytes() for p in artifact.iterdir()}
        proof, new = self.imported()
        self.assertFalse((self.source / "_SUCCESS").exists())
        self.assertEqual(len(proof["trials"]), 1)
        loaded = reuse.load_reused(new)
        self.assertEqual(loaded["joined"][0]["artifact"], str(artifact))
        self.assertEqual(loaded["joined"][0]["plan_sha256"], sha256_file(self.source/"plan.json"))
        self.assertEqual(loaded["joined"][0]["reused_from_plan"], str(self.source/"plan.json"))
        self.assertTrue(partial.exists())
        self.assertEqual(original, {p:p.read_bytes() for p in artifact.iterdir()})

    def test_launcher_starts_only_unfinished_bounds_after_import(self):
        from tools import probe_sequence_memory as launcher
        for profile, length, status in (("joined",64,"ok"), ("joined",80,"oom"),
                                       ("separate",128,"ok"), ("separate",192,"oom"),
                                       ("checkpoint_separate",512,"ok")):
            self.trial(profile, length, status=status)
        proof, new = self.imported()
        new["search"].update(resolution=16, refine=True)
        captured = []

        def stop_before_gpu(jobs, *_args, **_kwargs):
            captured.extend(job["name"] for job in jobs)
            raise RuntimeError("fixture stopped before GPU launch")

        a = SimpleNamespace(output=self.root / "new_probe", gpus=("0","1","2"), interval=30)
        with patch.object(launcher.subprocess, "run"), patch.object(launcher, "verify_plan_files"), \
             patch.object(launcher, "run_parallel", side_effect=stop_before_gpu):
            with self.assertRaisesRegex(RuntimeError, "stopped before GPU"):
                launcher.execute(a, new)
        self.assertEqual(captured, ["separate_T160", "checkpoint_separate_T1024"])
        self.assertFalse((self.source / "_SUCCESS").exists())
        self.assertEqual(read(a.output / "status.json")["phase"], "failed")

    def test_source_or_protocol_difference_is_rejected(self):
        self.trial()
        for field in reuse.MATCH_FIELDS:
            current = deepcopy(self.current)
            current[field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                reuse.prepare_reuse(self.source, current)

    def test_unknown_legacy_implementation_or_native_code_drift_is_rejected(self):
        self.trial()
        old = deepcopy(self.old)
        old["implementation"][str(self.project / "unexpected.py")] = "x"
        save(self.source / "plan.json", old)
        with self.assertRaisesRegex(ValueError, "pinned"):
            reuse.prepare_reuse(self.source, self.current)
        save(self.source / "plan.json", self.old)
        self.stable.write_text("native backward changed")
        with self.assertRaisesRegex(ValueError, "native implementation changed"):
            reuse.prepare_reuse(self.source, self.current)

    def test_completed_error_and_input_length_constraint_are_not_reused(self):
        for status in ("error", "unsupported_length"):
            with self.subTest(status=status):
                path = self.trial("checkpoint_separate", 1024, status=status)
                with self.assertRaises(ValueError):
                    reuse.prepare_reuse(self.source, self.current)
                (path / "_SUCCESS").unlink()
                # The failed attempt is retained but skipped on the next pass.
                self.assertTrue((path / "result.json").is_file())
                for item in path.iterdir():
                    item.unlink()
                path.rmdir()

    def test_out_of_range_measurement_is_explicitly_excluded(self):
        keep = self.trial(length=64)
        skip = self.trial("checkpoint_separate", 512)
        self.current["search"]["max_length"] = 256
        proof, new = self.imported()
        self.assertEqual(proof["trials"][0]["artifact"], str(keep))
        self.assertEqual(proof["excluded_trials"], [dict(artifact=str(skip), sequence_length=512,
                                                      reason="outside_requested_search_range")])
        self.assertNotIn(str(skip / "result.json"), proof["assets"])
        self.assertEqual(len(reuse.load_reused(new)["joined"]), 1)

    def test_tampered_child_or_unbound_reference_is_rejected_on_load(self):
        artifact = self.trial()
        proof, new = self.imported()
        unbound = deepcopy(new)
        del unbound["assets"][str(artifact / "result.json")]
        with self.assertRaisesRegex(ValueError, "unbound"):
            reuse.load_reused(unbound)
        (artifact / "result.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            reuse.load_reused(new)

    def test_tampered_plan_and_duplicate_child_references_are_rejected(self):
        self.trial()
        proof, new = self.imported()
        duplicate = deepcopy(new)
        duplicate["reuse"]["trials"].append(deepcopy(duplicate["reuse"]["trials"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reuse.load_reused(duplicate)
        (self.source / "plan.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "plan changed"):
            reuse.load_reused(new)

    def test_changed_stream_layout_is_excluded_without_mutating_original(self):
        keep = self.trial(length=64)
        skip = self.trial("checkpoint_separate", 512, parts=1)
        before = (skip / "result.json").read_bytes()
        proof, new = self.imported()
        self.assertEqual(proof["trials"][0]["artifact"], str(keep))
        self.assertEqual(proof["excluded_trials"], [dict(artifact=str(skip), sequence_length=512,
                                                      reason="stream_layout_changed")])
        self.assertNotIn(str(skip / "result.json"), proof["assets"])
        self.assertEqual(before, (skip / "result.json").read_bytes())
        self.assertEqual(reuse.load_reused(new)["checkpoint_separate"], [])

    def test_missing_recorded_input_counts_fails_closed(self):
        artifact = self.trial()
        result = read(artifact / "result.json")
        del result["training_input_windows_by_sequence"]
        save(artifact / "result.json", result)
        manifest = read(artifact / "manifest.json")
        manifest["files"]["result.json"] = sha256_file(artifact / "result.json")
        save(artifact / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "input counts"):
            reuse.prepare_reuse(self.source, self.current)

    def test_no_completed_trial_is_not_a_reuse_success(self):
        self.trial(marker=False)
        with self.assertRaisesRegex(ValueError, "No completed"):
            reuse.prepare_reuse(self.source, self.current)
        self.assertEqual(reuse.load_reused(self.current), {p:[] for p in PROFILES})


if __name__ == "__main__":
    unittest.main()
