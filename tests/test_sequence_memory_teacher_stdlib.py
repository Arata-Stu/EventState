"""Clock, split, provenance and source selection without an ML environment."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from event_state.evaluation import sequence_memory_teacher as module


TRAIN = "car_urban_day_penno_big_loop"
VAL = "car_urban_day_ucity_small_loop"


def fixture(root):
    teacher = dict(type="dinov3_vits16", feature="x_norm_patchtokens", embedding_dim=384, patch_size=16,
                   repository="facebookresearch/dinov3:" + "a" * 40, checkpoint="teacher.pth",
                   cache_dir="cache", image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
    (root / "teacher.pth").write_bytes(b"fixture")
    backend = SimpleNamespace(project_root=root, prepared_root=root / "prepared", device="cpu",
        cfg=dict(dataset=dict(name="m3ed", input_height=352, input_width=640), teacher=teacher))
    for name in (TRAIN, VAL):
        path = backend.prepared_root / name
        (path / "aligned_rgb").mkdir(parents=True)
        (path / "metadata.json").write_text(json.dumps(dict(dataset="M3ED", sequence_name=name, frame_count=3,
            timestamps=[10, 20, 30], event_size=[360, 640], coordinate_space="rectified_left_event",
            rgb_alignment="rotation_only_rgb_to_left_event",
            downsampling="dagr_stateful_signed_event_downsampling")))
    return backend, dict(sequence_name=TRAIN, frame_index=1, timestamp=20, previous_timestamp=10)


def cache_metadata(teacher, **changes):
    directory = teacher.cache / TRAIN
    directory.mkdir(parents=True, exist_ok=True)
    meta = dict(format_version=2, dataset="M3ED", split="all", sequence_name=TRAIN, frame_count=3,
                cache_dtype="float16", input=teacher.input, grid=module.GRID, model=teacher.model)
    (directory / "metadata.json").write_text(json.dumps({**meta, **changes}))
    return directory / "20.pt"


class TeacherSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.backend, self.frame = fixture(Path(tmp.name))
        model = dict(identifier="fixture", checkpoint={"sha256": hashlib.sha256(b"fixture").hexdigest()})
        mock = patch.object(module, "_model_metadata", return_value=model)
        mock.start()
        self.addCleanup(mock.stop)
        self.teacher = module.MemoryTeacher(self.backend)

    def test_auto_per_sequence_and_repeated_read(self):
        cache_metadata(self.teacher).write_bytes(b"tokens")
        png = self.backend.prepared_root / VAL / "aligned_rgb/20.png"
        png.write_bytes(b"pixels")
        self.assertTrue(self.teacher._item(self.frame)[2])
        val = dict(self.frame, sequence_name=VAL)
        self.assertFalse(self.teacher._item(val)[2])
        identity = json.loads(json.dumps(self.teacher.identity))["sequences"]
        self.assertEqual((identity[TRAIN]["source"], identity[VAL]["source"]), ("cache", "png"))
        self.assertEqual((identity[TRAIN]["split"], identity[VAL]["split"]), ("train", "val"))
        self.teacher.verify()
        png.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "repeated read"):
            self.teacher._item(val)
        (png.parent.parent / "metadata.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.teacher.verify()

    def test_never_fall_back_on_bad_cache(self):
        png = self.backend.prepared_root / TRAIN / "aligned_rgb/20.png"
        png.write_bytes(b"pixels")
        cache_metadata(self.teacher, grid=dict(height=23))
        with self.assertRaisesRegex(ValueError, "grid"):
            self.teacher._item(self.frame)
        cache_metadata(self.teacher)
        with self.assertRaises(FileNotFoundError):
            self.teacher._item(self.frame)
        self.assertFalse(module.MemoryTeacher(self.backend, "png-rb")._item(self.frame)[2])

    def test_reject_wrong_clock_or_test_split(self):
        for bad in (dict(frame_index=0), dict(frame_index=3), dict(timestamp=21),
                    dict(previous_timestamp=9), dict(sequence_name="car_urban_day_schuylkill_tunnel")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.teacher._item({**self.frame, **bad})

    def test_checkpoint_and_geometry(self):
        self.teacher.weights.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.teacher.verify()
        self.backend.cfg["dataset"]["input_height"] = 360
        with self.assertRaisesRegex(ValueError, "352x640"):
            module.MemoryTeacher(self.backend)
