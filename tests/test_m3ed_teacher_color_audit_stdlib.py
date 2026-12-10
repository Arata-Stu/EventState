"""Portable contracts for the read-only M3ED teacher color-order audit."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_m3ed_teacher_color as audit


ROOT = Path(__file__).resolve().parents[1]


class TeacherColorAuditPortableTests(unittest.TestCase):
    def metrics(self, rmse, *, mae=None, cosine=.999):
        return dict(rmse=rmse, mae=rmse if mae is None else mae, cosine=cosine)

    def classify(self, as_stored, swapped, **kwargs):
        return audit.classify_feature_matches(self.metrics(as_stored), self.metrics(swapped), **kwargs)

    def test_help_does_not_import_numerical_or_image_libraries(self):
        code = (
            "import runpy,sys; "
            "sys.argv=['tools/audit_m3ed_teacher_color.py','--help']; "
            "\ntry: runpy.run_module('tools.audit_m3ed_teacher_color',run_name='__main__')"
            "\nexcept SystemExit as e: assert e.code==0"
            "\nassert not ({'torch','numpy','PIL','cv2','h5py'} & set(sys.modules))"
        )
        result = subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--checkpoint", "--output", "--compare-features", "--samples-per-sequence"):
            self.assertIn(flag, result.stdout)

    def test_import_and_pure_helpers_are_stdlib_only(self):
        code = (
            "import sys; from tools import audit_m3ed_teacher_color as a; "
            "a.select_frame_indices([0,40,80,120],1); "
            "assert not ({'torch','numpy','PIL','cv2','h5py'} & set(sys.modules))"
        )
        result = subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_sampling_is_deterministic_ordered_and_excludes_initial_frame(self):
        timestamps = list(range(0, 440, 40))
        first = audit.select_frame_indices(timestamps, 3)
        self.assertEqual(first, audit.select_frame_indices(timestamps, 3))
        self.assertEqual(first, sorted(set(first)))
        self.assertEqual(len(first), 3)
        self.assertTrue(all(1 <= i < len(timestamps) for i in first))
        self.assertEqual(timestamps, list(range(0, 440, 40)))

    def test_sampling_all_available_frames_has_no_duplicates(self):
        self.assertEqual(audit.select_frame_indices([10, 20, 30, 40, 50], 4), [1, 2, 3, 4])
        self.assertEqual(audit.select_frame_indices([10, 20], 1), [1])

    def test_sampling_rejects_missing_and_nonmonotonic_timestamps(self):
        for stamps in ([], [0], [0, 0], [40, 0], [0, 80, 40], [0, True], [0, 40.0],
                       [0, None], [0, "40"]):
            with self.subTest(timestamps=stamps), self.assertRaises(ValueError):
                audit.select_frame_indices(stamps, 1)

    def test_sampling_rejects_nonpositive_fractional_or_excessive_counts(self):
        for count in (0, -1, 1.5, True, False, 4, None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                audit.select_frame_indices([0, 40, 80, 120], count)

    def test_candidate_match_requires_low_absolute_error_and_relative_separation(self):
        self.assertEqual(self.classify(.0002, .4), "as_stored_png_match")
        self.assertEqual(self.classify(.4, .0002), "rb_swapped_png_match")
        # Merely being the smaller error cannot establish the cache's source.
        self.assertEqual(self.classify(.02, .4), "neither_match_unresolved")
        self.assertEqual(self.classify(.0018, .003), "neither_match_unresolved")

    def test_grayscale_or_near_identical_candidates_are_ambiguous(self):
        self.assertEqual(self.classify(0., 0.), "both_match_ambiguous")
        self.assertEqual(self.classify(.0005, .0005), "both_match_ambiguous")
        self.assertEqual(self.classify(.0005, .0006), "both_match_ambiguous")

    def test_zero_error_can_identify_one_candidate_but_not_two(self):
        self.assertEqual(self.classify(0., .02), "as_stored_png_match")
        self.assertEqual(self.classify(.02, 0.), "rb_swapped_png_match")

    def test_explicit_tolerance_is_applied_to_both_candidates(self):
        self.assertEqual(self.classify(.003, .4), "neither_match_unresolved")
        self.assertEqual(self.classify(.003, .4, rmse_tolerance=.004), "as_stored_png_match")
        self.assertEqual(self.classify(.4, .003, rmse_tolerance=.004), "rb_swapped_png_match")

    def test_invalid_score_values_cannot_be_reported_as_matches(self):
        good = self.metrics(.0002)
        invalid = [
            {}, {"rmse": .0002}, self.metrics(float("nan")), self.metrics(float("inf")),
            self.metrics(-.0002), self.metrics(False), self.metrics(.0002, mae=-1.),
            self.metrics(.0002, mae=float("nan")), self.metrics(.0002, cosine=float("nan")),
            self.metrics(.0002, cosine=1.1), self.metrics(.0002, cosine=-1.1),
        ]
        for bad in invalid:
            for left, right in ((bad, good), (good, bad)):
                with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                    audit.classify_feature_matches(left, right)

    def test_invalid_thresholds_cannot_relax_the_matching_contract(self):
        for key, values in (
            ("rmse_tolerance", (0., -1., float("nan"), float("inf"), True, None)),
            ("max_rmse_ratio", (0., -1., 1., 2., float("nan"), float("inf"), True, None)),
        ):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.classify(.0002, .4, **{key: value})

    def metadata_fixture(self):
        input_contract = dict(height=352, width=640,
            geometry="deterministic_center_crop_to_aspect_ratio_then_bilinear_resize",
            color_space="RGB", value_range=[0., 1.],
            normalization_mean=[.485, .456, .406], normalization_std=[.229, .224, .225])
        grid = dict(height=22, width=40, num_patches=880, patch_size=16)
        model = dict(identifier="teacher-identity", name="dinov3_vits16", backend="torch_hub",
            repository="facebookresearch/dinov3:pinned", source="github", pretrained=True,
            frozen=True, feature="x_norm_patchtokens", embedding_dim=384,
            repository_identity=dict(commit="pinned", source_sha256="c" * 64),
            checkpoint=dict(kind="local_file", value="teacher.pth", size_bytes=123, sha256="a" * 64))
        sequence = "car_urban_day_penno_big_loop"
        value = dict(format_version=2, dataset="M3ED", split="all", sequence_name=sequence,
                     frame_count=5, input=deepcopy(input_contract), grid=deepcopy(grid),
                     model=deepcopy(model), cache_dtype="float16")
        expected = dict(sequence_name=sequence, frame_count=5, expected_input=input_contract,
                        expected_grid=grid, expected_model=model, cache_dtype="float16")
        return value, expected

    def test_metadata_contract_does_not_treat_rgb_declaration_as_pixel_proof(self):
        value, expected = self.metadata_fixture()
        # This verifies the declared contract only, never the historical pixels.
        self.assertIsNone(audit.validate_cache_metadata(value, **expected))

    def test_metadata_rejects_other_dataset_sequence_and_teacher_weights(self):
        value, expected = self.metadata_fixture()
        mutations = (
            lambda x: x.update(dataset="DSEC"),
            lambda x: x.update(sequence_name="car_urban_day_city_hall"),
            lambda x: x.update(frame_count=4),
            lambda x: x.update(format_version=1),
            lambda x: x.update(split="train"),
            lambda x: x.update(cache_dtype="float32"),
            lambda x: x["model"]["checkpoint"].update(sha256="b" * 64),
            lambda x: x["model"].update(identifier="other_teacher"),
            lambda x: x["model"].update(repository="other/repo"),
        )
        for mutate in mutations:
            changed = deepcopy(value)
            mutate(changed)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                audit.validate_cache_metadata(changed, **expected)

    def test_metadata_rejects_input_geometry_normalization_and_grid_drift(self):
        value, expected = self.metadata_fixture()
        mutations = (
            lambda x: x["input"].update(color_space="BGR"),
            lambda x: x["input"].update(width=352),
            lambda x: x["input"].update(geometry="resize_without_crop"),
            lambda x: x["input"].update(normalization_mean=[.5, .5, .5]),
            lambda x: x["input"].update(normalization_std=[1., 1., 1.]),
            lambda x: x["grid"].update(num_patches=881),
            lambda x: x["grid"].update(patch_size=14),
        )
        for mutate in mutations:
            changed = deepcopy(value)
            mutate(changed)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                audit.validate_cache_metadata(changed, **expected)

    def test_reserve_output_creates_only_a_new_audit_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "audit"
            self.assertEqual(audit.reserve_output(output), output.resolve())
            self.assertTrue(output.is_dir())
            self.assertEqual(list(root.iterdir()), [output])

    def test_reserve_output_refuses_even_an_existing_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "existing"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                audit.reserve_output(output)
            self.assertEqual(list(output.iterdir()), [])

    def test_existing_output_directory_file_and_symlink_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "already_exists"
            directory.mkdir()
            sentinel = directory / "report.json"
            sentinel.write_text(json.dumps(dict(original=True)))
            path = root / "file"
            path.write_text("keep")
            link = root / "link"
            link.symlink_to(directory, target_is_directory=True)
            dangling = root / "dangling"
            dangling.symlink_to(root / "missing", target_is_directory=True)
            for target in (directory, path, link, dangling):
                with self.subTest(target=target), self.assertRaises(FileExistsError):
                    audit.reserve_output(target)
            self.assertEqual(json.loads(sentinel.read_text()), dict(original=True))
            self.assertEqual(path.read_text(), "keep")
            self.assertTrue(link.is_symlink())
            self.assertTrue(dangling.is_symlink())


if __name__ == "__main__":
    unittest.main()
