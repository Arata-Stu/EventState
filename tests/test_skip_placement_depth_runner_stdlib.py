"""Matched skip jobs, verified control routing and read-only index reuse."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_common_depth as runner


class SkipPlacementDepthRunnerTest(unittest.TestCase):
    def test_checkpoints_are_the_two_existing_final_skip_conditions(self):
        args = SimpleNamespace(skip_placement_depth=True, baselines_only=False)
        conditions = runner._conditions(args)
        self.assertEqual([row[0] for row in conditions], ['E1_b12_skip', 'E1_b3_6_9_12_skip'])
        for row in conditions:
            self.assertIn('E1 Encoder＋LSTM（h蒸留）', row[1])
            for ds in ('dsec', 'm3ed'):
                path = Path('outputs/stage1_final_skip_full_20261128') / f'{ds}_{row[0]}_w1/checkpoints/step_00099999.pt'
                self.assertEqual(runner.checkpoint(ds, row), runner.ROOT / path)

    def make_inputs(self, root):
        args = SimpleNamespace(skip_placement_depth=True, preflight=True, local_only=True, data=root,
                               output=root/'new', weights=root/'weights', dsec_activity_manifest=root/'dsec.json',
                               m3ed_activity_manifest=root/'m3ed.json')
        args.weights.write_bytes(b'VKITTI fixture')
        conditions = runner._conditions(args)
        controls = {}
        hashes = {}
        target_root = root / runner.COMMON_OUTPUT / 'targets'
        target_root.mkdir(parents=True)
        for ds in ('dsec', 'm3ed'):
            for role in ('train', 'val'):
                name = f'{ds}_{role}.json'
                path = target_root / name
                path.write_text(json.dumps({'records': [{'sequence': f'{ds}_{role}'}]}))
                hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            for condition in conditions:
                path = runner.checkpoint(ds, condition)
                path.parent.mkdir(parents=True)
                path.write_bytes(b'Existing Stage 1')
                controls[f'{ds}_{condition[0]}'] = {'condition': 'verified-control'}
        return args, controls, hashes

    def test_preflight_builds_four_jobs_and_reuses_existing_indexes(self):
        with TemporaryDirectory() as tmp, patch.object(runner, 'ROOT', Path(tmp)):
            args, controls, hashes = self.make_inputs(Path(tmp))
            with (patch.object(runner, '_activity_indexes', return_value={ds: object() for ds in ('dsec', 'm3ed')}),
                  patch.object(runner, '_skip_controls', return_value=(controls, hashes)) as check):
                jobs, export = runner._prepare(args)
            check.assert_called_once()
            self.assertEqual([job['name'] for job in jobs], [
                'dsec_E1_b12_skip', 'm3ed_E1_b12_skip', 'dsec_E1_b3_6_9_12_skip', 'm3ed_E1_b3_6_9_12_skip',
            ])
            for job in jobs:
                self.assertEqual(job['kind'], 'depth')
                self.assertEqual(job['roles'], ['train', 'val'])
                self.assertEqual(job['skip_control'], controls[job['name']])
                self.assertTrue(job['need_activity'])
                self.assertEqual(job['need_disparity'], job['dataset'] == 'dsec')
                self.assertTrue(all(Path(value).is_relative_to(Path(tmp)/runner.COMMON_OUTPUT)
                                    for value in job['indexes'].values()))
            self.assertIsNone(export)
            self.assertFalse(args.output.exists())

    def test_index_change_between_control_validation_and_load_is_rejected(self):
        with TemporaryDirectory() as tmp, patch.object(runner, 'ROOT', Path(tmp)):
            args, controls, hashes = self.make_inputs(Path(tmp))
            hashes['m3ed_val.json'] = 'changed'
            with (patch.object(runner, '_activity_indexes', return_value={ds: object() for ds in ('dsec', 'm3ed')}),
                  patch.object(runner, '_skip_controls', return_value=(controls, hashes)),
                  self.assertRaisesRegex(ValueError, 'target index changed')):
                runner._prepare(args)
            self.assertFalse(args.output.exists())
