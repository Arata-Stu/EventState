"""Portable safeguards for the two Depth comparisons, cache modes and ETA."""
import copy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import depth_priorities as dp
from event_state.dense.protocol import sha256_file


class DepthPriorities(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(weights=self.root / 'weights', scratch=self.root)
        self.args.weights.write_bytes(b'dpt')
        self.index = self.root / 'index'
        self.index.write_text('index')
        self.calls = []

    def job(self, priority):
        roles = ['val'] if priority == 'S' else ['train', 'val']
        return dict(priority=priority, dataset='m3ed', name=priority, label='E1 Encoder＋LSTM（h蒸留）',
                    head=str(self.root / priority / 'stages'), activity_manifest='m3ed.json',
                    backbone='stage1.pt', inputs=dict(targets={r:sha256_file(self.index) for r in roles}),
                    indexes={r:str(self.index) for r in roles}, statistics='statistics', events='events',
                    cache=str(self.root / priority / 'cache'), roles=roles, reuse=[],
                    remaining_cache_bytes=len(roles), role_bytes={r:1 for r in roles},
                    activity_report=str(self.root / priority / 'report' / 'activity.json'))

    def run_tool(self, tool, *args):
        self.calls.append((tool, args))
        if tool == 'cache_dense_features.py':
            Path(args[args.index('--output-dir') + 1]).mkdir()
        if tool == 'evaluate_dense_probe.py':
            report = args[args.index('--output') + 1]
            report.write_text('{}')
            report.with_suffix('.csv').write_text('mae')

    def execute(self, job):
        with patch.object(dp, 'collect', return_value={'source':{}}), redirect_stdout(StringIO()):
            return dp.execute_job(self.args, job, self.run_tool, lambda s: None)

    def test_s_only_resets_and_scores_untouched_head(self):
        job = self.job('S')
        self.execute(job)
        self.assertEqual([c[0] for c in self.calls], ['cache_dense_features.py', 'evaluate_dense_probe.py'])
        args = self.calls[0][1]
        self.assertEqual(args[args.index('--state-policy')+1], 'frame')
        self.assertNotIn('--encoder-only', args)
        self.assertIn(Path(job['head'])/'best.pt', self.calls[1][1])
        self.assertFalse(Path(job['head']).exists())

    def test_a_encoder_only_train_and_val(self):
        self.execute(self.job('A'))
        self.assertEqual([c[0] for c in self.calls], ['cache_dense_features.py'] * 2
                         + ['train_dense_probe.py', 'evaluate_dense_probe.py'])
        for _, args in self.calls[:2]:
            self.assertIn('--encoder-only', args)
            self.assertIn('--four-level', args)
        self.assertNotIn('--resume', self.calls[2][1])

    def test_resume_keeps_cache_and_uses_existing_head(self):
        job = self.job('A')
        job['reuse'] = job['roles']
        for role in job['roles']:
            (Path(job['cache'])/role).mkdir(parents=True)
        path = Path(job['head'])
        path.mkdir()
        for f in ['last.pt', 'config.json']:
            (path/f).touch()
        self.execute(job)
        self.assertEqual(self.calls[0][0], 'train_dense_probe.py')
        self.assertIn('--resume', self.calls[0][1])

    def test_refuse_changed_targets(self):
        job = self.job('S')
        self.index.write_text('changed')
        with self.assertRaises(ValueError):
            self.execute(job)
        self.assertEqual(self.calls, [])

    def test_delta_sign_and_support(self):
        group = dict.fromkeys(dp.audit.SUPPORT, 10)
        group.update(metrics=dict(mae=3), metrics_frame_mean_f3=dict(mae=4))
        old = dict(groups={'all':group}, source={'head_sha256':'abc'}, hashes={}, recipe={}, label='E1')
        new = copy.deepcopy(old)
        new['groups']['all']['metrics']['mae'] = 2
        result = dp.compare(new, old, same_head=True)
        self.assertEqual(result['groups']['all']['pooled']['delta_m'], -1)
        new['source']['head_sha256'] = 'def'
        with self.assertRaises(ValueError):
            dp.compare(new, old, same_head=True)
        new['groups']['all']['valid_pixels'] = 20
        with self.assertRaises(ValueError):
            dp.compare(new, old)

    def test_parallel_clock_counts_only_remaining_jobs(self):
        s, a = self.job('S'), self.job('A')
        p = dict(s, name='next')
        durations = {'S': 5, 'A': 20, 'next': 7}
        self.assertEqual(dp.project([p], [s, a], 2, durations), {'S':12, 'A':20})
        self.assertEqual(dp.project([s, p], [a], 1, durations), {'A':20, 'S':32})
        self.assertEqual(dp.stages(dict(a, roles=[])), [])
        self.assertEqual(dp.stages(dict(a, reuse=['train'])), ['val','head','score'])

    def test_live_epoch_estimate_replaces_prior(self):
        a = self.job('A')
        out = Path(a['activity_report']).parent
        out.mkdir(parents=True)
        (out/'epochs.json').write_text(json.dumps(dict(epoch=45, updated=1000, seconds_per_epoch=20)))
        queue = dp.QueueETA([a], '0,1,2')
        active = dict(A=dict(job=a, status=dict(stage='head', started=100)))
        with patch.object(dp.time, 'monotonic', return_value=1010), patch.object(
                dp, 'format_eta', side_effect=str) as eta, redirect_stdout(StringIO()):
            queue([], active, {})
        eta.assert_called_with(90 + dp.PRIOR['m3ed']['score'])
