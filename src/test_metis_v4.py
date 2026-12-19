"""Non-regression, causal isolation and label separation tests for V4."""
import unittest
import numpy as np
import torch

from metis_map_v4 import LaneRefiner, features, predict, CHANNELS, WIDTH
from report_metis_v4 import ranking, filter_low, fast_score
from score_metis_v2 import measure
from window_metis_v3 import crop_history


class Verification(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        torch.set_num_threads(1)
        t = np.linspace(-6, 20, 12, dtype='f4')
        self.q = np.stack([np.stack([t, t*0+k], axis=-1) for k in (-2., 2.)])
        self.x = np.zeros((2, WIDTH), 'f4')
        self.x[:, -4] = 1.
        self.p = np.array([[0, 1, 1]], 'i8')
        self.raw = self.q, np.ones((2, 2), 'f4'), np.ones(1, 'f4')

    def test_separation(self):
        z, axes = features(self.x, self.q, self.p, self.raw)
        self.assertEqual(z.shape, (2, CHANNELS))
        self.assertEqual(axes.shape, (2, 2, 2))
        np.testing.assert_array_equal(axes[0], np.eye(2))
        with self.assertRaises(AssertionError):
            features(self.x, self.q, np.zeros((1, 5)), self.raw)
        z0, _ = features(self.x, self.q, self.p[:0], self.raw)
        self.assertFalse((z == z0).all())

    def test_no_support(self):
        net = LaneRefiner().eval()
        net.residual.bias.data.fill_(.7)
        self.x[0, -4] = 0
        z, basis = features(self.x, self.q, self.p, self.raw)
        lines, _ = predict(net, z, basis, self.q)
        np.testing.assert_array_equal(self.q[0], lines[0])
        self.assertTrue((lines[1] != self.q[1]).any())
        empty = features(self.x[:0], self.q[:0], self.p[:0], [v[:0] for v in self.raw])
        self.assertEqual(predict(net, *empty, self.q[:0])[0].shape, (0, 12, 2))

    def test_protect_connections(self):
        adj = np.array([[False, True], [False, False]])
        score = np.zeros((2, 5))
        score[:, 3] = [.08, .99]
        np.testing.assert_array_equal(filter_low(ranking(score, adj), .1), [0, 1])
        np.testing.assert_array_equal(filter_low(ranking(score, ~adj & False), .1), [1])

    def test_fast_score(self):
        adj = np.array([[False, True], [False, False]])
        known = ~np.eye(2, dtype=bool)
        d = np.linalg.norm(self.q[:, None]-self.q[None], axis=-1).mean(2)
        for take in (np.arange(2), np.array([1]), np.array([], int)):
            r = fast_score(d, d, adj, known, adj, take)
            s, _ = measure(self.q[take], adj[np.ix_(take, take)], take, self.q, known, adj)
            self.assertEqual(list(r), [s[k] for k in ('frames', 'pred', 'target_lanes', 'tp', 'half',
                                                      'true_edges', 'target_edges', 'fp_known')])

    def test_rejecting_disconnected_support(self):
        q = self.q.copy()
        q[:, 6, 1] = 25.
        np.testing.assert_array_equal(crop_history(q, np.ones((2, 2), bool), 1.), q)

    def test_gate_rejects_drop_in_small_cohort(self):
        from copy import deepcopy
        from prepare_metis_v4 import GATE
        from review_metis_v4 import qualify
        v = dict(f1=.52, target_lanes=100, tp=16, half=13, true_edges=7, successor_recall=.32,
                 edge_precision=.99, stable_rate=.98)
        groups = ('auto', 'one_second', 'blackout', 'first6', 'last10')
        base = dict(groups={g: dict(base=v, full=dict(v)) for g in groups})
        fresh = deepcopy(base)
        ci = {'f1': {'ci_pp': [.1, 3.]}}
        self.assertTrue(qualify(base, fresh, base, ci, GATE)['passed'])
        fresh['groups']['last10']['full']['half'] -= 2
        result = qualify(base, fresh, base, ci, GATE)
        self.assertFalse(result['passed'])
        self.assertEqual(sum(not check['ok'] for check in result['checks']), 1)

    def test_gate_rejects_inconclusive_interval(self):
        from prepare_metis_v4 import GATE
        from review_metis_v4 import qualify
        v = dict(f1=.5, target_lanes=100, tp=15, half=13, true_edges=7, successor_recall=.32,
                 edge_precision=.96, stable_rate=.97)
        base = dict(groups={g: dict(base=v, full=v)
                            for g in ('auto', 'one_second', 'blackout', 'first6', 'last10')})
        result = qualify(base, base, base, {'f1': {'ci_pp': [0., 1.]}}, GATE)
        self.assertFalse(result['passed'])
        self.assertEqual([c['name'] for c in result['checks'] if not c['ok']],
                         ['F1 增幅的 95% 区间下限（百分点）'])

    def test_recovery_id_continuity(self):
        from review_metis_v4 import verify_reentry
        mapping = ({}, {})
        first = dict(ids=[1, 4], p=[[0], [1]], links=[[0, 1]])
        after = dict(first, ids=[5, 7])
        verify_reentry(first, after, mapping)
        verify_reentry(first, after, mapping)
        for changed in (dict(after, p=[[0], [2]]), dict(after, ids=[7, 5]),
                        dict(after, ids=[5, 11]), dict(after, links=[])):
            with self.assertRaises(AssertionError):
                verify_reentry(first, changed, mapping)
