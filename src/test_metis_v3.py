import unittest
import numpy as np
from window_metis_v3 import crop_history, boundary
from train_metis_v3 import select, combined


class Continuation(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-12, 24, 12)
        self.q = np.stack([x, x*0], 1)[None].astype('f4')
        self.link = np.zeros((1, 1), bool)

    def test_preserve_evidence(self):
        before = self.q.copy()
        crop = crop_history(self.q, self.link, 1.)
        np.testing.assert_array_equal(self.q, before)
        np.testing.assert_allclose(crop[0, :, 0], np.linspace(-8, 24, 12), atol=2e-6)
        self.assertTrue(np.diff(crop[0, :, 0]).min() > 0.)
        self.assertFalse(np.shares_memory(crop, before))
        np.testing.assert_allclose(crop_history(self.q[:, ::-1], self.link, 1.), crop[:, ::-1], atol=1e-5)

    def test_no_fresh_change_or_new_support(self):
        self.assertIs(crop_history(self.q, self.link, 0.), self.q)
        self.assertEqual(crop_history(self.q[:0], self.link[:0, :0], 1.).shape, (0, 12, 2))
        outside = self.q + np.array([0., 40.])
        np.testing.assert_array_equal(crop_history(outside, self.link, 1.), outside)
        self.assertTrue((crop_history(self.q, self.link, 1.)[:, :, 0] <= 24.).all())

    def test_fork_and_discontinuity(self):
        q = np.concatenate([self.q, self.q+[0., 2.]])
        q[1, 6, 1] = 19.
        adj = np.array([[False, False], [True, False]])
        np.testing.assert_array_equal(crop_history(q, adj, .5), q)
        np.testing.assert_allclose(boundary(np.array([27., 14.]), np.array([30., 20.])), [28., 16.])

    def test_selection_ignores_training_loss(self):
        rows = [dict(epoch=i, train=[100-i], validation=[v]) for i, v in [(9, .4), (10, .3), (11, .3)]]
        self.assertEqual(select(rows), 10)
        first = dict(normal=[1, 1], block=[1, 0])
        self.assertEqual(combined(first, first), dict(normal=[2, 2], block=[2, 0]))
