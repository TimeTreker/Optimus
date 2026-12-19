"""Model and publication invariants for the optional V2 experiment."""
import unittest

import numpy as np
import torch

from decode_metis_v2 import Identity, candidates, infer, suppress
from metis_v2 import TrackBank, SD, JointMap, tokens, relative
from score_metis_v2 import measure


class RoadsFixture:
    def features(self, q, pose):
        return np.zeros((len(q), SD), 'f4')


class Invariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        x = np.linspace(-6, 20, 12, dtype='f4')
        self.lane = np.stack([x, x*0], -1)
        self.q = np.stack([self.lane, self.lane+[0, .18], self.lane+[0, 3.5]]).astype('f4')
        self.start = np.array([0., 0, 0, 0, 1, 1, 0])
        self.now = np.array([.1, 0, 0, 0, 2, 1, 0])
        self.img = np.ones((24, 32, 32), 'f4')
        self.link = np.zeros((3, 3), bool)
        self.conf = np.ones(3, 'f4')
        self.bank = TrackBank()
        self.x, self.ids = tokens(self.bank, RoadsFixture(), self.q, self.conf, self.link, self.start, self.img)

    def test_causal_coast(self):
        args = (self.bank, RoadsFixture(), self.q-[1, 0], self.conf, self.link, self.now)
        with self.assertRaises(ValueError):
            tokens(*args, self.img, .1)
        old = self.bank.old
        x, uid = tokens(*args, None, .1)
        self.assertIs(self.bank.old, old)
        self.assertTrue((uid == self.ids).all())
        self.assertTrue((x[:, :72] == 0).all() and x[:, 72:144].sum() > 0)
        self.assertEqual(float(x[:, -4].sum()), 0.)
        np.testing.assert_allclose(relative(self.start, self.now), [1., 0., 0.])

    def test_no_sd_and_no_reference(self):
        net = JointMap().eval()
        p = candidates(self.q, self.link)
        pred = infer(net, self.x, self.q, p)
        for mode in ('wrong', 'noSD', 'noHistory'):
            other = infer(net, self.x, self.q, p, mode)
            for x, y in zip(pred, other):
                np.testing.assert_allclose(x, y)
        with self.assertRaises(AssertionError):
            infer(net, self.x, self.q, np.zeros((0, 5), int))

    def test_instance_and_fork(self):
        obj = np.array([[.9, .1], [.5, .7], [.8, .1]])
        np.testing.assert_array_equal(suppress(self.q, self.link, obj, 0.), [0, 2])
        reverse = self.q.copy()
        reverse[1] = reverse[1, ::-1]
        self.assertEqual(len(suppress(reverse, self.link, obj, 0.)), 3)
        self.link[1, 2] = True
        self.assertEqual(len(suppress(self.q, self.link, obj, 0.)), 3)

    def test_identity(self):
        bank = Identity()
        ids = bank.publish(self.q, self.start)
        nxt = bank.publish(self.q[::-1]-[1, 0], self.now)
        np.testing.assert_array_equal(nxt, ids[::-1])
        self.assertFalse(set(ids) & set(bank.publish(self.q, self.start)))

    def test_empty_and_repeat(self):
        net = JointMap()
        out = infer(net, self.x[:0], self.q[:0], np.empty((0, 3), int))
        self.assertEqual(out[0].shape, (0, 12, 2))
        m = np.zeros((2, 2), bool)
        c, _ = measure(self.q, self.link, self.ids, self.q[[0, 2]], m, m)
        self.assertEqual((c['tp'], c['half'], c['repeated']), (2, 2, 1))
