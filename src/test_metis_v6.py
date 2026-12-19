"""Isolation, provenance, association and direction checks on synthetic lanes."""
import unittest
import numpy as np
import torch
from metis_map_v6 import Snapshot, MapHead, transport, features
from decode_metis_v6 import merge, LocalIDs, recover, Output, infer, decode, revisit


def lines(*items):
    return np.stack([np.linspace((x,y),(z,y),12,dtype='f4') for x,z,y in items])


def pose(t, x=0):
    return np.array([t,0,0,0,x,0,0],float)


def state(q, count=2):
    n = len(q)
    g = np.zeros((n,n),bool)
    return Snapshot(q,g,g.copy(),pose(0),n,np.ones(n,'f4'),np.zeros(n),
                    np.ones(n,'f4')*count,np.zeros((n,n),'f4'),np.zeros_like(q),np.zeros_like(q))


class SubmapTest(unittest.TestCase):
    def test_no_extension_from_single_anchor(self):
        q = lines((5,28,1),(4,15,-2))
        single = transport(state(q,1),pose(1,4))[0]
        repeated = transport(state(q,2),pose(1,4))[0]
        self.assertAlmostEqual(single[0,-1,0],24.)
        self.assertAlmostEqual(repeated[0,-1,0],28.)
        self.assertAlmostEqual(repeated[1,-1,0],11.)
        self.assertAlmostEqual(q[0,-1,0],28.)

    def test_merge_direction_and_remap(self):
        q = lines((0,5,.1),(0,5,0),(5,10,0),(5,0,.1))
        g = np.zeros((4,4),bool)
        g[0,2] = True
        keep,links = merge(q,g,np.array([.4,.8,.7,.8]),.5)
        self.assertEqual(keep.tolist(),[1,2,3])
        self.assertTrue(links[0,1])
        self.assertEqual(links.sum(),1)

    def test_no_chain_or_linked_collapse(self):
        q = lines((0,4,0),(0,4,.35),(0,4,.7))
        g = np.zeros((3,3),bool)
        conf = np.array([1.,.8,.7])
        self.assertEqual(merge(q,g,conf,.5)[0].tolist(),[0,2])
        g[0,1] = True
        self.assertEqual(merge(q[:2],g[:2,:2],conf[:2],.5)[0].tolist(),[0,1])

    def test_age_does_not_reset(self):
        q = lines((0,8,0),(8,15,0))
        s = state(q)
        s.seen[1] = -.3
        g = np.zeros((2,2),'f4')
        out = decode(s,pose(2.),(q,np.zeros_like(q),np.ones(2),g),[],[0.,0.,0.,1.,0.])
        self.assertEqual(len(out.q),1)
        self.assertEqual(s.seen.tolist(),[0.,-.3])
        s.direct[0,1] = True
        s.votes[0,1] = 3
        self.assertFalse(revisit([s]*5,pose(3.2)))

    def test_no_orphan_or_reverse_resurrection(self):
        q = lines((0,8,0),(8,15,0))
        g = np.zeros((2,2),bool)
        g[0,1] = True
        past = [(q,g,np.array([.9,.8]),1.2,q)]
        def initial(x):
            return Output(x,g[:1,:1],np.array([0]),g[:1,:1],x,np.zeros(1))
        self.assertEqual(len(recover(initial(lines((0,8,4))),past,.5).q),1)
        restored = recover(initial(q[:1]),past,.5)
        self.assertEqual(restored.memory.tolist(),[[False,True],[False,False]])
        self.assertEqual(restored.age.tolist(),[0.,1.2])

    def test_no_future_or_reference_input(self):
        s = state(lines((-8,28,1)))
        model = MapHead().eval()
        original = s.q.copy()
        x = infer(model,s,pose(1,4))
        infer(model,s,pose(2,8))
        y = infer(model,s,pose(1,4))
        for a,b in zip(x,y):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(s.q,original)

    def test_empty_and_ids(self):
        q = lines((0,5,0),(0,5,2))
        s = state(q[:0])
        self.assertEqual(features(s,pose(1,4))[1].shape,(0,127))
        self.assertFalse(len(infer(MapHead(),s,pose(1,4))[0]))
        t = LocalIDs(.45)
        a = t.publish(q,pose(0))
        b = t.publish(q[::-1],pose(.1))
        c = t.publish(q,pose(1.))
        np.testing.assert_array_equal(a,b[::-1])
        self.assertEqual(len(set(c)&set(a)),0)

    def test_singleton_filter_preserves_endpoint(self):
        q = lines((0,6,1),(6,14,1),(0,14,3))
        s = state(q)
        s.links[0,1] = True
        score = np.array([.7,.01,.03])
        out = decode(s,s.pose,(q,np.zeros_like(q),score,s.links.astype('f4')),[],[0.,0.,.5,1.,.1])
        self.assertEqual(out.sources.tolist(),[0,1])
        self.assertTrue(out.links[0,1])
        self.assertEqual(len(s.q),3)
