import unittest
import numpy as np
import torch
from metis_map_v5 import attach, relations, JunctionNet, WIDTH
from memory_metis_v5 import History, associate, Tracks


class GraphTests(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-8., 8., 12, dtype='f4')
        self.q = np.stack([np.stack([x,x*0.],-1), np.stack([x*1.25+18.,x*0.],-1)])
        self.a = np.zeros((2,2), bool)
        self.pose = lambda t: np.array([t, 0, 0, 0, 4*t, 0, 0])

    def test_direction(self):
        prob = np.ones((2,2), 'f4')
        np.testing.assert_array_equal(attach(self.q,self.a,prob,.9), [[0,1],[0,0]])
        self.q[1] = self.q[1,::-1]
        self.assertFalse(attach(self.q,self.a,prob,.9).any())

    def test_no_cross_sample(self):
        torch.manual_seed(21215)
        net = JunctionNet().eval()
        pair, value = relations(self.q,self.a,self.a)
        z = torch.randn(2,WIDTH)
        p, f = torch.as_tensor(pair), torch.as_tensor(value)
        a = net(z,p,f)
        b = net(torch.cat([z,z*2]),torch.cat([p,p+2]),torch.cat([f,f*2]))
        for one, both in zip(a,b):
            torch.testing.assert_close(one, both[:len(one)])

    def test_project_needs_real_history(self):
        history = History()
        current = self.q-[4.,0.]
        history.observe(self.q,self.pose(0))
        original = current.copy()
        np.testing.assert_array_equal(history.project(current,self.pose(1),True)[0],current)
        history.observe(self.q,self.pose(.1))
        first, extra = history.project(current,self.pose(1.1),True)
        self.assertTrue(extra)
        self.assertEqual(len(first), len(current))
        self.assertEqual(len(history.recent), 2)
        self.assertEqual(history.recent[-1][1][0],.1)
        self.assertFalse(history.project(current,self.pose(1.1),False)[1])
        self.assertFalse(history.project(current,self.pose(1.61),True)[1])
        np.testing.assert_array_equal(current, original)

    def test_id_competition_and_expiry(self):
        same = self.q[[0,0]]
        i,j = associate(same,same[:1],[0.,0.,0.],np.array([.08,.95]),np.ones(1),.4)
        self.assertEqual(i.tolist(),[1])
        t = Tracks(.4)
        t.trust = np.ones(2)
        first = t.publish(self.q,self.pose(0))
        after = t.publish(self.q,self.pose(1))
        self.assertFalse(set(first)&set(after))
        self.assertEqual(len(set(after)),len(after))

    def test_learned_matching_cannot_share_an_id(self):
        from match_metis_v5 import assign
        a,b = np.where(np.ones((2,2)))
        i,j = assign(a,b,np.array([4.,2.,1.,6.]),2,2,1.)
        self.assertEqual(list(zip(i,j)),[(0,0),(1,1)])
        i,j = assign(a[:1],b[:1],np.array([1.]),2,2,1.)
        self.assertEqual(list(zip(i,j)),[(0,0)])

    def test_unobserved_and_old_references_cannot_link(self):
        from match_metis_v5 import describe, Matcher, LearnedTracks
        track = LearnedTracks(Matcher(),1.)
        obs = self.q, self.a, np.zeros((2,350),'f4'), self.a, self.pose(0)
        track.current = describe(obs,self.q,np.ones((2,2)))
        first = track.publish(self.q,self.pose(0))
        after = track.publish(self.q,self.pose(1))
        self.assertFalse(set(first)&set(after))

    def test_projection_requires_window_support(self):
        h = History()
        q = self.q.copy()
        q[1,:,0] -= 3.
        h.observe(q,self.pose(0))
        h.observe(q,self.pose(.1))
        out,extra = h.project(q-[4.,0.],self.pose(1.1),True)
        self.assertEqual(extra,[])
        self.assertTrue(np.isfinite(out).all())

    def test_smoothing_preserves_a_moving_window(self):
        from smooth_metis_v5 import Filter
        f = Filter((.8,.55,4.))
        u = np.ones(len(self.q))
        q = self.q.copy()
        q[:, :, 0] = np.linspace(-8.,28.,12)
        q[1,:,1] = 4.
        for k in range(20):
            smoothed = f.update(q,self.pose(k*.1),u)
            np.testing.assert_allclose(smoothed,q,atol=.0001)
        self.assertEqual(f.update(q[:0],self.pose(2.),u[:0]).shape,(0,12,2))

    def test_reset_on_gap(self):
        from smooth_metis_v5 import Filter
        f = Filter((.8,.55,3.))
        u = np.ones(len(self.q))
        f.update(self.q,self.pose(0),u)
        np.testing.assert_array_equal(f.update(self.q+.1,self.pose(.6),u),self.q+.1)

    def test_recent_requires_connected_evidence(self):
        from recent_metis_v5 import Recent
        for link,score,expected in [(True,.95,2),(False,.95,1),(True,.1,1)]:
            model = Recent((.86,.3,.25))
            edges = self.a.copy()
            edges[0,1] = link
            model(self.q,edges,self.pose(0),np.array([.9,score]))
            for i in range(1,6):
                q = self.q[:1]-np.array([.4*i,0.],'f4')
                out, graph = model(q,edges[:1,:1],self.pose(.1*i),np.ones(1))
                self.assertEqual(len(out),expected if i<=3 else 1)
                self.assertEqual(graph.shape,(len(out),len(out)))
                if len(out)>1:
                    self.assertTrue(graph[0,1])
                    self.assertFalse(graph[1,0])

    def test_empty_stream_cannot_invent_support(self):
        from recent_metis_v5 import Recent
        model = Recent((.86,.3,.25))
        model(self.q,np.array([[0,1],[0,0]],bool),self.pose(0),np.ones(2))
        self.assertFalse(len(model(self.q[:0],self.a[:0,:0],self.pose(.1),np.zeros(0))[0]))
