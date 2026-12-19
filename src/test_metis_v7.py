"""CPU contracts for V7 temporal isolation, matching and hypothesis scoring."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from trace_metis_v7 import gaps
from metis_map_v7 import features,MemoryHead,LinkHead
from decode_metis_v7 import Tracks,correct,Estimate,predict
from decode_metis_v6 import Output


def fixture():
    q=np.zeros((2,12,2),'f4')
    q[0,:,0]=np.linspace(0,8,12)
    q[1,:,0]=np.linspace(8,16,12)
    pose=np.zeros((54,7))
    pose[:,0]=np.arange(len(pose))*.1
    counts=[(-1,i,i) for i in range(len(pose))]+[(0,39,29),(30,30,29),(30,50,50),(30,51,51)]
    n=len(counts)
    seg=np.tile(q,(n,1,1))
    ids=np.arange(n)*2
    return pose,dict(q=seg,origin=seg.copy(),ages=np.zeros(n*2,'f4'),counts=np.asarray(counts),
        offsets=np.arange(n+1)*2,edge=np.column_stack([ids,ids+1,np.zeros(n,int)]),
        delta=np.zeros((n,4),'f4'))


class TestMemory(unittest.TestCase):
    def test_gap_matches_exhaustive(self):
        rng=np.random.default_rng(271)
        for n in (2,5,25):
            q=rng.normal(size=(n,12,2))
            y=rng.normal(size=(9,12,2))
            links=rng.random((9,9))>.6
            val,u,v,a,b=gaps(q,y,links)
            d=np.linalg.norm(q[:,None]-y,axis=-1).mean(-1)
            expected=min(max(d[i,k],d[j,l]) for k,l in zip(*np.where(links))
                         for i in range(n) for j in range(n) if i!=j)
            self.assertAlmostEqual(val,expected)
            self.assertNotEqual(a,b)

    def test_mask_never_reads_future_and_recovery_starts_cold(self):
        pose,data=fixture()
        a=features(data,pose)
        data['q'][60:108]+=45.
        data['origin'][60:108]+=11.
        b=features(data,pose)
        # Four masked/recovery views, two lanes but only one candidate edge per view.
        for k in (0,3):
            np.testing.assert_array_equal(a[k][-8:],b[k][-8:])
        for k in (1,2):
            np.testing.assert_array_equal(a[k][a[1][:,0]>=108],b[k][b[1][:,0]>=108])
        self.assertTrue(np.all(a[-1][-4:-2]==0))
        self.assertTrue(np.all(a[-1][-2:]>0))

    def test_prior_changes_do_not_enter_cold_branch(self):
        pose,data=fixture()
        a=features(data,pose)
        data['q'][:60]+=10.
        b=features(data,pose)
        np.testing.assert_allclose(a[0][-4:],b[0][-4:])
        self.assertFalse(np.array_equal(a[0][-8:-4],b[0][-8:-4]))

    def test_no_recycled_observation(self):
        pose,data=fixture()
        data['ages'][:]=.2
        x,p,r,w=features(data,pose)
        self.assertFalse(np.any(w))
        m=MemoryHead(x.shape[1])
        with torch.no_grad():
            m.trunk[-1].bias.fill_(.5)
        d=predict(data,pose,(m,LinkHead(r.shape[1])))[0]
        self.assertFalse(np.any(d))

    def test_ids_follow_permutation_and_reset(self):
        pose,data=fixture()
        for mode in ('base','tight','wide','roles'):
            t=Tracks(mode)
            v=SimpleNamespace(q=data['q'][:2],links=np.zeros((2,2),bool))
            first=t.publish(v,pose[0])
            v.q=v.q[::-1]
            np.testing.assert_array_equal(t.publish(v,pose[1]),first[::-1])
            self.assertFalse(set(t.publish(v,pose[8]))&set(first))

    def test_profile_and_confidence_gate(self):
        from profile_metis_v7 import gain
        self.assertEqual([gain('decay',t) for t in (0,.5,1,1.5,2,2.1)],[0.,.5,1.,.5,0.,0.])
        _,data=fixture()
        q=data['q'][:2]
        adj=np.zeros((2,2),bool)
        view=Output(q,adj,np.arange(2),adj,q,np.zeros(2))
        pred=Estimate(np.ones_like(q),np.array([.3,.8]),adj,adj,np.ones(2,bool))
        change=correct(view,pred,[1.,1.,0,-.5])
        np.testing.assert_array_equal(change.q[0],q[0])
        np.testing.assert_array_equal(change.q[1],q[1]+1.)

    def test_directed_additions_only(self):
        _,data=fixture()
        q=data['q'][:2]
        adj=np.zeros((2,2),bool)
        view=Output(q,adj,np.arange(2),adj,q,np.zeros(2))
        pred=Estimate(q*0,np.ones(2),np.ones((2,2)),np.ones((2,2)),np.ones(2,bool))
        out=correct(view,pred,[0.,.8,1])
        self.assertEqual(out.links.tolist(),[[False,True],[False,False]])
        self.assertFalse(adj.any())
        self.assertIs(correct(view,pred,[0.,1.,0]),view)
