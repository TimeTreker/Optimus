import unittest
import torch
import numpy as np
from native_raster import SIZES, Raster, gather, sampling, LOW, SPAN
from metis_native import NativeMetisBEV
from prepare_fusion5k import RIG


class NativeTests(unittest.TestCase):
    def test_dense_equals_sparse(self):
        for n in SIZES:
            rng=np.random.default_rng(42)
            grid=rng.integers(0,256,(2,n,n,6),dtype='u1')
            ij=rng.integers(0,n,(2,12,3,2))
            ij[0,0]=[[0,0],[0,n-1],[n-1,n-1]]
            xy=LOW+(ij+.5)*SPAN/n
            plan=[(np.arange(2),xy,np.zeros(2,bool))]*2
            patches=gather(grid,plan,n)
            model=NativeMetisBEV(n)
            dense=model.dense(torch.from_numpy(grid))
            sparse=model.sparse(torch.from_numpy(patches))[:,:,:,0]
            expected=dense[np.arange(2)[:,None,None],ij[...,0],ij[...,1]]
            torch.testing.assert_close(sparse,expected,atol=2.e-6,rtol=1.e-5)

    def test_true_subcells(self):
        cameras=np.zeros((4,270,480,3),'u1')
        for n in SIZES:
            r=Raster(RIG,n)
            point=np.array([*list(LOW+(np.array([95,66])+.25)*SPAN/128),.1])-r.mount
            def count(d):
                cloud=np.array([[*point,.6],[*(point+[0,d,0]),.7]],'f4')
                return (r(cameras,cloud)[:,:,3]>0).sum()
            self.assertEqual(count(.125),1 if n==128 else 2)
            for v in range(4):
                single=cameras.copy()
                single[v]=255
                self.assertGreater(int(r(single,np.empty((0,4)))[:,:,0].sum()),0)

    def test_blind_and_cold(self):
        pose=np.zeros((60,7))
        pose[:,0]=np.arange(60)*.1
        pose[:,4]=np.arange(60)*.5
        data=dict(counts=np.array([[-1,0,0],[0,39,29],[30,49,29],[30,50,50],[30,55,55]]),
                  offsets=np.arange(6),q=np.zeros((5,12,2),'f4'))
        a,b=sampling(data,pose)
        self.assertEqual(a[0].tolist(),[0,29,29,50,55])
        self.assertEqual(b[0].tolist(),[0,25,25,50,51])
        self.assertEqual(b[2].tolist(),[True,False,False,True,False])
        self.assertAlmostEqual(a[1][1,0,0,0],5.)
        for n in SIZES:
            raw=np.zeros((60,n,n,6),'u1')
            raw[30:50]=255
            self.assertFalse(gather(raw,[a,b],n).any())
        data['counts'][2,2]=33
        with self.assertRaises(AssertionError):
            sampling(data,pose)
