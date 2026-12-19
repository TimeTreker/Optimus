import unittest

import torch
from torch import nn
from acs_bev import C,V,SourceMap,masked_weights
from bev_policy import plane
from camera_calibration_hint import camera_parameters
from metis_joint_data import CAMERAS,RIG


class Static:
    def motion_grid(self, motion):
        x,y = plane(32)
        return torch.stack((y/16,(x-10)/18),-1)[None]


class TestSources(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.m = SourceMap().eval()
        self.encoder = Static()
        self.state = torch.zeros(1,V,C+2,32,32)
        self.step = torch.zeros(1,3)
        self.kv = torch.randn(1,V,2*C,4,32,32)
        self.mask = torch.zeros(1,V,4,32,32,dtype=torch.bool)

    def advance(self,state,ms):
        return self.m.advance(self.encoder,state,self.step,torch.tensor(ms*1000),
                              self.kv,self.mask)[0]

    def test_empty(self):
        self.assertTrue(torch.equal(self.state,self.advance(self.state,100)))
        w = masked_weights(torch.randn(1,V,4,32,32),self.mask,2)
        self.assertTrue(torch.equal(w,torch.zeros_like(w)))

    def test_independent(self):
        self.mask[:,4,0] = True
        s = self.advance(self.state,0)
        self.assertFalse(s[:,:4].any())
        self.assertTrue(s[:,4,C].all())
        self.mask.zero_()
        self.mask[:,0,0] = True
        t = self.advance(s,100)
        self.assertTrue((t[:,4,-1]==100000).all())
        self.assertFalse(t[:,0,-1].any())
        self.assertTrue(torch.allclose(t[:,4,C],torch.full_like(t[:,4,C],.94)))
        self.assertFalse(self.advance(t,1110)[:,4].any())

    def test_clock_and_reset(self):
        self.mask[:,3,0] = True
        s = self.advance(self.state,0)
        self.mask.zero_()
        a = self.advance(s,100)
        b = self.advance(self.advance(s,50),50)
        self.assertTrue(torch.allclose(a,b,atol=.0001))
        self.assertFalse(self.advance(s,1001).any())
        self.step.fill_(float('nan'))
        self.assertFalse(self.advance(s,100).any())

    def test_masked(self):
        self.mask[:,1,0] = True
        z = self.advance(self.state,100)
        self.kv[:,2:] = 1000
        self.assertTrue(torch.equal(z,self.advance(self.state,100)))

    def test_anchors(self):
        rig = camera_parameters(RIG,CAMERAS)[None]
        _,m = self.m.anchors(rig,torch.zeros(1,5,32,32))
        self.assertTrue(m[:,:,0].any())
        self.assertFalse(m[:,:,1:].any())
        rig[:,0] = float('nan')
        g,m = self.m.anchors(rig,torch.ones(1,5,32,32))
        self.assertTrue(g.isfinite().all())
        self.assertFalse(m[:,0].any())
        self.assertTrue(m[:,1:,2].any())


if __name__=='__main__':
    unittest.main()
