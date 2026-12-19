"""Geometry, per-view isolation and causal read/write tests for the camera-map experiment."""
import unittest
from types import SimpleNamespace
import torch

from bev_policy import MetisBEV, CAMERAS, camera_projection, plane
from camera_calibration_hint import camera_parameters
from learned_camera_lift import LearnedCameraLift
from metis_joint_data import RIG
from metis_camera_map import CameraMapAttention


class CameraMapTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(719)
        torch.set_num_threads(2)
        self.model=CameraMapAttention()
        self.rig=camera_parameters(RIG,CAMERAS)
        x,y=plane()
        self.enc=SimpleNamespace(plane_x=x,plane_y=y)
        for k in ('motion_grid','warp_old'):
            setattr(self.enc,k,getattr(MetisBEV,k).__get__(self.enc))
        self.tokens=torch.randn(3,4,336,64)
        self.lidar=torch.zeros(3,5,32,32)
        self.lidar[:,0]=.6
        self.step=torch.tensor([[0.,0.,0.],[.4,-.01,.01],[.4,.02,-.01]])
        self.history=torch.randn(3,5,32,32)
        self.args=[self.tokens,self.rig.expand(3,-1,-1),self.lidar,self.history,self.step]

    def test_rig_and_invalid_camera(self):
        expected,valid=camera_projection(RIG,height_m=0.)
        uv,mask=self.model.project(self.rig[None])
        torch.testing.assert_close(valid,mask[0,:,0])
        torch.testing.assert_close(expected[valid.bool()],uv[0][valid.bool()],atol=2e-5,rtol=0.)
        damaged=self.rig.clone()
        damaged[2]=float('nan')
        uv,mask=self.model.project(damaged[None])
        self.assertTrue(uv.isfinite().all())
        self.assertFalse(mask[0,2].any())

    def test_single_view_context(self):
        lift=LearnedCameraLift(4,32)
        images=torch.rand(4,3,64,96)
        features=torch.randn(4,12,7,12)
        before,after=[],[]
        lift(images,features,self.lidar[:1],4,False,view_features=before)
        images[1].zero_()
        features[1].zero_()
        lift(images,features,self.lidar[:1],4,False,view_features=after)
        self.assertTrue(torch.equal(before[0][:,[0,2,3]],after[0][:,[0,2,3]]))
        self.assertFalse(torch.equal(before[0][:,1],after[0][:,1]))

    def test_read_then_commit(self):
        m=self.model
        full=m(self.enc,*self.args,None)
        self.assertFalse(full['delta'][0].any())
        self.assertFalse(full['mass'][0].any())
        self.assertFalse(full['valid'][0].any())
        self.assertTrue(full['delta'][1:].abs().sum()>0.)
        self.assertTrue(full['valid'][1:].all())
        state=None
        for i in range(3):
            o=m(self.enc,*(v[i:i+1] for v in self.args),state)
            state=o['memory']
            for key in ('delta','mass','adjusted'):
                torch.testing.assert_close(full[key][i],o[key][0],rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(state,full['memory'])
        with torch.no_grad():
            m.pose[-1].bias.fill_(.5)
        alt=m(self.enc,*self.args,None)
        self.assertFalse(torch.equal(alt['adjusted'],full['adjusted']))
        self.assertTrue(torch.equal(alt['memory'],full['memory']))
        m.read_enabled=False
        off=m(self.enc,*self.args,None)
        self.assertFalse(off['delta'].any())
        self.assertTrue(torch.equal(off['memory'],full['memory']))

    def test_cross_view_control_preserves_local_queries(self):
        lift=LearnedCameraLift(4,32)
        images=torch.rand(4,3,64,96)
        features=torch.randn(4,12,7,12)
        a,b=[],[]
        standard=lift(images,features,self.lidar[:1],4,False)[0]
        separate=lift(images,features,self.lidar[:1],4,False,view_features=a)[0]
        lift.keep_view_context=True
        kept=lift(images,features,self.lidar[:1],4,False,view_features=b)[0]
        torch.testing.assert_close(kept,standard,atol=0,rtol=0)
        torch.testing.assert_close(a[0],b[0],atol=0,rtol=0)
        self.assertFalse(torch.equal(separate,kept))

    def test_motion_and_invalid_support(self):
        memory=torch.zeros(1,22,32,32)
        memory[:,-1,11,16]=1
        a=torch.zeros(1,4,16,32,32)
        mask=torch.zeros(1,4,1,32,32)
        h,_=self.model.stream(self.enc,a,mask,self.lidar[:1],torch.tensor([[36/32,0.,0.]]),memory)
        self.assertAlmostEqual(float(h[0,-1,10,16]),1.,places=5)
        self.step[1,0]=float('nan')
        self.lidar[2,3]=1.
        o=self.model(self.enc,*self.args,None)
        self.assertFalse(o['mass'].any())
        self.assertFalse(o['delta'].any())

    def test_future_and_other_views(self):
        base=self.model(self.enc,*self.args,None)
        self.tokens[2,1].zero_()
        alt=self.model(self.enc,*self.args,None)
        torch.testing.assert_close(base['delta'][:2],alt['delta'][:2])
        torch.testing.assert_close(base['mass'][:,0],alt['mass'][:,0])
        self.assertNotEqual(float((base['mass'][2,1]-alt['mass'][2,1]).abs().sum().detach()),0.)


if __name__=='__main__':
    unittest.main()
