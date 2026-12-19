"""Static support, missing input, calibration sign and causal feature-map checks."""
import unittest
import numpy as np
import torch

from lidar_camera_alignment import CameraYaw,project
from local_lidar_map import icp,move,LocalMap,visible
from metis_joint_data import RIG
from feature_slam import localize,innovation
import test_metis_camera_map as fixture


class GeometryTests(unittest.TestCase):
    def test_registration(self):
        points=np.random.default_rng(400).uniform((-20,-20,.3),(20,20,4),(1400,3)).astype('f4')
        t=np.eye(3,dtype='f4')
        t[:2,2]=[.08,-.03]
        delta,stats=icp(points,move(points,t))
        self.assertTrue(stats['ok'] and stats['refined'])
        self.assertLess(stats['residual'],stats['prior'])
        np.testing.assert_allclose(delta,t,atol=.001)
        self.assertFalse(icp(points[:30],points)[1]['ok'])
        self.assertFalse(icp(points,points+100)[1]['ok'])
        self.assertFalse(icp(points,points)[1]['refined'])

    def test_reset_and_visibility(self):
        cloud=np.empty((0,4),dtype='f4')
        m=LocalMap(RIG['lidar'])
        for time in (0.,1.,1.,.5):
            p,v,e=m.observe(cloud,np.zeros(3),time)
            self.assertEqual(len(p)+len(e)+v['past'],0)
        with self.assertRaises(ValueError):
            m.observe(cloud,np.zeros(3),float('nan'))
        self.assertFalse(m.frames)
        mask=visible(np.array([[8.,0.,0.],[20.,0.,0.],[0.,20.,0.]]),np.array([[8.,0.,0.]]))
        self.assertEqual(mask.tolist(),[True,False,True])

    def test_sparse_camera(self):
        cam=RIG['front']
        blank=np.zeros((270,480),'f4')
        empty=CameraYaw()
        for _ in range(12):
            self.assertEqual(empty.observe(np.empty((0,3),'f4'),blank,cam,0.)['delta'],0)
        # Render simulated vertical lines at known image coordinates.
        points=np.array([[20.,i,1.] for i in np.arange(-16,17,1.5)],'f4')
        x,y,z=project(points,cam,[0.])
        u=np.arange(blank.shape[1])
        stripe=np.exp(-.5*((u[None,:]-x[0,:,None])/.95)**2).max(0)
        response=(blank+stripe).astype('f4')
        for bias in (-1.,0.,1.):
            solver=CameraYaw()
            for _ in range(12):
                d=solver.observe(points,response,dict(cam,mount=dict(cam['mount'],yaw_deg=bias)),bias)
            self.assertLessEqual(abs(bias+d['delta']),.42)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        data=fixture.CameraMapTest()
        data.setUp()
        self.enc=data.enc
        self.obs=torch.randn(1,1,16,32,32)*.23
        self.mask=torch.ones(1,1,1,32,32)
        self.scan=torch.zeros(1,5,32,32)
        self.scan[:,0]=torch.rand(1,32,32)
        self.old=torch.cat((self.obs[:,0],self.scan,self.mask[:,0]),1)

    def test_relocalization_and_rejection(self):
        zero=torch.zeros(1,3)
        _,s=localize(self.enc,self.obs,self.mask,self.scan,self.old,zero,zero)
        self.assertFalse(s['used'])
        for sign in (-1,1):
            motion=torch.tensor([[.1,.25,.01]])*sign
            update,s=localize(self.enc,self.obs,self.mask,self.scan,self.old,motion,zero)
            self.assertTrue(s['used'])
            self.assertLess(update.norm(),motion.norm())
            for old in (None,torch.zeros_like(self.old)):
                reject,s=localize(self.enc,self.obs,self.mask,self.scan,old,motion,zero)
                self.assertTrue(torch.equal(reject,motion))
                self.assertFalse(s['used'])

    def test_increment(self):
        w=self.mask*.7
        frame,delta,alpha,support=innovation(self.old,w,self.obs,self.scan)
        self.assertTrue(torch.equal(frame,.7*self.old[:,:-1]))
        self.assertFalse(delta.any())
        fresh=innovation(torch.zeros_like(self.old),w,self.obs,self.scan)
        self.assertTrue(torch.equal(fresh[1],frame))
        hidden=innovation(self.old,w*0,self.obs,self.scan)
        self.assertFalse(hidden[0].any() or hidden[1].any())
