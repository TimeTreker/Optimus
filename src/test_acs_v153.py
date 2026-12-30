import unittest
import math
import numpy as np
import torch
from route_acs_v153 import road_packet
from acs_v153 import RoadRead,C
from sparse_nav import SDRouteProgress


def nav(points,turns=()):
    return SDRouteProgress(dict(points=np.degrees(np.array(points)/6371000.)[:,::-1],
                                anchor_indices=[0,len(points)-1],turns=turns))


def sample(compass=0.,speed=0.,yaw=0.):
    return dict(vehicle=dict(speed_mps=speed),imu=dict(compass_rad=compass,gyro_radps=[0.,0.,yaw]))


class TestLocalRoad(unittest.TestCase):
    def test_invariance(self):
        s=nav([[0.,0.],[0.,130.]])
        route=[]
        for x in (-3.4,0,3.4):
            s.observe(*np.degrees(np.array([10.,x])/6371000.))
            route.append(road_packet(s,sample(),True))
        np.testing.assert_allclose(route[0],route[-1],atol=1e-5)
        np.testing.assert_allclose(route[1][:,:2]*40,np.column_stack([np.arange(-4,61,2),np.zeros(33)]),atol=1.e-5)
        self.assertFalse(route[0][:,7].any())

    def test_window(self):
        s=nav([[0.,0.],[0.,80.],[14.,80.]],[(1,2,'right')])
        first=road_packet(s,sample(),True)
        self.assertFalse(first[:,5:8].any())
        self.assertFalse(first[:2,8].any())
        s.distance=40.
        turn=road_packet(s,sample(),True)
        self.assertGreater(turn[:,6].sum(),0)
        self.assertEqual(turn[:,7].sum(),1)
        self.assertAlmostEqual(turn[turn[:,7]>0,1].item()*40,-14,places=4)
        self.assertFalse(road_packet(s,sample(),False)[:,7].any())
        self.assertTrue((turn[turn[:,8]==0]==0).all())

    def test_partial_end(self):
        s=nav([[0.,0.],[0.,23.]])
        s.distance=10.
        r=road_packet(s,sample(),True)
        self.assertEqual(r[:,8].sum(),10)
        self.assertEqual(r[9,7],1.)
        self.assertAlmostEqual(40*r[9,4],13,places=5)
        self.assertFalse(r[10:].any())

    def test_rotation(self):
        s=nav([[0.,0.],[100.,0.]])
        r=road_packet(s,sample(math.pi/2,10.,.2),True)
        np.testing.assert_allclose(r[3,:2]*40,[2*math.cos(.015),2*math.sin(.015)],atol=1e-5)

    def test_attention(self):
        model=RoadRead().eval()
        r=torch.tensor(road_packet(nav([[0.,0.],[0.,30.]]),sample(),True))[None]
        v,a,e=torch.randn(1,200,C),torch.ones(1,200,10),torch.zeros(1,6)
        out=model(v,a,e,r)
        r[:,:2,:8]=100
        for x,y in zip(out,model(v,a,e,r)):
            torch.testing.assert_close(x,y)
        r[:,4:,1]+=1
        self.assertFalse(torch.allclose(out[1],model(v,a,e,r)[1]))
