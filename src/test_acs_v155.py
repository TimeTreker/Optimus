"""Causal packet, state continuity and test-split checks for V1.55."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch
from data_acs_v155 import OUT,PREV,read,clips,Capture,burst,N
from train_acs_v155 import loss_fn,WINDOW,errors


class TestCurves(unittest.TestCase):
    def test_split(self):
        sites=read(OUT/'corridors.json')
        self.assertEqual(len({s['path_id'] for s in sites}),16)
        self.assertEqual(len([s for s in sites if s['split']=='hold']),4)
        self.assertTrue(all(s['guard']>=75 for s in sites))
        self.assertTrue({s['tag'] for s in sites}.isdisjoint(s['tag'] for s in read(PREV/'corridors.json')))
        self.assertEqual(N%WINDOW,0)
        for s in sites:
            self.assertIn(s['kind'],('left','right','ordinary'))

    def test_causal(self):
        site=read(OUT/'corridors.json')[0]
        c=Capture(site,'laser')
        rec=copy.deepcopy(read(OUT/'laser'/c.stats['id']/'record.json'))
        for j,r in enumerate(rec['rows']):
            r['label_pose']['xyz_m'][1]+=j*.55
            r['teacher_steer']=-1.
            r['offset_right']-=5.
            if j>11:
                r['vehicle']['speed_mps']+=7.
                r['imu']['compass_rad']+=.2
        with patch('data_acs_v154.read',return_value=rec):
            other=Capture(site,'laser')
        self.assertFalse(np.allclose(c.labels[0],other.labels[0]))
        for a,b in zip(c.steps[:12],other.steps[:12]):
            np.testing.assert_array_equal(a.road,b.road)
            self.assertEqual((a.motion,a.ego,a.pose,a.goal,a.writes),(b.motion,b.ego,b.pose,b.goal,b.writes))
            self.assertTrue(all(w.published<=a.deadline for w in a.writes))
        raw,_,v=burst(c,0,WINDOW)
        second,_,_=burst(c,WINDOW,WINDOW)
        self.assertTrue(v.all() and raw[0][0].reset and not second[0][0].reset)
        self.assertLess(raw[0][-1].deadline,second[0][0].deadline)
        self.assertEqual(len(raw[1]),0)

    def test_bias_sign(self):
        y=torch.ones(4,6,2)
        valid=torch.ones(4,6,dtype=torch.bool)
        car=torch.ones(4,6)
        x=y.clone()
        x[:,1,1]-=.25
        x[0,1,1]=24.
        valid[0,1]=False
        m=errors(x,y,valid,car)
        self.assertAlmostEqual(m['right_bias'],.25)
        self.assertAlmostEqual(m['lat1_p95'],.25)

    def test_equivariance_and_mask(self):
        y=torch.tensor([[[.2,.1],[.8,.1],[1.4,.4],[2.8,1.],[4.,1.6],[5.,2.]]])
        x=y.clone().requires_grad_()
        valid=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
        car=torch.zeros((1,6))
        self.assertEqual(float(loss_fn(x.detach(),y,valid,car)),0.)
        d=torch.tensor([.2,.25])
        loss=loss_fn(x+d,y,valid,car)
        flip=torch.tensor([1.,-1.])
        torch.testing.assert_close(loss,loss_fn((x+d)*flip,y*flip,valid,car))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[:,-1].abs().sum(),0.)
        self.assertGreater(x.grad[0,1,1].item(),0.)
