"""Offline safeguards for trajectory supervision, split identity and sensors."""
import unittest
import torch
from data_acs_v156 import read, OUT, WINDOW, N
from train_acs_v156 import loss_terms,curvature,segments
from collect_acs_v156 import conditions


class TestControls(unittest.TestCase):
    def test_masks(self):
        y=torch.tensor([[[0.,0.],[0.,0.],[.4,.02],[1.,.2],[1.6,.5],[3.,.9]]])
        v=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
        self.assertEqual(float(sum(loss_terms(y,y,v).values())),0.)
        x=(y+.2).requires_grad_()
        z=loss_terms(x,y,v)
        flip=torch.tensor([1.,-1.])
        for key,t in loss_terms(x*flip,y*flip,v).items():
            torch.testing.assert_close(t,z[key])
        sum(z.values()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(x.grad[:,-1].abs().sum()),0.)
        stationary=loss_terms(x,y*0,v)
        self.assertEqual(float(stationary['heading'].detach()+stationary['curvature'].detach()),0.)

    def test_curve(self):
        a=torch.arange(1,7)*.2
        y=torch.stack([5*torch.sin(a),5*(1-torch.cos(a))],-1)[None]
        k=curvature(segments(y))
        torch.testing.assert_close(k,torch.full_like(k,.2),rtol=.001,atol=.00001)
        x=torch.zeros_like(y,requires_grad=True)
        loss=sum(loss_terms(x,y,torch.ones(1,6,dtype=torch.bool)).values())
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()),0.)

    def test_partition(self):
        sites=read(OUT/'corridors.json')
        self.assertEqual(len(set(p['path_id'] for p in sites)),18)
        self.assertEqual(sum(p['split']=='train' for p in sites),12)
        self.assertTrue(all(p['guard']>=75 for p in sites))
        self.assertEqual(N%WINDOW,0)
        cases=[conditions(j,'recover') for j in range(6,18)]
        self.assertEqual(len({p[0] for p in cases}),4)
        self.assertEqual(len({(p[1]>0,p[2]>0) for p in cases}),4)
        self.assertTrue(all(conditions(j,'launch')[0]==0 for j in range(18)))

    def test_metrics(self):
        from evaluate_acs_v156 import metrics,score
        v=torch.ones(5,6,dtype=torch.bool)
        y=torch.zeros(5,6,2)
        y[:,:,0]=torch.arange(1,7)
        x=y.clone()
        x[:,1,1]=.3
        m=metrics(x,y,v,torch.zeros(5))
        self.assertAlmostEqual(m['bias'],-.3,places=5)
        self.assertEqual(m['launch'],5)
        self.assertGreater(m['heading'],0)
        self.assertAlmostEqual(metrics(y,y,v,torch.zeros(5))['speed'],0.)
        self.assertEqual(metrics(y,y,v,torch.zeros(5))['ade'],0.)

    def test_no_tracker_changes(self):
        import ast
        from pathlib import Path
        for path in ('test_bev.py','diagnose_acs_v156.py','train_acs_v156.py','evaluate_acs_v156.py','held_acs_v156.py'):
            ast.parse(Path(path).read_text())
        from diagnose_acs_v156 import point
        import numpy as np
        a=np.zeros((3,9))
        a[:,4]=np.array([0.,.05,.1])
        a[:,0]=a[:,4]
        a[:,8]=1
        item=point(dict(measured_speed=1.,prediction=dict(
            path=[[j,0.,2.] for j in range(1,7)],native=dict(road=a.tolist(),first_read=False))))
        self.assertEqual(item['gap'],0.)
        self.assertEqual(item['aim_x'],3.)
