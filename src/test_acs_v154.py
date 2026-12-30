"""Regression checks for the V1.54 data path. Requires V1.54's recorded pilot."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import torch

from data_acs_v154 import OUT, read, clips, Capture, burst
from train_acs_v154 import imitation
from trace_acs_v154 import select
from metis_town15_live import tracking_path


class TestLaunch(unittest.TestCase):
    def test_split(self):
        s=read(OUT/'corridors.json')
        self.assertEqual(len(s),20)
        self.assertEqual(len({a['path_id'] for a in s}),20)
        self.assertEqual(sum(a['split']=='train' for a in s),15)
        self.assertTrue(all(a['guard']>=75 for a in s))

    def test_causality(self):
        site=read(OUT/'corridors.json')[0]
        clip=Capture(site,'laser','launch')
        rec=copy.deepcopy(read(OUT/'laser'/(site['tag']+'-launch')/'record.json'))
        for j,r in enumerate(rec['rows']):
            r['label_pose']['xyz_m'][1]+=j*.55
            r['offset_right']+=4.
            r['teacher_steer']=-1.
            if j>5:
                r['vehicle']['speed_mps']+=7
                r['imu']['compass_rad']+=.2
        with patch('data_acs_v154.read',return_value=rec):
            other=Capture(site,'laser','launch')
        self.assertFalse(np.allclose(clip.labels[0],other.labels[0]))
        for a,b in zip(clip.steps[:6],other.steps[:6]):
            np.testing.assert_array_equal(a.road,b.road)
            self.assertEqual((a.motion,a.ego,a.pose,a.goal,a.writes),(b.motion,b.ego,b.pose,b.goal,b.writes))
            self.assertTrue(all(w.published<=a.deadline for w in a.writes))
        raw,_,_=burst(clip,0,3)
        self.assertEqual(len(raw[1]),0)
        self.assertEqual(len(raw[2]),3)

    def test_mirror_and_mask(self):
        y=torch.tensor([[[.1,.1],[.7,.2],[1.4,.3],[2.6,.9],[4.,1.5],[5.,2.]]])
        x=y.clone().requires_grad_()
        v=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
        ego=torch.zeros((1,6))
        self.assertEqual(imitation(x,y,v,ego).item(),0)
        delta=torch.tensor([.38,.15])
        loss=imitation(x+delta,y,v,ego)
        sign=torch.tensor([1.,-1.])
        torch.testing.assert_close(loss,imitation((x+delta)*sign,y*sign,v,ego))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[:,-1].abs().sum(),0)
        self.assertGreater(x.grad[0,1,0].item(),0)
        path=tracking_path(y[0])
        torch.testing.assert_close(path[:2,2].mean(),y[0,1,0])
        self.assertAlmostEqual(float(select(path.tolist(),0)[1]),-1.5)
        self.assertIsNone(select([[.1,0.]]*6,0))
