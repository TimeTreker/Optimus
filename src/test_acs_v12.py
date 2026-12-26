import json
import unittest
import numpy as np
import torch
from acs_v12 import ACS12,Options,reference,MotionWriter
from acs_v12_labels import assignment,correspondence,Stream,ids,table,rot
from acs_native import Snapshot,N
from acs_native_data import ROOT,read,digest
from acs_v12_loss import depth_pairs


class Test12(unittest.TestCase):
    def test_causal_clock_gap_and_end(self):
        times=np.arange(50)*100000
        times[12:]+=200000
        ix=correspondence(times)
        self.assertEqual(ix[0,0],6)
        self.assertEqual(ix[7,0],-1)
        self.assertEqual(ix[-1,0],-1)
        self.assertTrue((ix[-5:]==-1).all())

    def test_local_goal(self):
        from acs_v12 import read_goal
        from acs_v12_local import LocalClip
        from acs_native_stream import Clip
        from unittest.mock import patch
        import acs_v12_local
        e=read(ROOT/'manifest.json')['train'][0]
        ref=Clip(e,1)
        rows,metadata=acs_v12_local.load(e)
        for row in rows:
            del row['gnss']
            del row['imu']['compass_rad']
        with patch.object(acs_v12_local,'load',side_effect=AssertionError('no recording metadata')):
            actual=LocalClip(e,1)
        self.assertEqual(actual.steps,ref.steps)
        np.testing.assert_array_equal(actual.labels,ref.labels)
        np.testing.assert_array_equal(actual.valid,ref.valid)
        self.assertAlmostEqual(float(actual.transform[0,0,0]@actual.transform[0,0,1]),0.,places=6)
        ego=torch.tensor([[1.,0.],[0.,1.]])
        goal=torch.tensor([[.5,0.,.5,0.,0.,0.]]).expand(2,-1)
        shifted=read_goal(goal,ego)
        self.assertAlmostEqual(float(shifted[0,0]),(20-.9)/40,places=6)
        self.assertLess(float(shifted[1,1]),0.)

    def test_reference(self):
        car=torch.tensor([[.5,0],[.5,.1],[.5,-.1]])
        straight=reference(car)
        self.assertEqual(straight[0,-1,0].item(),18.)
        arc=reference(car,True)
        torch.testing.assert_close(arc[0],straight[0])
        self.assertGreater(float(arc[1,-1,1]),0.)
        torch.testing.assert_close(arc[1,:,1],-arc[2,:,1])

    def test_collision(self):
        p=np.zeros((48,12,2))
        p[:,:,0]=np.arange(12)
        self.assertEqual(len(set(assignment(p))),48)

    def test_sources(self):
        m=read(ROOT/'manifest.json')
        self.assertEqual(m['locked'],6)
        self.assertEqual(digest((ROOT/'manifest.json').read_bytes()),read('/baseline/web/nav-v1/summary.json')['manifest'])
        self.assertEqual(sum(e['n'] for e in m['train']),444877)
        self.assertEqual(sum(e['n'] for e in m['dev']),9598)
        for e in m['train']+m['dev']:
            ex,ix,_=ids(e)
            self.assertEqual(len(ix),e['n'])
            self.assertTrue((table(ex,'lane_count')[ix]<=64).all())

    def test_dynamic_ttl(self):
        writer=MotionWriter(Options())
        x,s=writer.empty()
        s[:,0]=1000
        snap=Snapshot(x,s,(0.,0.,0.),1,1000)
        self.assertTrue((writer.warp(snap,(0.,0.,0.),4000)[1][:,0]==1000).all())
        self.assertTrue((writer.warp(snap,(0.,0.,0.),1200000)[1]==-1).all())

    @torch.no_grad()
    def test_prefix_and_auxiliary(self):
        e=read(ROOT/'manifest.json')['train'][0]
        c=Stream(e,0,hold=1,drop=False)
        raw,aux,y,valid,labels=c.window(0,3,True)
        self.assertTrue(all(k[1]!=1 for k in raw[1]))
        self.assertTrue(any(k[1]==1 for k in aux[0]))
        self.assertFalse(any(hasattr(r,'label_pose') for r in raw[0]))
        self.assertEqual(raw[0][0].motion[:2],(0.,0.))
        self.assertFalse(labels['links'][:,1][~labels['links'][:,0]].any())
        n=ACS12().eval()
        with torch.autocast('cpu',dtype=torch.bfloat16):
            out=n(raw,auxiliary=True)
            self.assertEqual(tuple(out['forecast'].shape),(3,6,N,20))
            labels['state'].fill_(3)
            labels['centers'].fill_(1000.)
            for key,rgb in aux[0].items():
                if key[1]==1:
                    rgb.zero_()
            after=n(raw)
            for key in ('feature','stamp','xy','surface','chart','score','flow'):
                torch.testing.assert_close(after[key],out[key],rtol=0,atol=0)
            self.assertNotIn('forecast',after)
            for (i,m),image in raw[1].items():
                if i>=2:
                    image.zero_()
            for i,(x,cell) in raw[2].items():
                if i>=2:
                    x.zero_()
            raw[0][-1].motion=(10.,1.,-3.,-3.)
            changed=n(raw)
        self.assertFalse(torch.equal(out['feature'][2:],changed['feature'][2:]))
        for key in ('feature','stamp','xy','surface','chart','score','flow'):
            torch.testing.assert_close(changed[key][:2],out[key][:2],rtol=0,atol=0)
        self.assertFalse((out['stamp'][:,:,1]>=0).any())
        self.assertFalse((out['observed']&out['history']).any())
        torch.testing.assert_close(out['xy'],reference(out['ego']))
        self.assertTrue(depth_pairs(out,raw)[2].any())
        for step,stamps in zip(raw[0],out['stamp']):
            self.assertFalse((stamps>step.deadline).any())
