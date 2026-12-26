"""Causal and gradient checks on the real Town15 parser, plus missing inputs."""
import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
import cv2
from acs_staged import protocol, sensor_batch, student, NoTrajectory, V14
from acs_v12_labels import Stream
from acs_v14 import H,W,SOURCES,LocalPrior,SharedPlan
import train_acs_staged as train


class TestAllInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert V14
        torch.manual_seed(1701)
        torch.set_num_threads(8)
        cv2.setNumThreads(1)
        m,_=protocol()
        clip=Stream(next(e for e in m['train'] if e['tag']=='expert-312'),1,hold=-1,drop=False)
        batch=clip.window(0,3,False)
        cls.raw,_,y,mask,_=sensor_batch(batch,1)
        assert not y.any() and not mask.any()
        cls.net=student().eval()
        cls.net.planner=NoTrajectory()
        with torch.inference_mode():
            cls.out=cls.net(cls.raw)

    @torch.inference_mode()
    def test_source_and_time(self):
        raw=self.raw
        out=self.out
        self.assertTrue(torch.isfinite(out['feature']).all())
        self.assertEqual(out['gates'].shape,(3,3,len(SOURCES)))
        self.assertFalse(out['support'][0,5])
        self.assertTrue(out['support'][1:,5].any())
        self.assertFalse(out['support'][:,10:12].any())
        self.assertTrue((out['support'][:,6:8]>0).all())
        self.assertTrue((out['support'][:,9]>0).all())
        self.assertFalse(out['gates'][:,:,10:12].any())
        self.assertFalse(out['xy'].any())
        self.assertTrue((out['gates'][0]!=out['gates'][2]).any())
        # Encoder inputs can include future keys. Alter only unpublished frames.
        cams={k: v if k[0]==0 else torch.zeros_like(v) for k,v in raw[1].items()}
        scans={k: v for k,v in raw[2].items() if k==0}
        a=self.net((raw[0][:1],cams,scans,raw[3]))
        torch.testing.assert_close(a['feature'][0],out['feature'][0],rtol=1.e-4,atol=2.e-5)
        step=copy.copy(raw[0][0])
        step.writes=[replace(step.writes[0],published=step.deadline+1)]
        with self.assertRaises(ValueError):
            self.net.fusion.packet(step,None,self.net.writer,{},None)

    @torch.inference_mode()
    def test_priors_and_provenance(self):
        raw=self.raw
        step=raw[0][-1]
        packet=LocalPrior(step.frame,step.deadline,(.2,.1,.01),torch.ones(H,W))
        a=self.net(raw,priors=[None,None,packet])
        self.assertTrue((a['support'][-1,10:12]>0).all())
        self.assertFalse(torch.equal(a['feature'][-1],self.out['feature'][-1]))
        self.assertTrue(torch.equal(a['feature'][:-1],self.out['feature'][:-1]))
        changed=[copy.copy(f) for f in raw[0]]
        for f in changed:
            f.goal=(.2,.4,.45,1.,0.,0.)
        b=self.net((changed,*raw[1:]))
        self.assertFalse(torch.equal(b['feature'],self.out['feature']))
        for result in (a,b):
            self.assertTrue(torch.equal(result['state'].value,self.out['state'].value))
            self.assertTrue(torch.equal(result['stamp'],self.out['stamp']))
            self.assertTrue(torch.equal(result['observed'],self.out['observed']))
        empty=copy.copy(step)
        empty.writes=[]
        empty.reset=True
        z=self.net(([empty],{},{},{}),priors=[packet])
        self.assertFalse(z['available'].any())
        self.assertFalse(z['observed'].any())
        self.assertIsNone(z['state'])
        self.assertTrue(torch.isfinite(z['feature']).all())
        for invalid in [replace(packet,frame=step.frame+1),replace(packet,published=step.deadline+1),
                        replace(packet,sigma=(-1.,0.,0.)),replace(packet,route=torch.full((H,W),float('nan')))]:
            with self.assertRaises(ValueError):
                self.net.fusion.packet(empty,None,self.net.writer,{},invalid)

    @torch.inference_mode()
    def test_mask_and_plan(self):
        try:
            self.net.fusion.disabled={'navigation','imu','front'}
            out=self.net(self.raw)
            self.assertFalse(out['support'][:,[9,7,0]].any())
            self.assertFalse(torch.equal(out['feature'],self.out['feature']))
            self.assertTrue(torch.equal(out['state'].value,self.out['state'].value))
        finally:
            self.net.fusion.disabled=frozenset()
        plan=SharedPlan().eval()
        x=out['feature']
        pred,diag=plan(x)
        self.assertEqual(pred.shape,(3,6,2))
        self.assertTrue(torch.isfinite(pred).all() and torch.isfinite(diag).all())

    def test_group_driver(self):
        # Exercise the real first progress report in main, before any update.
        import tempfile
        from pathlib import Path
        class Captured(Exception):
            pass
        def capture(path,data):
            self.assertEqual(data['group']['frames'],0)
            self.assertEqual(data['group']['parts'],45)
            self.assertEqual(data['group']['total'],10000)
            raise Captured
        with tempfile.TemporaryDirectory() as d, patch.multiple(train,ROOT=Path(d),
                setup=lambda *_:(self.net,None,None),save=capture):
            with self.assertRaises(Captured):
                train.main('cpu')

