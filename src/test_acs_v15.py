"""Real Town15 gradient and isolation checks before the single-group run."""
from pathlib import Path
import sys
import time
import unittest
import torch
import numpy as np
from acs_v15 import (attach, cached, VERSION, setup, CONTROL, inputs)
from acs_v15_priors import selected, LocationStream, messages
from acs_staged import WEB, ROOT, read, save, protocol, PERCEPTION, update, optimizer, magnitude, digest, weights
from acs_v12_labels import Stream


def check():
    m,ref=protocol()
    tr,dev,ix=selected()
    parent=read(CONTROL/'web/pilot.json')
    assert parent['seed']==ref['seed']==1701 and parent['manifest']==ix['manifest']
    assert parent['source']==digest(Path('acs_staged.py').read_bytes())
    assert parent['fusion_source']==digest(Path('acs_v14.py').read_bytes())
    assert parent['initial']==digest(Path('/v12/start.pt').read_bytes())
    assert parent['loss']==weights(1)
    assert ix==read(CONTROL/'web/groups-10k.json')
    models=setup('cpu')
    net=models[0]
    opt=optimizer(net,'cpu')
    evidence=[]
    for kind in ('expert','scale'):
        entry=next(e for e in tr if e['name']==kind)
        clip=Stream(entry,1,hold=1,drop=True)
        batch=clip.window(10,20,True)
        attach(entry,batch[0])
        t=time.monotonic()
        state,d=update(models,opt,clip,batch,None,'cpu',1,audit=True)
        grads=[magnitude(net.fusion.pose_encoder),magnitude(net.fusion.map_encoder)]
        assert min(grads)>0 and min(d['routers'])>0 and min(d['blocks'])>0 and state
        assert min(d['routing']['support'][10:12])>0 and d['grads']['planner']==0
        assert not set(d['terms'])-PERCEPTION
        evidence.append(dict(tag=entry['tag'],grads=grads,routers=d['routers'],loss=d['loss'],
                             terms=sorted(d['terms']),time=time.monotonic()-t,missing=d['missing']))
        print(evidence[-1])
    assert not set.intersection(*(set(r['missing']) for r in evidence))
    out=dict(arch=VERSION,params=sum(p.numel() for p in net.parameters()),checks=evidence,
             manifest=ix['manifest'],seed=1701,initial=parent['initial'],loss=weights(1),
             source=digest(Path('acs_v15.py').read_bytes()))
    save(WEB/'pilot.json',out)


class TestBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr,cls.dev,cls.index=selected()

    def test_coverage(self):
        for items,n in ((self.tr,9959),(self.dev,9555)):
            total=0
            for e in items:
                frame,cap,p=cached(e['tag'],e['sha'])
                self.assertIsNone(p[0])
                for i,x in enumerate(p[1:],1):
                    if x is not None:
                        self.assertEqual(x.source,frame[i-1])
                        self.assertTrue(x.road.any())
                        self.assertGreater(min(x.sigma),0)
                        total+=1
            self.assertEqual(total,n)
        self.assertEqual(len(self.tr),41)
        self.assertEqual(sum(e['n'] for e in self.tr),10000)

    def test_clock(self):
        a,b,c=list(messages(self.tr[0]))[:3]
        first=LocationStream(None)
        second=LocationStream(None)
        for service in [first,second]:
            self.assertIsNone(service.observe(*a))
        p=first.observe(*b)
        disturbed=(*b[:5],b[5]+.000001,b[6],b[7]+.03)
        q=second.observe(*disturbed)
        for k in ('pose','cov','quality'):
            np.testing.assert_array_equal(p[k],q[k])
        self.assertFalse(np.array_equal(first.observe(*c)['pose'],second.observe(*c)['pose']))
        with self.assertRaises(ValueError):
            first.observe(*a)
        self.assertIsNone(first.observe('another',c[1]+1,c[2]+100000,*c[3:]))

    @torch.inference_mode()
    def test_isolation(self):
        e=self.tr[0]
        clip=Stream(e,1,hold=-1,drop=False,supervise=False)
        raw=attach(e,clip.window(0,3,False)[0])
        net=setup('cpu')[0].eval()
        torch.set_num_threads(6)
        out=net(raw)
        self.assertFalse(out['support'][0,10:12].any())
        self.assertTrue((out['support'][1:,10:12]>0).all())
        for disabled in ({'sd_route'},{'pose_sigma'},{'sd_route','pose_sigma'}):
            net.fusion.disabled=disabled
            other=net(raw)
            self.assertTrue(torch.equal(out['state'].value,other['state'].value))
            self.assertTrue(torch.equal(out['stamp'],other['stamp']))
            self.assertTrue(torch.equal(out['feature'][0],other['feature'][0]))
            self.assertFalse(torch.equal(out['feature'][1:],other['feature'][1:]))
        from acs_staged import setup as original
        base=original('cpu',1)[0].eval()
        for k,v in base.state_dict().items():
            self.assertTrue(torch.equal(net.state_dict()[k],v),k)
        torch.set_num_threads(6)
        prior_off=base(raw)
        torch.testing.assert_close(other['feature'],prior_off['feature'],atol=2.e-5,rtol=2.e-5)
        with self.assertRaises(ValueError):
            attach(self.tr[1],raw)


if __name__=='__main__':
    check()
