import unittest
import torch
from acs_v12 import LaneField
from acs_v16 import ExtentField, setup, fixed, inputs, attach, VERSION, WEB, ROOT, digest, CONTROL, read
from acs_v16_loss import update, supervision, weights, optimizer
from acs_staged import protocol,save
from acs_v15_priors import selected
from acs_v12_labels import Stream
from pathlib import Path


def pilot():
    _,ref=protocol()
    inputs()
    parent=fixed()
    tr,_,ix=selected()
    initial=read(CONTROL/'web/pilot.json')
    assert initial['seed']==ref['seed']==1701 and initial['manifest']==ix['manifest']
    assert initial['initial']==digest(Path('/v12/start.pt').read_bytes())
    assert all(weights()[k]==v for k,v in initial['loss'].items())
    assert not (ROOT/'latest.pt').exists()
    models=setup('cpu')
    net=models[0]
    opt=optimizer(net,'cpu')
    checks=[]
    for name in ['expert','scale']:
        e=next(r for r in tr if r['name']==name)
        clip=Stream(e,1,hold=1,drop=True)
        batch=clip.window(10,20,True)
        attach(e,batch[0])
        state,d=update(models,opt,clip,batch,None,'cpu',1,True)
        assert state and min(d['blocks'])>0 and min(d['routers'])>0
        assert not d['grads']['planner']
        for k in ('length','endpoints','curve','quality','exist','sampling'):
            assert d['grads'][k]>0,k
        checks.append(dict(d,tag=e['tag']))
        print(name,d['loss'],d['grads'],d['missing'])
    assert set.union(*(set(a['terms']) for a in checks))==set(weights())
    assert not set.intersection(*(set(r['missing']) for r in checks))
    save(WEB/'pilot.json',dict(arch=VERSION,manifest=ix['manifest'],seed=1701,checks=checks,
         initial=initial['initial'],params=sum(p.numel() for p in net.parameters()),loss=weights(),
         source=digest(Path('acs_v16.py').read_bytes()),objective=digest(Path('acs_v16_loss.py').read_bytes())))
    print('PASS',parent['steps'])


class Check(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        self.head=ExtentField(LaneField())
        self.tile,self.scores=self.head(torch.randn(2,20000,64))

    def test_geometry(self):
        slots=torch.tensor([[0,1,2,3,4,5,6,7],[39992,39993,39994,39995,39996,39997,39998,39999]])
        g=self.head.geometry(self.tile,slots)
        self.assertEqual(self.scores.shape,(2,40000))
        torch.testing.assert_close(g['ends'],g['xy'][:,:,[0,-1]])
        self.assertTrue(g['length'].isfinite().all() and (g['length']>0).all())
        self.assertTrue(torch.allclose(self.head.publish(self.tile,False),self.tile[...,-16:-8].flatten(1)))
        self.assertTrue((self.scores-self.head.publish(self.tile,False)).abs().max()<.89)

    def test_mask_and_gradient(self):
        slots=torch.tensor([[10,12],[10,12]])
        valid=torch.tensor([[True],[False]])
        labels=dict(slot=slots,centers=torch.zeros(2,2,12,2),links=torch.zeros(2,2,2,2,dtype=torch.bool),
                    valid=valid,mask=torch.tensor([[True,False],[True,True]]))
        labels['links'][:,1,0,1]=True
        t,n=supervision(self.head,self.tile,labels,torch.tensor([True,True]))
        self.assertEqual(n,dict(quality=1,endpoint=1,length=1))
        t['quality'].backward()
        self.assertIsNone(self.head.length.weight.grad)
        self.assertIsNone(self.head.endpoints.weight.grad)
        self.assertGreater(float(self.head.quality[-1].weight.grad.abs().sum()),0)

    def test_shared(self):
        from acs_v15 import setup as original
        first=original('cpu')[0]
        second=setup('cpu')[0]
        for k,v in first.state_dict().items():
            if not k.startswith('lanes.') or k.startswith(('lanes.link','lanes.bearing')):
                self.assertTrue(torch.equal(v,second.state_dict()[k]),k)
        self.assertFalse(list(second.planner.parameters()))
        assert fixed()['frames']==sum(e['n'] for e in selected()[0])==10000


if __name__=='__main__':
    pilot()
