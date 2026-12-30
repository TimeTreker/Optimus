"""Checks of data integrity, metric semantics, objective and stopping conditions."""
import unittest
import numpy as np
import torch
from data_acs_v157 import OUT,WEB,read
from train_acs_v157 import objective
from evaluate_acs_v157 import masks,score
from census_acs_v157 import describe
from milestone_acs_v157 import criteria
from report_acs_v157 import episodes


class LowSpeed(unittest.TestCase):
    def test_gap(self):
        rows=[dict(sim_time_s=i*.1+int(i>=7),vehicle=dict(speed_mps=0.),
                   label_pose=dict(xyz_m=[0.,0.,0.],yaw_rad=0.)) for i in range(14)]
        r=describe(rows)
        self.assertEqual((r['longest'],r['sustained_clips']),(7,0))
        for i,r in enumerate(rows):r['sim_time_s']=i*.1
        self.assertEqual(describe(rows)['sustained_clips'],1)
        self.assertEqual(describe(rows,[0,1,2,3,8,9,10,11])['sustained_clips'],0)

    def test_masks(self):
        y=np.zeros((5,6,2),dtype=np.float32)
        y[1,:,0]=np.arange(1,7)*.5
        y[2,:,0]=np.arange(1,7)*.75
        v=np.ones((5,6),bool)
        v[-1]=False
        pack=dict(y=y,valid=v,speed=np.array([0.,0.,1.5,1.,0.],dtype=np.float32))
        r=masks(pack)
        self.assertEqual([x.sum() for x in r.values()],[1,1,2,1])
        for key in ('v155','v156','v157'):pack[key]=y.copy()
        pack['v155'][0,:,0]=np.arange(1,7)
        pack['v155'][1,:,0]=0
        m=score([pack])
        self.assertEqual((m['v155']['creep'],m['v155']['miss']),(1,1))
        self.assertEqual((m['v157']['creep'],m['v157']['miss']),(0,0))
        self.assertEqual(m['v157']['speed'],0.)

    def test_decision_runs(self):
        y=np.zeros((15,6,2))
        y[9:12,:,0]=1.
        y[14,:,0]=1.
        p=dict(y=y,valid=np.ones((15,6),bool),speed=np.zeros(15))
        p['speed'][11]=.2
        p['valid'][14]=False
        p['v155']=np.zeros_like(y)
        p['v156']=np.ones_like(y)
        p['v157']=y.copy()
        p['v157'][9]=0.
        r=episodes(p)
        self.assertEqual(r['after_wait']['v157'],dict(frames=2,errors=1,runs=1,any_error=1,failed=0))
        self.assertEqual(r['launch']['v155']['failed'],1)
        self.assertEqual(r['moving_launch']['v157']['frames'],1)
        self.assertEqual(r['stop']['v156']['failed'],2)
        self.assertEqual(r['stop']['v157']['errors'],0)

    def test_gradients(self):
        y=torch.zeros(2,6,2)
        y[1,:,0]=torch.arange(1,7)*.4
        v=torch.ones(2,6,dtype=torch.bool)
        v[:,-1]=False
        a=y.clone()
        a[:,1,0]+=.5
        a.requires_grad_()
        terms,loss=objective(a,y,v)
        loss.backward()
        self.assertGreater(terms['forward'].item(),0.)
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(a.grad[:,-1].abs().sum().item(),0.)

    def test_separation(self):
        c=read(OUT/'corridors.json')
        self.assertEqual(len(set(p['path_id'] for p in c)),21)
        self.assertTrue(all(p['guard']>=75 for p in c))
        ds=read(OUT/'extra.json')+read(OUT/'wait.json')
        self.assertEqual(len(dset:={p['sha'] for p in ds}),len(ds))
        self.assertFalse(dset&{e['sha'] for e in read('/job/manifest.json')['dev']})
        self.assertFalse({p['tag'] for p in ds}&{p['tag'] for p in c})
        self.assertEqual(len(read('/locks.json')['sites']),6)

    def test_acceptance(self):
        a=dict(speed=1.,ade=1.,qspeed=1.,qade=1.,creep=.4,miss=.3,low=1.)
        b=dict(a,creep=.1,miss=.15)
        self.assertTrue(criteria(b,[a,a])[1])
        self.assertFalse(criteria(dict(b,speed=1.25),[a,a])[1])
        self.assertFalse(criteria(dict(b,creep=.95),[a,a])[1])
        self.assertFalse(criteria(dict(b,miss=.95),[a,a])[1])
