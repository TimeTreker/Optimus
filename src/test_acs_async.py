"""Independent checks for ACS-BEV E7 temporal eligibility and source separation."""
import unittest
import torch
from types import SimpleNamespace

from acs_clock import Event,queue,replay,trace,DEADLINE
from acs_async import AsyncMap,elapse,camera_in_current_axes,ground_pairs
from acs_bev import C,V
from acs_replay import restrict,window
from test_acs_bev import Static


class ClockTest(unittest.TestCase):
    def test_publication(self):
        f=Event('a',0,0,20000,25000,95000)
        l=Event('a',4,1,50000,54000,65000)
        versions,removed=queue('a',[f,l,l,Event('b',2,0,0,0,0)],write=8000)
        self.assertEqual(removed,{'episode':1,'duplicate':1})
        self.assertEqual([v.published for v in versions],[78000,108000])
        frames,counts=replay([20000,50000],versions,lag=50000)
        self.assertEqual(frames[1].now,(False,False,False,False,True))
        self.assertEqual(counts['tail'],1)
        self.assertEqual(frames[1].deadline-versions[0].events[0].cap,50000)

    def test_bounded(self):
        events=[Event('a',k,0,0,0,20) for k in range(5)]
        events+=[Event('a',k,1,300,300,350) for k in range(2)]
        versions,counts=queue('a',events,merge=10,write=500,capacity=3)
        self.assertEqual(counts['overflow'],2)
        self.assertEqual(versions[1].cutoff,530)
        self.assertEqual([e.source for e in versions[0].events],[2,3,4])

    def test_long_gap(self):
        times=[0,200000,300000,700000]
        events=[Event('a',2,0,0,1000,104000),Event('a',0,1,200000,200005,222000),
                Event('a',3,2,300000,301000,403000)]
        v,_=queue('a',events)
        frames,counts=replay(times,v,[3])
        self.assertEqual(counts['reset'],1)
        clip=SimpleNamespace(times=times,reset=[3],clocks={'async':(frames,counts)})
        _,plan,late=window(clip,1,2,'async')
        self.assertEqual(late[0][1],0)
        self.assertLess(plan[0][2][0][0],times[1])
        self.assertEqual(plan[0][2][1][2][0][0],0)

    def test_order_and_reset(self):
        times=list(range(0,4000000,100000))
        v,d=trace('same',times)
        v2,d2=trace('same',times[:20])
        self.assertEqual([i for i in v if i.published<=1975000],[i for i in v2 if i.published<=1975000])
        f,c=replay(times,v,[16])
        seen=[(e.frame,e.source) for row in f for _,g in row.writes for e in g.events]
        self.assertEqual(len(seen),len(set(seen)))
        self.assertEqual(len(seen)+d['drop']+c['tail']+c['reset'],200)
        self.assertTrue(c['delayed']>0)
        self.assertTrue(all(g.published<=r.deadline for r in f for _,g in r.writes))
        self.assertEqual(f[-1].deadline,times[-1]+DEADLINE)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(2)
        self.net=AsyncMap()
        self.state=torch.zeros(1,V,C+2,32,32)
        self.kv=torch.randn(1,C*2,4,32,32)
        self.mask=torch.ones(1,4,32,32,dtype=torch.bool)

    def test_order(self):
        def commit(state,age,source=0):
            return self.net.write(state,[source],self.kv,self.mask,torch.tensor([[[[float(age)]]]]))[0]
        s=commit(self.state,20000)
        self.assertTrue(torch.equal(s,commit(s,30000)))
        self.assertTrue(torch.equal(s,commit(s,20000)))
        other=commit(s,30000,4)
        self.assertTrue((other[:,0,-1]==20000).all())
        self.assertTrue((other[:,4,-1]==30000).all())
        tick=elapse(other,80000,self.net.ttl)
        self.assertTrue((tick[:,4,-1]==110000).all())
        self.assertFalse(elapse(tick,1300000,self.net.ttl).any())

    def test_no_input(self):
        self.mask.zero_()
        empty,_,seen=self.net.write(self.state,[0],self.kv,self.mask,torch.zeros(1,1,1,1))
        self.assertFalse(empty.any() or seen.any())
        self.assertTrue(torch.isfinite(empty).all())

    def test_exclude_window(self):
        x=dict(step=torch.zeros(2,3),plan=[(0,75000,[(20000,23000,((0,20000,-1),(1,20000,-1)))]),
                      (75000,175000,[(120000,123000,((0,20000,-1),(1,20000,-1)))])])
        image=torch.randn(2,4,2*C,4,32,32,requires_grad=True)
        valid=torch.ones(2,4,4,32,32,dtype=torch.bool)
        def run(im):
            return self.net.run(Static(),x,None,(im,valid),(im,valid),None,{},0)[1]
        a=run(image)
        other=image.detach().clone()
        other[:,0]*=100
        self.assertTrue(torch.equal(a,run(other)))
        a[:,C:2*C].square().mean().backward()
        self.assertFalse(image.grad[:,0].any())
        self.assertTrue(image.grad[:,1].any())

    def test_no_shortcut(self):
        def batch():
            return dict(rgb=torch.ones(1,4,3,4,4),lidar=torch.ones(1,5,32,32),
                        returns=torch.ones(1,8,8),native=torch.ones(1,256,256,6),
                        wide=torch.ones(1,87,64,7),cell=torch.tensor([0]),
                        points=torch.ones(1,7),back=torch.tensor([[0,0]]))
        x=batch()
        restrict(x,torch.tensor([[False]*5]))
        for k in ('native','wide','points','rgb','lidar','returns'):
            self.assertFalse(x[k].any(),k)
        x=batch()
        restrict(x,torch.tensor([[True,True,True,True,False]]))
        self.assertTrue(x['rgb'].all())
        self.assertFalse(x['wide'][...,4:].any())
        self.assertFalse(x['native'][...,3:].any())

    def test_geometry(self):
        r=torch.zeros(1,9)
        out=camera_in_current_axes(r,torch.tensor([[1.2,0.,0.]]))
        self.assertAlmostEqual(float(out[0,0]),-1.2,places=5)
        enc=SimpleNamespace(warp_old=lambda z,m:z)
        scan=torch.zeros(2,5,32,32)
        scan[:,0]=1
        scan[1,2,8,10]=1
        mask=ground_pairs(enc,scan,torch.zeros(2,3))
        self.assertFalse(mask[0,0,8,10])
        self.assertTrue(mask[0,0,5,5])
        scan[0]=0
        self.assertFalse(ground_pairs(enc,scan,torch.zeros(2,3)).any())


if __name__=='__main__':
    unittest.main()
