"""Small CPU checks for switches, resumption and the local correction convention."""
from pathlib import Path
import unittest
import torch
from types import SimpleNamespace
from acs_staged import ROOT, WEB, V14, student, PERCEPTION, PLAN, NoTrajectory, v12, sensor_batch, weights, protocol, measure_conflict
from acs_staged_pose import H,W,C,Registration,SHIFTS,UNDO,rotxy
from train_acs_staged import check_position, begin, source, read, check_resume, digest
from acs_shards import validate, INDEX, grouped_order
from acs_quick_review import progress, difference


class TestStaged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)

    def test_isolate(self):
        f=SimpleNamespace(goal=(float('nan'),)*6)
        x=( ([f],{},{},{}), None, torch.full((1,6,2),float('nan')),torch.ones(1,6,dtype=torch.bool),{})
        for stage in (1,2):
            raw,_,y,valid,_=sensor_batch(x,stage)
            self.assertTrue(torch.equal(y,torch.zeros_like(y)))
            self.assertFalse(valid.any())
            if V14:
                self.assertIs(raw,x[0])
            else:
                self.assertFalse(any(raw[0][0].goal))
            self.assertTrue(set(weights(stage)).isdisjoint(PLAN))
        self.assertIs(sensor_batch(x,3),x)
        self.assertTrue(torch.isnan(x[2]).all())
        self.assertEqual(len(list(NoTrajectory().parameters())),0)
        self.assertEqual(set(weights(1)),PERCEPTION)
        self.assertEqual(set(weights(3)),PERCEPTION|({'plan'} if V14 else PLAN)|{'registration'})
        self.assertGreater(weights(2)['link'],weights(1)['link'])
        with self.assertRaises(ValueError):
            weights(0)

    def test_gradient_conflict(self):
        a=torch.tensor([1.,2.],requires_grad=True)
        self.assertAlmostEqual(measure_conflict({'lane':a.sum(),'plan':-a.sum()},
             weights(3),{'feature':a}),-1.,places=5)
        self.assertIsNone(a.grad)

    def test_groups(self):
        m,_=protocol()
        index=validate(m,read(INDEX))
        self.assertEqual(index['quick_n'],904)
        self.assertEqual(len(set(index['quick'])),4)
        for epoch in (1,2,3,4,88):
            jobs,groups=grouped_order(m,index,epoch)
            if epoch==1:
                self.assertEqual(jobs[:40],v12.base.order(1)[:40])
            self.assertEqual(len(set(e['tag'] for e in jobs)),1811)
            s=begin(1)
            cursor=0
            for i,g in enumerate(groups):
                s.update(closed=i)
                self.assertEqual(progress(s,groups)['frames'],0)
                window=jobs[cursor:cursor+g['clips']]
                cursor+=len(window)
                total=sum(e['n'] for e in window)
                self.assertEqual([e['tag'] for e in window] if epoch==1 else sorted(e['tag'] for e in window),
                                 g['tags'] if epoch==1 else sorted(g['tags']))
                self.assertEqual(total,10000 if i<44 else 4877)
                s.update(slot=cursor,frames=s['frames']+total,trained=s['trained']+total)
                self.assertEqual(progress(s,groups)['frames'],total)
                check_position(s,jobs)
            s['closed']=45
            self.assertTrue(progress(s,groups)['complete'])
            self.assertEqual(s['frames'],444877)
        self.assertEqual(difference(dict(sums={'total':7},counts={'lane':4},num={'total':3},
                          groups={'scale':200},group_start={'sums':{'total':1},'num':{'total':1}}))['means']['total'],3)
        index['groups'][0]['tags'][0]=index['groups'][1]['tags'][0]
        with self.assertRaises(AssertionError):
            validate(m,index)

    def test_registration(self):
        torch.manual_seed(123)
        head=Registration()
        xy=torch.stack(torch.meshgrid(torch.arange(H),torch.arange(W),indexing='ij'),-1).view(-1,2)*.4-19.8
        x=torch.randn(H*W,C,requires_grad=True)
        support=torch.ones(H*W,dtype=torch.bool)
        self.assertIsNone(head(x,x,~support,xy))
        for i,d in enumerate(SHIFTS):
            self.assertTrue(torch.allclose(xy,rotxy(rotxy(xy,d),SHIFTS[UNDO[i]]),atol=1e-5))
            logits=head(x,x.detach(),support,xy,i)
            self.assertEqual(int(logits.argmax()),UNDO[i])
        (-logits.log_softmax(0)[UNDO[i]]).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(head.project[-1].weight.grad.norm()),0.)

    @torch.inference_mode()
    def test_later_stages_are_loadable(self):
        # Exercise the hand-off with an existing checkpoint and a short causal
        # trace. No train step, no stage advancement, no pose feedback.
        from acs_staged_pose import enable,register
        from acs_v12 import ACS12
        from acs_v12_labels import Stream
        m,_=protocol()
        net=student().eval()
        net.planner=NoTrajectory()
        enable(net,'cpu')
        net.eval()
        ck=torch.load(ROOT/'latest-1.pt',map_location='cpu',weights_only=True)
        missing,extra=net.load_state_dict(ck['model'],strict=False)
        self.assertTrue(missing and all(k.startswith('registration.') for k in missing))
        self.assertFalse(extra)
        clip=Stream(next(e for e in m['train'] if e['tag']=='scale-0'),1,hold=-1,drop=False)
        raw=sensor_batch(clip.window(10,14,False),2)[0]
        first,term=register(net,raw,None)
        self.assertIsNotNone(term)
        self.assertTrue(torch.isfinite(term[0]))
        self.assertFalse(first['xy'].any())
        third=student()
        enable(third,'cpu')
        missing,extra=third.load_state_dict(net.state_dict(),strict=False)
        self.assertTrue(missing and all(k.startswith('planner.') for k in missing))
        self.assertFalse(extra)

    def test_checkpoint_and_split(self):
        m,_=protocol()
        self.assertEqual((len(m['train']),len(m['dev']),m['locked']),(1811,43,6))
        self.assertEqual(begin(2)['trained'],4*444877)
        self.assertEqual(begin(3)['trained'],8*444877)
        ck=torch.load(ROOT/'latest-1.pt',map_location='cpu',weights_only=True)
        index=validate(m,read(INDEX))
        spec=dict(ck['spec'],source=source(1),data_order=dict(sha=digest(INDEX.read_bytes()),only=None))
        check_resume(ck,spec,m,index)
        jobs,_=grouped_order(m,index,ck['progress']['epoch'])
        corrupt=dict(spec,weights={})
        with self.assertRaises(ValueError):
            check_resume(ck,corrupt,m,index)
        self.assertEqual(ck['spec']['pilot'],read(WEB/'pilot.json'))
        self.assertFalse(any(k.startswith('planner.') for k in ck['model']))
        s=ck['progress']
        self.assertFalse(PLAN.intersection(s['counts']))
        check_position(s,jobs)
        self.assertGreater(s['steps'],0)
        self.assertTrue(ck['optimizer']['state'])
        if s['offset']:
            restored=v12.base.restore(ck['memory'],'cpu')
            self.assertTrue(torch.isfinite(restored.value).all())
        with self.assertRaises(AssertionError):
            check_position(dict(s,trained=s['trained']+1),jobs)


if __name__=='__main__':
    unittest.main()
