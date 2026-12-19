"""Native state, teacher isolation, projection and timed-label checks."""
import unittest
from types import SimpleNamespace
import torch
import numpy as np
from acs_native import C,K,V,U,TTL,bilinear,math,F,Writer, Snapshot, remaining, indices, rotxy
from acs_native_stream import frames_for, Write, EventInput, N, relative
from acs_native_data import targets
from acs_clock import Event,queue,replay


class DenseControl(Writer):
    """Test-only dense computation used for the sparse equivalence check."""
    def write(self,previous,stamps,write,sources):
        # Every event reads the same immutable predecessor.
        t=write.cutoff
        av=self.ages(t,stamps)
        query=self.query(torch.cat((previous,self.pos,av),1))
        features=[]
        ranks=[]
        masks=[]
        caps=[]
        for e,(source,depth) in zip(write.items,sources,strict=True):
            m=e.source
            lag=(t-e.cap)*1.e-6
            q=query+self.sensor.weight[m]+self.delay(query.new_full((1,1),lag))
            xy=rotxy(self.xy,relative(e.pose,write.pose))
            if m==4:
                anchors=xy[:,None]+self.neighbours
                idx,ok=indices(anchors.reshape(-1,2))
                kv=source[idx].view(N,5,U+1)
                valid=ok.view(N,5)&(kv[...,U]>.5)
                kv=kv[...,:U]
            else:
                grid,valid=self.optical(xy,e,self.offset(q).float().reshape(N,3,2),depth)
                kv=bilinear(source,grid)
            key,value=kv.split((K,V),-1)
            logits=(key.float()*q.float()[:,None]).sum(-1)/math.sqrt(K)
            attention=logits.masked_fill(~valid,-1.e4).softmax(-1)*valid
            obs=(attention[...,None]*value).sum(1)
            agreement=(attention*logits).sum(1,keepdim=True)
            proposal=self.candidate(torch.cat((previous,obs,q,agreement),1)).float()
            ok=valid.any(1)&(stamps[:,m]<e.cap)&(t-e.cap<=int(TTL[m]))
            if lag>.095:
                # Reject inconsistent stale innovations in already observed regions.
                sim=F.cosine_similarity(previous,proposal[:,:C],dim=-1)
                ok=ok&((stamps.max(1).values<0)|(sim.detach()>.1))
            features.append(proposal[:,:C])
            ranks.append(proposal[:,C]-lag)
            masks.append(ok)
            caps.append(e.cap)
        candidates=[]
        scores=[]
        available=[]
        new=stamps.clone()
        for m in sorted({e.source for e in write.items}):
            ii=[j for j,e in enumerate(write.items) if e.source==m]
            mask=torch.stack([masks[j] for j in ii],-1)
            score=torch.stack([ranks[j] for j in ii],-1)
            w=score.masked_fill(~mask,-1.e4).softmax(-1)*mask
            candidates.append(sum(w[:,k:k+1]*features[j] for k,j in enumerate(ii)))
            scores.append((score*w).sum(1))
            available.append(mask.any(1))
            for j in ii:
                new[:,m]=torch.where(masks[j],torch.maximum(new[:,m],new.new_tensor(caps[j])),new[:,m])
        ok=torch.stack(available,1)
        w=torch.stack(scores,1).masked_fill(~ok,-1.e4).softmax(-1)*ok
        candidate=sum(p*w[:,j:j+1] for j,p in enumerate(candidates))
        gate=self.gate(torch.cat((previous,candidate,av),1)).float().sigmoid()
        blend=torch.where((stamps>=0).any(1,keepdim=True),torch.lerp(previous,candidate,gate),candidate)
        return torch.where(ok.any(1,keepdim=True),blend,previous),new


class Labels(unittest.TestCase):
    def test_gap_and_axes(self):
        times=np.arange(41)*100000
        rows=[dict(label_pose=dict(xyz_m=[0.,-.1*j,0.],yaw_rad=0.)) for j in range(len(times))]
        y,ok=targets(rows,times)
        self.assertTrue(ok[0].all())
        self.assertFalse(ok[-1].any())
        np.testing.assert_allclose(y[0,:,1],np.arange(1,7)*.5)
        times[13:]+=200000
        y,ok=targets(rows,times)
        self.assertEqual(ok[0].tolist(),[True,True,False,False,False,False])

    def test_hidden_before_queue(self):
        f,_,hidden,c=frames_for('test',list(range(0,2500000,100000)),set(),7,'async',2,True)
        for r in f:
            for _,w in r.writes:
                self.assertLessEqual(w.published,r.deadline)
                self.assertTrue(all((e.frame,e.source) not in hidden for e in w.events))

    def test_publication_read_and_duplicate(self):
        e=Event('m',1,0,0,1000,70000)
        pubs,c=queue('m',[e,e])
        self.assertEqual(c['duplicate'],1)
        f,t=replay([0,100000],pubs)
        self.assertFalse(f[0].writes)
        self.assertEqual(len(f[1].writes),1)

    def test_trajectory_time(self):
        plan=dict(deadline=0,times=[500000,1000000,1500000],origin=(0.,0.,0.),
                  xy=torch.tensor([[1.,0.],[2.,0.],[3.,0.]]),available=True)
        a,t=remaining(plan,550000,(1.,0.,0.))
        self.assertEqual(t,[1000000,1500000])
        self.assertAlmostEqual(float(a[0,0]),1.)
        self.assertIsNone(remaining(plan,1500000,(1.,0.,0.)))


class Recurrent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.w=Writer().eval()

    @torch.no_grad()
    def test_translation_rotation_ttl(self):
        w=self.w
        x,t=w.empty()
        t[6050,0]=0
        t[6050,4]=10000
        p=x.clone()
        p[6050]=5.
        old=Snapshot(p,t,(0.,0.,0.),1,40000)
        field,stamp=w.warp(old,(1.2,0.,0.),1000010)
        self.assertEqual(int(stamp[5750,0]),-1)
        self.assertEqual(int(stamp[5750,4]),10000)
        self.assertEqual(int(t[6050,0]),0)
        torch.testing.assert_close(field[5750],p[6050])
        _,expired=w.warp(old,(0.,0.,0.),1210001)
        self.assertTrue((expired<0).all())
        xy=rotxy(torch.tensor([[1.,0.]]),relative((0.,0.,0.),(0.,0.,np.pi/2)))
        self.assertAlmostEqual(float(xy[0,1]),1.)
        with self.assertRaises(ValueError):
            w.snapshot(old,SimpleNamespace(deadline=39999,pose=old.pose))

    @torch.no_grad()
    def test_empty_duplicate_and_old_lidar(self):
        w=self.w
        source=torch.randn(N,97)
        source[:,-1]=0.
        x,t=w.empty()
        p=(0.,0.,0.)
        def run(x,t,cap,cut):
            item=EventInput(4,0,cap,p,True)
            return w.write(x,t,Write(cut,1,cut+1000,p,(item,)),[(source,None)])
        v,s=run(x,t,0,0)
        torch.testing.assert_close(v,x)
        self.assertTrue((s<0).all())
        source[5050,-1]=1.
        v,s=run(x,t,90000,95000)
        self.assertEqual(int(s[5050,-1]),90000)
        self.assertTrue((s[:,:4]<0).all())
        new,st=run(v,s,80000,100000)
        torch.testing.assert_close(v,new)
        torch.testing.assert_close(s,st)
        self.assertTrue(torch.isfinite(new).all())

    def test_only_visible_queries(self):
        torch.manual_seed(810)
        sparse=Writer(all_queries=False)
        dense=DenseControl()
        dense.load_state_dict(sparse.state_dict())
        p=(0.,0.,0.)
        current=(.3,-.04,.02)
        x=torch.randn(N,128)
        stamps=torch.full((N,5),-1,dtype=torch.long)
        stamps[:3000,0]=17000
        sources=[(torch.randn(32,56,96),None) for _ in range(3)]
        scan=torch.randn(N,97)
        scan[:,-1]=0.
        scan[::19,-1]=1.
        sources.append((scan,None))
        events=tuple(EventInput(m,0,cap,p,False) for m,cap in [(0,10000),(0,20000),(1,20000),(4,20000)])
        write=Write(60000,1,65000,current,events)
        counts=[]
        sparse.query.register_forward_pre_hook(lambda mod,args:counts.append(len(args[0])))
        outputs=[]
        for net in (dense,sparse):
            z,s=net.write(x,stamps,write,sources)
            z.square().sum().div(N).backward()
            outputs.append((z,s))
        print('eligible query rows',counts,'of',N,flush=True)
        self.assertTrue(all(0<v<N for v in counts))
        torch.testing.assert_close(outputs[0][0],outputs[1][0],rtol=1.e-4,atol=1.e-5)
        torch.testing.assert_close(outputs[0][1],outputs[1][1])
        for a,b in zip(dense.parameters(),sparse.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad,b.grad,atol=2.e-5,rtol=.002)

    def test_global_context_local_evidence(self):
        w=Writer(all_queries=True)
        p=(0.,0.,0.)
        prior=torch.randn(N,128,requires_grad=True)
        stamps=torch.full((N,5),-1,dtype=torch.long)
        stamps[:,1]=500
        q=Write(48000,1,51000,p,(EventInput(0,0,1000,p,False),))
        sizes=[]
        w.query.register_forward_pre_hook(lambda mod,args:sizes.append(len(args[0])))
        source=torch.randn(32,56,96)
        v,s=w.write(prior,stamps,q,[(source,None)])
        observed=s[:,0]==1000
        self.assertEqual(sizes,[20000])
        self.assertTrue(observed.any() and (~observed).any())
        torch.testing.assert_close(s[~observed],stamps[~observed])
        torch.testing.assert_close(v[~observed],prior[~observed])
        v[observed].square().mean().backward()
        self.assertGreater(float(prior.grad[~observed].abs().sum()),0)
        self.assertGreater(float(w.context.weight.grad.norm()),0)
        print('image queries / local writes',sizes[0],int(observed.sum()))

    @torch.no_grad()
    def test_mask_and_cutoff(self):
        w=self.w
        p=(0.,0.,0.)
        a=EventInput(0,0,1000,p,False)
        q=Write(48000,1,51000,p,(a,))
        x,t=w.empty()
        v,s=w.write(x,t,q,[(torch.randn(32,56,96),None)])
        self.assertTrue((s[:,0]==1000).any())
        self.assertTrue((s[:,1:]==-1).all())
        self.assertTrue(torch.isfinite(v).all())
        torch.testing.assert_close(v[s[:,0]<0],x[s[:,0]<0])


if __name__=='__main__':
    unittest.main()
