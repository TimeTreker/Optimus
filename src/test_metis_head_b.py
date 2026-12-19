"""Small synthetic invariants for the Town15 head ablation."""
import unittest
import numpy as np
import torch
from lane_graph import DirectedLaneHead
from metis_head_b import PointLaneHead,ExpandedHead,grid
from metis_query_memory import history_index,QueryMemory,compact,nearest


class HeadChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(181)
        torch.set_num_threads(1)
        self.a=DirectedLaneHead(endpoint_features=True,marking_detail=True).eval()
        self.x=torch.randn(3,48,32,32)
        self.y=torch.randn(3,24,64,64)

    def test_zero_start_all_queries(self):
        old=self.a(self.x,self.y)
        for h in [PointLaneHead(self.a),ExpandedHead(self.a),ExpandedHead(PointLaneHead(self.a))]:
            pred=h.eval()(self.x,self.y)
            for k in ('center','left','right','presence','edges'):
                torch.testing.assert_close(old[k],pred[k])
            self.assertEqual(pred['center'].shape,(3,64,12,2))

    def test_grid(self):
        x=torch.tensor([[-8.,-16.],[10.,0.],[28.,16.]])
        torch.testing.assert_close(grid(x),torch.tensor([[-1.,-1.],[0.,0.],[1.,1.]]))

    def test_batch_isolation(self):
        h=ExpandedHead(PointLaneHead(self.a)).eval()
        with torch.no_grad():
            h.encoder.main_out.weight.normal_(0,.01)
            h.head.stages[1].update[-1].weight.normal_(0,.01)
        p=h(self.x,self.y)
        self.x[1:]=50.
        self.y[1:]=30.
        q=h(self.x,self.y)
        torch.testing.assert_close(q['center'][0],p['center'][0])

    def test_multiscale_gradients(self):
        h=ExpandedHead(PointLaneHead(self.a)).eval()
        with torch.no_grad():
            h.encoder.fine_out.weight.normal_(0,.01)
            h.head.stages[0].update[-1].weight.normal_(0,.01)
        x,y=self.x.requires_grad_(),self.y.requires_grad_()
        h(x,y)['center'].mean().backward()
        for t in (x,y,h.encoder.temporal_gate.weight,h.head.stages[0].query.weight):
            self.assertTrue(torch.isfinite(t.grad).all() and t.grad.abs().sum()>0)

    def test_memory_never_crosses_clips(self):
        p=np.zeros((14,4))
        p[:,0]=np.arange(14)/10
        j,d=history_index(p,np.repeat([0,7],7))
        self.assertFalse(d[7].any())
        self.assertEqual(j[8].tolist(),[7,0,0])
        self.assertTrue((j<=np.arange(len(j))[:,None]).all())

    def test_odometry(self):
        lane=torch.stack([torch.arange(12),torch.zeros(12)],-1)[None,None].float()
        past=(lane+torch.tensor([4.,0.]))[:,None]
        _,active,z=nearest(lane,past,torch.ones(1,1,1),torch.tensor([[[4.,0.,0.,.5]]]))
        self.assertTrue(active.item())
        self.assertTrue(z[0,0,0,:24].abs().max()==0)
        _,active,_=nearest(lane,past.flip(3),torch.ones(1,1,1),torch.tensor([[[4.,0.,0.,.5]]]))
        self.assertFalse(active.item())

    def test_memory_fallback_and_gradients(self):
        pred=PointLaneHead(self.a).eval()(self.x,self.y)
        past={k:x[:,None].expand(-1,3,*x.shape[1:]) for k,x in compact(pred).items()}
        net=QueryMemory()
        with torch.no_grad():
            net.fuse[-1].weight.normal_(0,.01)
        motion=torch.zeros(3,3,4)
        p=net(pred,past,motion)
        for k in p:
            torch.testing.assert_close(p[k],pred[k])
        motion[:,:,3]=.1
        out=net(pred,past,motion)
        out['center'].mean().backward()
        self.assertGreater(net.message[0].weight.grad.abs().sum(),0)

    def test_spatial_expansion(self):
        h=ExpandedHead(PointLaneHead(self.a)).eval()
        with torch.no_grad():
            u,v,(main,fine)=h.encoder(self.x,self.y)
            self.assertEqual(main.shape,(3,48,64,64))
            self.assertEqual(fine.shape,(3,24,128,128))
            torch.testing.assert_close(u,self.x)
            torch.testing.assert_close(v,self.y)
            self.assertNotEqual(h.encoder.lift.weight.size(0),self.y.size(1))

    def test_distinct_lane_oracle(self):
        from score_metis_head_b import coverage
        from cache_topology_v11 import DT
        raw=np.zeros(1,DT)[0]
        raw['center'][1:]=10.
        pos=np.array([[False,True],[False,False]])
        y=np.zeros((2,12,2),'f4')
        self.assertEqual(coverage(raw,y,pos)['oracle'],0)
        raw['center'][2]=0.
        c=coverage(raw,y,pos)
        self.assertEqual((c['oracle'],c['kept']),(1,0))

    def test_window_failures_and_paired_count(self):
        from collections import Counter
        from score_metis_head_b import failure,endpoints,qualify
        y=np.zeros((2,12,2),'f4')
        y[1,:,0]=1.5
        links=np.array([[False,True],[False,False]])
        tgt=(y,links,links)
        c=Counter(target_edges=1,true_edges=0)
        endpoints(c,np.array([-1,-1]),links)
        self.assertIsNone(qualify(c)['conditional'])
        self.assertEqual(failure(y[:0],tgt,c),'neither')
        self.assertEqual(failure((y[:1]+y[1:])/2,tgt,c),'single')
        self.assertEqual(failure(y,tgt,c),'assignment')
        endpoints(c,np.array([3,7]),links)
        self.assertEqual(failure(y,tgt,c),'link')
        self.assertEqual(qualify(c)['conditional'],0)
        c['true_edges']=1
        self.assertIsNone(failure(y,tgt,c))
        self.assertEqual(qualify(c)['conditional'],1)

    def test_fusion_no_unmatched_shift(self):
        import metis_head_fusion as f
        net=f.MapMixer()
        torch.nn.init.constant_(net.refine[-1].bias,.5)
        q=torch.zeros(2,12,2)
        q[:,:,0]=torch.arange(12)
        z=q[:1].expand(64,12,2).repeat(2,1,1,1).clone()
        z[1]+=20.
        inputs=(q,torch.zeros(0,2,dtype=torch.long),torch.zeros(2),torch.arange(2),torch.zeros(2,4),z,
                torch.ones((2,64)),torch.randn(2,64,256))
        delta,_,valid=net(*inputs)
        self.assertEqual(valid.tolist(),[True,False])
        self.assertEqual(float(delta[1].detach().abs().sum()),0.)
        with torch.no_grad():
            z[1]=0.
            torch.testing.assert_close(delta[0],net(*inputs)[0][0])

    def test_fusion_replays_and_alignment(self):
        from train_metis_head_b import OUT, SIX, read
        import metis_head_fusion as f
        from cache_topology_v11 import DT
        from score_metis_v2 import cm
        folder=OUT/'graph-pilot'
        if not (folder/'info.json').exists():
            self.skipTest('run map-pilot for the integration test')
        for key,(n,extra,_) in read(folder/'info.json')['items'].items():
            with np.load(folder/(key+'.npz')) as a:
                data=dict(a)
            assert (data['counts'][:,1]>=data['counts'][:,2]).all()
            np.testing.assert_array_less(-1.e-6,data['delta'][:,3])
            name,num=key.split('-')
            if name=='scale':
                pack=f.packet(data,'cpu')
                targets=torch.tensor(np.load(folder/(key+'-targets.npy')))
                net=f.MapMixer()
                idx=pack[3]
                opt=torch.optim.Adam(net.parameters(),lr=.001)
                length=len(pack[-1])
                c=torch.randn(length,64,12,2)
                c[idx,0]=pack[0]
                for _ in range(2):
                    opt.zero_grad()
                    pred=net(*pack,c,torch.ones(length,64),torch.randn(length,64,256))
                    loss=f.objective(pred,targets)[0]
                    loss.backward()
                    opt.step()
                assert net.latent[1].weight.grad.abs().sum()>0
            if name in ('scale','expert','dev'):
                continue
            tag=dict(held='path',fresh='expert',old='old')[name]+'-'+num
            obs=dict(normal=np.zeros((6,n),DT),latent=np.zeros((n,64,256),'f2'))
            for cut in ('30','60'):
                obs[cut]=np.zeros((6,16),DT)
                obs['latent'+cut]=np.zeros((16,64,256),'f2')
            with torch.no_grad():
                pred=f.infer(data,obs,f.MapMixer())
            refs=read(SIX/'viewer'/(tag+'.json'))
            for cut,j,view,est in f.frames(data,pred):
                r=refs[j]
                prior=r['guard'] if cut==-1 else r['sweep']['full'] if cut==0 else r['blocked'][str(cut)]['full']
                np.testing.assert_allclose(view.q,np.array(prior['p']).reshape(-1,12,2)/100.,atol=.006,rtol=0,err_msg=str((name,num,cut,j)))
                self.assertEqual(np.column_stack(np.where(view.links)).tolist(),prior['links'])

    def test_live_checkpoint_and_downstream_contract(self):
        from train_metis_head_b import OUT,groups,Samples,engine,rows,digest
        from cpu_train_metis_heads import step as update
        from metis_head_fusion import MapMixer,load_examples,step as fuse
        import predict_metis_heads as pred
        path=OUT/'expanded'/'progress.pt'
        if not path.exists():
            self.skipTest('optional integration check needs the first saved block')
        # Work on a snapshot in RAM. No writes to live checkpoints or published scores.
        state=torch.load(path,weights_only=True,map_location='cpu')
        self.assertEqual(state['track']['audit'],digest(OUT/'audit.json'))
        self.assertEqual(sum(state['track']['devices'].values()),
                         len(state['track']['curve'])*444877+state['count'])
        scene,(c,d),opt=engine(True,'cpu')
        for h,sd in zip((c,d),state['heads']):
            h.load_state_dict(sd)
        for group in state['opt']['param_groups']:
            group['fused']=False
        opt.load_state_dict(state['opt'])
        torch.set_num_threads(6)
        parts=groups()
        entries=parts['scale'][:3]
        ids=rows(entries)
        data=Samples('scale','cpu')
        stream=data.take(ids[:32])
        z=update(scene,(c.train(),d.train()),stream,torch.arange(32),opt)
        assert torch.isfinite(z).all()
        c.eval().requires_grad_(False)
        d.eval().requires_grad_(False)
        old=(pred.DEVICE,pred.BATCH)
        pred.DEVICE,pred.BATCH='cpu',32
        try:
            bank=pred.donor_cache(scene,d,'scale',entries,True)
            memory=QueryMemory()
            optimizer=torch.optim.AdamW(memory.parameters(),lr=.001)
            for _ in range(3):
                val=pred.memory_loss(memory,bank,torch.arange(96),optimizer)
            self.assertTrue(torch.isfinite(val).all())
            self.assertGreater(memory.message[0].weight.grad.abs().sum(),0)
            mixer=MapMixer()
            optimizer=torch.optim.AdamW(mixer.parameters(),lr=.0011)
            for batch in load_examples(parts,True)['scale']:
                loss,n=fuse(mixer,batch,bank[0],optimizer)
                assert n>0 and torch.isfinite(loss).all()
            self.assertGreater(mixer.latent[1].weight.grad.abs().sum(),0)
            with torch.inference_mode():
                a,b=pred.load_pair(False)[1]
                i=ids[:24]
                before=data.a['previous'][i]
                outputs,latent=pred.stream(scene,(scene.traffic.graph,a,b,c,d),memory.eval(),data,i,before,
                    data.a['motion'][i],pred.poses('scale')[i])
                assert outputs.shape==(7,24) and np.isfinite(latent).all()
        finally:
            pred.DEVICE,pred.BATCH=old
