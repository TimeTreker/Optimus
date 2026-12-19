import unittest
import numpy as np
import torch
from metis_horizon_raster import HorizonRaster,CORE as RAW_CORE,aggregate
from metis_horizon import WideGraph,objective,CORE,CENTERS,SLOTS,K,W,H,core_hint
from prepare_metis_horizon import RIG


class GeometryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def test_field_and_ego(self):
        raster=HorizonRaster(RIG)
        xyz=np.array([[0.,0.,0.],[54.9,0.,.1],[-31.9,-31.9,.55],[3.,31.99,.06],
                      [55.1,0.,.1],[-32.1,1.,.5],[2.,32.1,.3]])
        cloud=np.column_stack([xyz-raster.offset,np.ones(len(xyz))])
        raw=raster(np.zeros((4,270,480,3),'u1'),cloud)
        self.assertEqual(raw.shape,(348,256,6))
        g=aggregate(raw)
        self.assertEqual(g.shape,(87,64,7))
        self.assertEqual(np.count_nonzero(g[~RAW_CORE,4:6]),3)
        self.assertEqual(np.count_nonzero(g[RAW_CORE,4:6]),0)
        self.assertEqual(CORE.sum(),18*16)
        self.assertEqual(CENTERS[-1,0,0],54.5)

    def test_weight_and_batch_isolation(self):
        net=WideGraph().eval()
        grid=torch.randint(0,255,(2,87,64,7),dtype=torch.uint8)
        hint=torch.zeros((2,H,W,8),dtype=torch.int8)
        a=(16*W+16)*K
        keys=torch.tensor([a,a+9,0,10,0+SLOTS],dtype=torch.int32)
        labels=torch.randn(len(keys),7,2)
        loss,values=objective(net,grid,hint,keys,labels)
        grad=torch.autograd.grad(loss,values)[0]
        torch.testing.assert_close(grad[3:],grad[:3]*.1)
        def forward():
            logits,features=net.encode(grid,hint)
            q,_=net.vectors(features,keys)
            return logits[0],q[:4]
        with torch.no_grad():
            x=forward()
            grid[1]=0
            hint[1]=20
            y=forward()
            for a,b in zip(x,y):
                torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_hint_provenance(self):
        q=np.zeros((2,12,2),'f4')
        q[:, :,0]=np.arange(12)
        data=dict(offsets=np.arange(3),q=q,ages=np.array([0.,.1]))
        hint=core_hint(data,np.arange(2))
        self.assertTrue(hint[0].any())
        self.assertFalse(hint[1].any())

    def test_far_join_survives_blind_transport(self):
        import metis_horizon_map as m
        from decode_metis_v6 import Output
        def pose(t,x):
            return np.array([t,0.,0.,0.,x,0.,0.])
        def frame(t,x):
            p=np.zeros((1,7,2),'f4')
            p[0,:,0]=30.-x+np.arange(-3,4)*2
            return m.records(p,np.array([True]),np.array([.44]),np.array([1]),pose(t,x))
        world=m.HorizonMap('full')
        inner=m.HorizonMap('inside')
        for i in range(3):
            cur=frame(i*.1,i*.4)
            self.assertEqual(len(inner.update(cur)),0)
            snap=world.update(cur)
        self.assertEqual((snap.votes[0],snap.track[0]),(3,0))
        moved=m.project(snap,pose(1.2,4.8))
        self.assertAlmostEqual(moved.p[0,3,0],25.2,places=4)
        self.assertTrue(moved.born[0] and moved.outer[0])
        self.assertTrue(moved.votes[0]==3 and moved.last[0]==.2)
        self.assertAlmostEqual(snap.p[0,3,0],29.2,places=4)
        q=np.zeros((1,12,2),'f4')
        q[0,:,0]=np.linspace(19.2,25.2,12)
        links=np.zeros((1,1),bool)
        base=Output(q,links,np.array([0]),links.copy(),q,np.zeros(1))
        opts=m.link_options(base,moved)
        out,ids,use=m.publish(base,np.array([17]),moved,opts,(.2,2,0,2))
        self.assertEqual(ids.tolist(),[17,m.FIRST+1])
        self.assertTrue(out.links[0,1] and not out.links[1,0])
        self.assertEqual(len(use),1)
        self.assertEqual(m.link_options(out,moved),[])
        self.assertEqual(out.q[1,-1,0],28.)
        world.update(frame(1.6,6.4))
        self.assertEqual(world.last.votes[0],1)
        self.assertFalse(world.last.born[0])

    def test_extended_observations_do_not_count_projection(self):
        import metis_horizon_map as m
        world=m.HorizonMap('full')
        def frame(t,x):
            p=np.zeros((4,7,2),'f4')
            p[:,:,0]=np.array([49.,-14.,2.,37.])[:,None]-x+np.arange(-3,4)
            p[2,:,1]=26.
            return m.records(p,np.zeros(4,bool),np.ones(4),np.ones(4,int),np.array([t,0.,0.,0.,x,0.,0.]))
        for i in range(4):
            state=world.update(frame(.1*i,.4*i))
        self.assertEqual(dict(zip(state.track,state.extended)),{0:3,1:4,2:4,3:0})
        moved=m.project(state,frame(1.3,5.).pose)
        np.testing.assert_array_equal(moved.extended,state.extended)
        self.assertTrue((moved.extended<=moved.votes).all())

    def test_uncapped_selection_and_publication(self):
        import metis_horizon_map as m
        from report_metis_horizon import OPTIONS
        from decode_metis_v6 import Output
        self.assertTrue(all(p[3] is None for p in OPTIONS))
        q=np.zeros((6,12,2),'f4')
        q[:,:,0]=np.linspace(4.,12.,12)
        q[:,:,1]=np.arange(6)[:,None]*4.-10
        adj=np.zeros((6,6),bool)
        base=Output(q,adj,np.zeros(6),adj.copy(),q,np.zeros(6))
        bank=m.records(q[:,:7],np.ones(6,bool),np.ones(6),np.ones(6),np.zeros(7))
        bank.votes[:]=5
        options=[(j,.9,(j,-1),[(1,line+[8.,0.])],1) for j,line in enumerate(q)]
        out,ids,uses=m.publish(base,np.arange(6),bank,options,OPTIONS[0])
        self.assertEqual((len(ids),len(uses),out.links.sum()),(12,6,6))

    def test_dropouts_and_recovery(self):
        from metis_horizon_map import observe
        pose=np.zeros((70,7))
        pose[:,0]=np.arange(70)*.1
        rows=[(-1,j,j) for j in range(70)]+[(0,39,29)]+[(30,j,29 if j<50 else j) for j in range(30,66)]
        data=dict(counts=np.array(rows),offsets=np.zeros(len(rows)+1,dtype=int),
                  q=np.zeros((0,12,2),'f4'),ages=np.zeros(0))
        g=np.full((70,87,64,7),200,'u1')
        net=WideGraph().eval()
        pred=observe(net,g,data,pose)
        self.assertFalse(set(pred)&set(range(70,91)))
        g[30:50]=0
        after=observe(net,g,data,pose)
        for j in (29,91,100):
            np.testing.assert_array_equal(pred[j].p,after[j].p)

    def test_no_global_or_sector_cap(self):
        import metis_horizon_map as m
        scores=torch.zeros((2,H,W,K))
        scores[0,::2,::2,9]=.92
        scores[0,38,17,11]=.23
        scores[0,-1,-1,7]=.24
        scores[0,0,0,5]=.25
        found=m.local_peaks(scores.reshape(2,-1,K))
        self.assertGreater(int((found[0]>=0).sum()),300)
        self.assertTrue((found[1]<0).all())
        for x,y,s in [(38,17,11),(H-1,W-1,7),(0,0,5)]:
            self.assertIn((x*W+y)*K+s,found[0].tolist())
        p=np.zeros((150,7,2),'f4')
        p[:,:,0]=(np.arange(150)%15)[:,None]*3-10+np.arange(-3,4)
        p[:,:,1]=(np.arange(150)//15)[:,None]*3-15
        world=m.HorizonMap('spatial')
        for at in (0.,.1):
            state=world.update(m.records(p,np.ones(150,bool),np.ones(150),np.ones(150),np.array([at]+[0.]*6)))
        self.assertEqual(len(state),150)
        self.assertTrue((state.votes==2).all())

    def test_boundary_needs_an_observed_outer_track(self):
        import metis_horizon_map as m
        from decode_metis_v6 import Output
        q=np.zeros((1,12,2),'f4')
        q[0,:,0]=np.linspace(8,24,12)
        adj=np.zeros((1,1),bool)
        base=Output(q,adj,np.array([0]),adj.copy(),q,np.zeros(1))
        p=np.zeros((1,7,2),'f4')
        p[0,:,0]=np.linspace(23,35,7)
        obs=m.records(p,np.array([False]),np.array([.6]),np.array([3]),np.zeros(7))
        ids=np.array([9])
        self.assertFalse(m.border_options(base,obs))
        obs.votes[0]=3
        out,tags,uses=m.boundary(base,ids,obs,(base,ids,[]))
        self.assertEqual(len(uses),1)
        self.assertTrue(out.links[0,1] and out.q[1,-1,0]==28.)
        self.assertEqual(len(m.boundary(base,ids,obs,(out,tags,uses))[1]),2)
        obs.outer[0]=False
        self.assertFalse(m.border_options(base,obs))
        obs.outer[0]=True
        obs.lidar[0]=0
        self.assertFalse(m.border_options(base,obs))

    def test_viewer_trace_does_not_change_blend(self):
        import metis_horizon_map as m
        a=m.HorizonMap('spatial')
        b=m.HorizonMap('spatial')
        obs=np.zeros((1,7,2),'f4')
        obs[0,:,0]=np.arange(7)
        for i in range(2):
            obs[:,:,1]=i
            inp=m.records(obs.copy(),np.array([False]),np.ones(1),np.ones(1),np.array([i*.1]+[0.]*6))
            before={}
            state=a.update(inp,trace=before)
            self.assertEqual(m.pack_map(state),m.pack_map(b.update(inp)))
            if i==0:
                self.assertEqual(before,{})
            else:
                np.testing.assert_array_equal(before[0],obs[0])
                np.testing.assert_allclose(state.p[0,:,1],.5)
                self.assertEqual(state.votes[0],2)
                hidden=m.project(state,np.array([1.1]+[0.]*6))
                self.assertEqual(m.pack_map(hidden)['age'],[1000])
                self.assertEqual(hidden.votes[0],2)

    def test_sd_replay_uses_only_anchor_and_odometry(self):
        from export_metis_horizon_layers import prior
        from unittest.mock import patch
        pose=np.zeros((3,7))
        pose[0,1:4]=[41.,2.,.15]
        pose[1,4]=4.
        with patch('export_metis_horizon_layers.roads') as roads:
            roads.return_value.local.return_value=[dict(points=[[4.,0.],[10.,0.]])]
            p=prior(pose,0,1)
            self.assertEqual(p,[[[0,0],[600,0]]])
            pose[1,1:4]=np.nan
            pose[2]=np.nan
            self.assertEqual(prior(pose,0,1),p)
            for call in roads.return_value.local.call_args_list:
                self.assertEqual(call.args,(41.,2.,.15))
            with self.assertRaises(AssertionError):
                prior(pose,1,0)

    def test_sd_marker_follows_odometry_during_blackout(self):
        from export_metis_horizon_sd import world_pose
        pose=np.zeros((3,7))
        pose[0,1:4]=[41.5,2.1,0.]
        pose[1,1:4]=np.nan
        pose[1,4:]=[10.,2.,.1]
        pose[2]=np.nan
        marker=world_pose(pose,0,1)
        self.assertEqual(marker[:2],[200,-1000])
        self.assertAlmostEqual(marker[2],-np.pi/2+.1,places=6)
        self.assertIsNone(world_pose(pose,1,1))
        with self.assertRaises(AssertionError):
            world_pose(pose,1,0)

    def test_alignment_does_not_peek_between_cut_and_recovery(self):
        from export_metis_horizon_sd import display_states,filter_path
        poses=np.zeros((72,7))
        poses[:,0]=np.arange(72)*.1
        poses[:,1:4]=[41.5,2.1,np.pi/2]
        poses[:,2]+=np.linspace(0,.00024,len(poses))
        poses[:,4]=.28*np.arange(len(poses))
        counts=[(30,j,29 if j<50 else j) for j in range(30,66)]+[(0,39,29)]
        expected=list(display_states(poses,counts))
        poses[30:50,1:4]=np.nan
        self.assertEqual(expected,list(display_states(poses,counts)))
        past=filter_path(poses)[:24]
        poses[24:,1:]=900.
        np.testing.assert_array_equal(past,filter_path(poses)[:24])

    def test_alignment_angle_wrap_and_innovation_limit(self):
        from export_metis_horizon_sd import integrate
        old=np.array([0.,0.,np.pi-.01])
        fix=np.array([8.,2.,-np.pi+.01])
        out=integrate(old,np.array([1.,0.,0.]),.1,fix)
        self.assertAlmostEqual(out[2],fix[2])
        self.assertLess(np.linalg.norm(out[:2]-[-1.,.01]),.10)
        np.testing.assert_array_equal(integrate(old,np.zeros(3),1.,fix),fix)
