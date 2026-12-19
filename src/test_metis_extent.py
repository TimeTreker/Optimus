import unittest
from pathlib import Path
import numpy as np
import torch
from metis_extent_raster import ORIGIN,SHAPE,CORE,SIZE,ExtendedRaster,aggregate,route_queries
from metis_extent import ExtentBEV,spatial_loss,CELLS
from prepare_fusion5k import RIG
from train_metis_extent import join


class ExtentTests(unittest.TestCase):
    def test_projection_and_lidar(self):
        r=ExtendedRaster(RIG)
        images=np.zeros((4,270,480,3),'u1')
        for i in range(4):
            images[i]=40*(i+1)
        xy=np.array([[42.,0.,.1],[15.,20.,.5],[-5.,-21.,.1],[48.1,12.,.1]])
        points=np.column_stack([xy-r.offset,np.ones(4)])
        grid=r(images,points)
        self.assertEqual(grid.shape,(400,384,6))
        self.assertEqual(int((grid[:,:,3:5]>0).sum()),3)
        for i in range(4):
            self.assertGreater((r.view==i).sum(),0)
            self.assertTrue((grid[:,:,0][r.view==i]==40*(i+1)).all())
        token=aggregate(grid)
        self.assertEqual(token.shape,(50,48,7))
        self.assertEqual(np.count_nonzero(token[~CORE,4:6]),3)
        self.assertFalse(token[CORE,4:6].any())
        np.testing.assert_array_equal(grid.reshape(50,8,48,8,6).max((1,3))[:,:,3:],token[:,:,4:])

    def test_weights_only_change_remote_gradient(self):
        core=torch.from_numpy(CORE)
        logits=torch.zeros(2,*SHAPE,2,requires_grad=True)
        targets=torch.ones_like(logits)
        def grad(w):
            a,b=spatial_loss(logits,targets,core)
            return torch.autograd.grad(a+w*b,logits)[0]
        base,small,full=map(grad,(0.,.1,1.))
        self.assertEqual(int(base[:,~core].count_nonzero()),0)
        torch.testing.assert_close(small[:,core],full[:,core],rtol=0,atol=0)
        torch.testing.assert_close(small[:,~core],.1*full[:,~core],rtol=1.e-6,atol=1.e-10)

    def test_no_future_or_cross_clip(self):
        pose=np.zeros((55,7));pose[:,0]=np.arange(55)*.1
        data=dict(counts=np.array([[0,39,29],[30,49,29],[30,50,50],[-1,0,0]]),
                  offsets=np.arange(5),q=np.zeros((4,12,2),'f4'))
        idx=route_queries(data,pose)
        self.assertEqual((idx[:,0]//CELLS).tolist(),[[29,25],[29,25],[50,-1],[0,-1]])
        packet=dict(grid=torch.zeros((55,*SHAPE,7)),ids=torch.from_numpy(idx),
                    pair=torch.tensor([[0,1,1]]),h=torch.ones(4,2))
        combined=join([packet,packet])
        self.assertEqual((combined['ids'][4:,0]//CELLS).tolist(),[[84,80],[84,80],[105,-1],[55,-1]])
        self.assertEqual(combined['pair'][1].tolist(),[4,5,1])
        torch.manual_seed(47)
        net=ExtentBEV().eval()
        grid=packet['grid']
        x=net(grid,packet['ids'],False)
        grid[30:50]=255
        y=net(grid,packet['ids'],False)
        for a,b in zip(x[:2],y[:2]):
            torch.testing.assert_close(a,b)

    def test_join_zones_use_assigned_endpoints(self):
        from report_metis_extent import edge_zones,split_hits
        geom=np.zeros((5,12,2),'f4')
        geom[0,-1,0]=27
        geom[2,0,0]=-6
        geom[3,0,1]=15
        edges=np.eye(5,5,1,dtype=bool)
        info=edge_zones((geom,None,edges))
        self.assertEqual(info[-1].tolist(),[0,1,2,3])
        c=dict(target_edges=4,paired=2,true_edges=1)
        links=np.zeros((4,4),bool)
        links[2,0]=True
        split_hits(c,info,[3,9,-1,15,12],[9,15,3,12],links)
        self.assertEqual((c['hit_front'],c['hit_inner'],c['zone_inner']),(1,0,1))
        self.assertEqual(len(edge_zones((geom,None,~np.ones_like(edges)))[-1]),0)

    def test_control_mask(self):
        torch.manual_seed(47)
        net=ExtentBEV()
        ids=torch.full((2,12,2),12*48+24)
        image=torch.zeros(1,*SHAPE,7)
        changed=image.clone()
        changed[:,~torch.from_numpy(CORE)]=255.
        for a,b in zip(net(image,ids,True),net(changed,ids,True)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertGreater(float((net(image,ids,False)[1]-net(changed,ids,False)[1]).detach().abs().max()),0.)
