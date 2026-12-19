"""Tests for lane-conditioned sampling, independent residuals and paired diagnostics."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from metis_query_refinement import QueryRefinement
import score_metis_query as score
from check_metis_query import matched, why


class QueryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(392)

    def test_coordinates_and_support(self):
        grid=torch.zeros(1,1,256,256)
        grid[0,0,23,154]=2.
        coord=[-8+23.5*36/256, -16+154.5*32/256]
        locations=torch.tensor([[coord,[35.,0.],[0.,-18.],[0.,0.]]])[None,None]
        out=QueryRefinement.sample(grid,locations)
        expected=torch.tensor([2.,1.,0.,0.,0.,0.,0.,1.])
        torch.testing.assert_close(out[0,0,0],expected,atol=.0001,rtol=0)

    def test_zero_bounds_gradient_and_direction(self):
        model=QueryRefinement()
        native=torch.randn(2,16,256,256,requires_grad=True)
        bank=torch.randn(2,112,64,64,requires_grad=True)
        c=torch.zeros(2,4,12,2)
        c[...,0]=torch.arange(12)
        c[...,1]=torch.arange(4)[:,None]
        c.requires_grad_()
        edge=torch.randn(2,4,4)
        half_width=torch.tensor([0.,1.65])
        g=dict(tokens=torch.randn(2,4,64),center=c,left=c-half_width,right=c+half_width,
               edges=edge,presence=torch.zeros(2,4))
        pred=model(g,native,bank)
        for k in g:
            self.assertTrue(torch.equal(pred[k],g[k]))
        with torch.no_grad():
            for layer in (model.geometry[-1],model.links[-1]):
                layer.weight.normal_(std=.4)
        pred=model(g,native,bank)
        for k in ('center','left','right'):
            delta=(pred[k]-g[k]).abs()
            self.assertTrue((delta[...,0]<=.200001).all() and (delta[...,1]<=.380001).all())
            self.assertGreater(delta.amax().item(),0.)
        diff=pred['edges']-edge
        self.assertLessEqual(diff.abs().amax().item(),1.500001)
        self.assertFalse(torch.allclose(diff,diff.transpose(1,2)))
        for loss,unused in ((diff.sum(),[c,*model.geometry.parameters()]),
                           (pred['center'].sum(),[*model.entry.parameters(),*model.exit.parameters(),
                                                  *model.links.parameters()])):
            a,b,*skip=torch.autograd.grad(loss,[native,bank,*unused],allow_unused=True,retain_graph=True)
            for item in (a,b[:,24:56],b[:,80:112]):
                self.assertTrue(torch.isfinite(item).all() and item.abs().max()>0.)
            self.assertTrue(all(v is None for v in skip))

    def test_known_and_missing(self):
        p=np.zeros((3,12,2),'f4')
        p[:, :, 1]=np.array([0,3,8])[:,None]
        pos=np.zeros((3,3),bool)
        pos[0,1]=True
        g=dict(lanes=[dict(id=i,center=a) for i,a in enumerate(p)],
               successors=[{'from':i,'to':j} for i,j in ((0,1),(1,0),(0,2))])
        result=score.pack(g,(p,pos|pos.T,pos))
        self.assertEqual(matched(result),{(0,1)})
        self.assertEqual([k for _,_,k in result['edges']],[1,-1,0])
        self.assertEqual(why([(0,1),(1,3),(3,0),(3,4)],result),
            dict(edgeMissing=1,sourceMissing=1,destinationMissing=1,bothMissing=1))

    @unittest.skipUnless((score.ROOT/'latest.pt').is_file() and Path('/locks.json').exists(),
                         'requires the query experiment in Docker')
    def test_real_sequence(self):
        net,step=score.load_checkpoint(score.ROOT/'latest.pt')
        self.assertTrue(net.query_refine is not None and not net.training)
        e=next(v for v in score.splits()[1] if v['tag']=='dev-308')
        sensor=score.Sensors()
        clip=score.Clip(e,sensor,inputs_only=True)
        clip.size=16
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(score,create=True,PUB=Path(tmp),
                net=net,sensor=sensor,signature='smoke',label='query'),patch.object(score,'Clip',return_value=clip):
            d=Path(tmp)/'query'
            d.mkdir()
            result=score.process_clip(e)
            with gzip.open(d/(e['tag']+'.json.gz'),'rt') as f:
                records=json.load(f)['rows']
            self.assertEqual(len(records),16)
            self.assertEqual(result['counts']['fused']['frames'],16)
            self.assertEqual(result['counts']['before']['frames'],16)
            for row in records:
                self.assertEqual(row['before']['ids'],row['fused']['ids'])
                self.assertEqual(row['geometry']['tp'],row['fused']['counts']['tp'])
                self.assertEqual(row['links']['tp'],row['before']['counts']['tp'])
            self.assertEqual(score.process_clip(e)['model'],'smoke')
            print('checked sequence',e['tag'],step,len(records),flush=True)
