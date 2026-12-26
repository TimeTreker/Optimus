"""Contract and gradient tests for local, time-indexed V1.3 readout."""
import unittest
import torch

from acs_v12 import ACS12, Options, reference
from acs_v12_labels import Stream
from acs_v13 import ACS13, ReadPose, SpatialPlan
from cache_acs_v13 import CHECKPOINT, entries, grid


class TestReadout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)
        self.p = SpatialPlan()
        b, n = 3, 200
        self.v = torch.randn(b,n,128)
        self.a = torch.cat((.5*torch.rand(b,n,5),torch.ones(b,n,5)), -1)
        self.car = torch.randn(b,6)*.2
        self.g = torch.tensor([[.32,.08,.33,1.,0.,0.]]).repeat(b,1)
        self.env = torch.rand(b,n,7)
        self.args = (self.v,self.a,grid(),self.car,self.g,self.env,Options())

    def enable(self):
        torch.nn.init.normal_(self.p.delta[-1].weight, std=.03)

    def test_six_horizons_and_prior(self):
        z, veh = self.p(*self.args)
        self.assertEqual(z.shape, (3,6,2))
        for t in (z,veh):
            torch.testing.assert_close(t, reference(self.car,turn=True))
        self.enable()
        self.v.requires_grad_(True)
        out = self.p(*self.args)[0]
        out.square().mean().backward()
        for name in ('motion','route','kv','q','environment','temporal','time'):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in getattr(self.p,name).parameters()),0)
        self.assertTrue((self.p.slots.grad.abs().sum(-1)>0).all())
        self.assertGreater(self.v.grad.abs().sum().item(),0.)

    def test_reflection_and_invalid_cells(self):
        self.enable()
        a = self.a
        a[:,0,5:] = 0
        z = self.p(*self.args)[0]
        self.v[:,0] += 100
        torch.testing.assert_close(z,self.p(*self.args)[0],atol=1.e-6,rtol=0)
        order = torch.arange(200).reshape(20,10).flip(1).flatten()
        g = self.g.clone()
        g[:,1] *= -1
        g[:,[3,4]] = g[:,[4,3]]
        rev = self.p(self.v[:,order],a[:,order],grid(),self.car*torch.tensor([1,-1,1,1,1,-1]),
                     g,self.env[:,order]*torch.tensor([1,1,1,1,1,1,-1]),Options())[0]
        torch.testing.assert_close(z,rev*torch.tensor([1,-1]),atol=2.e-5,rtol=1.e-4)
        a[...,5:] = 0
        self.assertTrue(torch.isfinite(self.p(*self.args)[0]).all())

    def test_pose_uncertainty_and_local_route(self):
        self.enable()
        z = self.p(*self.args)[0]
        self.assertFalse(torch.allclose(z,self.p(*self.args, uncertainty=torch.full((3,2),.4))[0]))
        self.assertFalse(torch.allclose(z,self.p(*self.args, route_prior=torch.rand(3,200))[0]))
        self.v[1:] *= -1
        torch.testing.assert_close(z[0], self.p(*self.args)[0][0])

    def test_trunk_and_read_boundaries(self):
        # Same checkpoint and clock, different readouts. An SD prior can only
        # modify the readout. A pose correction can change the local snapshot,
        # but neither is permitted to write a new sensor observation.
        raw = Stream(entries()[0],0,supervise=False,hold=-1,drop=False).window(0,2,False)[0]
        w = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)['model']
        original = ACS12().eval()
        original.load_state_dict(w)
        model = ACS13().eval()
        model.load_trunk(w)
        torch.nn.init.normal_(model.planner.delta[-1].weight,std=.05)
        before = [s.pose for s in raw[0]]
        corrections = [ReadPose(s.deadline,s.cap,(s.pose[0]+1.,s.pose[1],s.pose[2]),.2,.04)
                       for s in raw[0]]
        with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16):
            base = original(raw)
            out = model(raw)
            self.assertTrue(out['available'].any())
            for k in ('feature','stamp','surface','chart','score','flow'):
                torch.testing.assert_close(base[k],out[k],atol=0,rtol=0)
            route = torch.rand(*out['stamp'].shape[:2])
            guided = model(raw,route_prior=route)
            corrected = model(raw,poses=corrections)
            self.assertFalse(torch.equal(out['xy'],guided['xy']))
            for k in ('feature','stamp','surface','chart','score','flow'):
                torch.testing.assert_close(guided[k],out[k],atol=0,rtol=0)
            self.assertFalse(torch.equal(out['feature'],corrected['feature']))
            self.assertEqual(before,[s.pose for s in raw[0]])
            self.assertEqual(corrected['meta'][0]['origin'],corrections[0].pose)
            for result in (guided,corrected):
                for k in ('value','stamp'):
                    torch.testing.assert_close(getattr(out['state'],k),getattr(result['state'],k),
                                               atol=0,rtol=0)

    def test_real_prefix_and_pose(self):
        c = Stream(entries()[0],0,supervise=False,hold=-1,drop=False)
        raw,_,_,_,_ = c.window(0,2,False)
        model = ACS13().eval()
        torch.nn.init.normal_(model.planner.delta[-1].weight,std=.03)
        poses = [ReadPose(f.deadline,f.cap,f.pose,0.,0.) for f in raw[0]]
        f = raw[0][0]
        with self.assertRaises(ValueError):
            ReadPose(f.deadline,f.deadline+1,f.pose,0.,0.).checked(f)
        with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16):
            orig = model(raw,auxiliary=True)
            same = model(raw,poses=poses)
            torch.testing.assert_close(orig['xy'],same['xy'],atol=.005,rtol=.005)
            self.assertEqual(orig['forecast'].shape[1],6)
            self.assertTrue((orig['stamp'][0]<=f.deadline).all())
            for (i,m),x in raw[1].items():
                if i>0:
                    x.zero_()
            raw[0][1].goal=(0.,0.,0.,0.,0.,1.)
            changed = model(raw)
            for k in ('feature','xy','stamp','surface','score','chart'):
                torch.testing.assert_close(orig[k][0],changed[k][0],atol=0,rtol=0)
            self.assertEqual(orig['chart'].shape[-1],3)


if __name__=='__main__':
    unittest.main()
