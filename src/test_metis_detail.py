"""Small deterministic tests for independent readout, motion alignment and bounded residuals."""
import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from bev_policy import MetisBEV, plane
from learned_temporal_fusion import LearnedTemporalFusion
from metis_detail import DetailFusion


class DetailTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(329)
        x,y = plane(32)
        xx,yy = plane(64)
        self.enc = SimpleNamespace(plane_x=x,plane_y=y,detail_x=xx,detail_y=yy,
                                   history_match=LearnedTemporalFusion(24))
        self.enc.motion_grid = MetisBEV.motion_grid.__get__(self.enc)
        self.cam = torch.randn(2,12,64,64)
        self.native = torch.randn(2,16,256,256)
        self.compressed = torch.randn_like(self.cam)
        self.spatial = torch.randn(2,24,32,32)
        self.old = torch.tensor([0])
        self.now = torch.tensor([1])

    def test_protected_parent(self):
        model = DetailFusion(protected=True)
        z = model.encode(self.cam,self.native,self.compressed)
        self.assertTrue(((z[2]>0)&(z[2]<2)).all())
        for motion in ([[1.25,-.31,.013]], [[float('nan'),0,0]]):
            motion = torch.tensor(motion)
            base = MetisBEV.align_bev_history(self.enc,self.spatial[None],
                        (self.cam+.1*self.compressed)[None],motion,use_odometry_prior=True)
            shared,bank = model.align(self.enc,self.spatial,z,self.old,self.now,motion)
            self.assertEqual(bank.shape,(1,112,64,64))
            self.assertTrue(torch.equal(F.pixel_shuffle(bank[:,24:56],4),z[1][1:]))
            for actual, expected in zip(model(shared,bank),base,strict=True):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_motion_warps_high_grid_before_packing(self):
        model = DetailFusion()
        with torch.no_grad():
            h = self.enc.history_match
            for layer in (h.query,h.key):
                layer.weight.zero_()
                layer.bias.zero_()
            h.skip.weight.zero_()
            h.skip.bias.fill_(-100)
            # Raw and odometry proposal each have half the weight. Motion is one native row.
            high = torch.zeros(2,2,256,256)
            high[0,0,110,115] = 1.
            _,bank = model.align(self.enc,self.spatial,(torch.zeros(2,24,64,64),high,None),
                                  self.old,self.now,torch.tensor([[36/256,0.,0.]]))
            before = F.pixel_shuffle(bank[:,80:112],4)
            torch.testing.assert_close(before[0,0,109:111,115],torch.tensor([.5,.5]),atol=.0001,rtol=0)
            self.assertEqual(torch.count_nonzero(bank[:,24:56]),0)

    def test_independent_path_and_bounded_changes(self):
        module = DetailFusion(protected=True)
        with torch.no_grad():
            module.shared.weight.normal_(std=.1)
            module.fine.weight.normal_(std=.1)
        inputs = module.encode(self.cam,self.native,self.compressed)
        x,bank = module.align(self.enc,self.spatial,inputs,self.old,self.now,torch.zeros(1,3))
        shared,fine = module(x,bank)
        skip = torch.cat((bank[:,:12],bank[:,56:68]),1)
        self.assertLessEqual(float((shared-x).abs().max().detach()),.100001)
        self.assertLessEqual(float((fine-skip).abs().max().detach()),.100001)
        (shared.square().mean()+fine.square().mean()).backward()
        for name,p in module.named_parameters():
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum()>0,name)


if __name__=='__main__':
    unittest.main()
