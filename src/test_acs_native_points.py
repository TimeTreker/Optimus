"""Metric contract of the native V1.1 P1 path. Run inside the CPU training image."""
import unittest
import numpy as np
import torch
from train_acs_native_points import native, NativePoints, pairs, CAMERAS


class PointContract(unittest.TestCase):
    def test_interval_and_handedness(self):
        pts=np.array([[-20,20,1,1],[0,0,0,0],[59.99,-19.99,0,.5],[60,0,0,0],
                      [-20.01,0,0,0],[0,-20,0,0],[.2,1.,0,1]],'f4')
        ids,x,k=native(pts)
        self.assertEqual(list(ids),[0,1,2,6])
        self.assertEqual(k.tolist(),[0,5050,19999,5047])
        self.assertLess(x[-1,1].item(),0)
        self.assertEqual(x[0,3].item(),1)
        np.testing.assert_allclose(x[-1,4:6],0.,atol=1.e-5)

    def test_nearest_surface(self):
        cam=dict(mount=dict(xyz_m=[0,0,0],pitch_deg=0,yaw_deg=0),attributes=dict(
            image_size_x=480,image_size_y=270,fov=105))
        rig={k:cam for k in CAMERAS}
        v,p,w=pairs(np.array([[10.,0.,0.],[4.,0.,0.],[-5.,0.,0.]],'f4'),rig)
        np.testing.assert_allclose(w,[0.,1.,0.],atol=1.e-5)
        np.testing.assert_allclose(p[1],0.,atol=1.e-5)
        self.assertEqual(int(v[1]),0)

    def test_pool_and_gradient_boundary(self):
        torch.manual_seed(1)
        x=torch.randn(3,7)
        m=NativePoints()
        b,known=m.pillars(x,torch.tensor([0,0,19999]))
        self.assertEqual(tuple(b.shape),(1,128,200,100))
        self.assertEqual(int(known.sum()),2)
        torch.testing.assert_close(b[0,:,0,0],m.point(x[:2]).amax(0))
        self.assertFalse(b.requires_grad)
        self.assertTrue((b[0,:,~known]==0).all())
        y=m(x)
        self.assertEqual(tuple(y.shape),(3,384))
        y.square().mean().backward()
        self.assertTrue(all(bool(p.grad.norm()>0) for p in m.parameters()))


if __name__=='__main__':
    unittest.main()
