"""CPU contract and causal regression tests for the optional feature path."""
import unittest
import numpy as np
from location_feature_memory import FeatureMemory, register, remap, LOC, PITCH
from feature_location import Fusion, correct
from sd_location_head import RoadHead
import torch


class Empty:
    def score(self,*args):
        return None


class TestFeatureLocation(unittest.TestCase):
    def test_subpixel_motion(self):
        rng=np.random.default_rng(0)
        from scipy.ndimage import gaussian_filter
        field=gaussian_filter(rng.normal(size=(32,32,9)).astype('f4'),(.9,.9,0))
        valid=np.ones((32,32),bool)
        delta=np.array([.27,-.16])
        current=remap(field, LOC+delta/PITCH)
        step,gain,error,n=register((field,valid),(current,valid),(0,0,0))
        self.assertGreater(gain,.2)
        self.assertGreater(n,700)
        # The production update deliberately damps displacement by 0.65.
        # Check both its direction and convergence if relinearized.
        self.assertLess(np.linalg.norm(step-delta),.5*np.linalg.norm(delta))
        for _ in range(3):
            fit=register((field,valid),(current,valid),(*step,0))
            self.assertIsNotNone(fit)
            step+=fit[0]
        np.testing.assert_allclose(step,delta,atol=.03)

    def test_no_structure_or_support(self):
        for good in [False,True]:
            plane=(np.zeros((32,32,6),'f4'),np.full((32,32),good))
            self.assertIsNone(register(plane,plane,(0,0,0)))

    def msg(self,i,mission='abc'):
        return dict(frame=i,sim_time_s=i*.1,step=[.1,.1,0.,0.],mission_id=mission)

    def test_causal_history(self):
        m=FeatureMemory()
        z=np.random.default_rng(2).normal(size=(21,32,32)).astype('f4')
        z[17:20]=0.
        a=np.ones((32,32),'f4')
        rows=[m.update(self.msg(i),z,a) for i in range(4)]
        self.assertFalse(any(rows[:3]))
        self.assertEqual(rows[3][0]['frame'],0)
        with self.assertRaises(ValueError):
            m.update(self.msg(3),z,a)
        self.assertFalse(m.update(self.msg(10),z,a))
        self.assertFalse(m.update(self.msg(0,'def'),z,a))

    def packet(self,i):
        base=dict(frame=i,topology=[0.,0.],motion=[0.,0.],expanded=False,yaw=0.)
        diag=dict(mission='abc',frame=i,time=i*.1,source='direct',matches=[])
        return self.msg(i),base,diag

    def test_read_before_write(self):
        node=Fusion(Empty())
        msg,base,d=self.packet(1)
        for bad in [dict(d,source='sd'),dict(d,time=.2),dict(d,mission='x')]:
            with self.assertRaises(ValueError):
                node.integrate(msg,base,bad,None)
        self.assertEqual(node.integrate(msg,base,d,None)['full'],[0.,0.])
        with self.assertRaises(ValueError):
            node.integrate(msg,base,d,None)

    def test_drop_sd_and_check_keyframe(self):
        node=Fusion(Empty(),consensus=True)
        node.integrate(*self.packet(1),None)
        msg,base,d=self.packet(2)
        d['matches']=[dict(lag=1,frame=1,dt=.1,odom=[.2,0],gain=.12,residual=.1,cells=500,delta=[0.,0.])]
        self.assertEqual(node.integrate(dict(msg,sd_available=False),base,d,None)['full'],[0.,0.])
        msg,base,b=self.packet(3)
        with self.assertRaises(ValueError):
            node.integrate(msg,base,dict(b,matches=d['matches']),None)
        self.assertEqual(node.integrate(msg,base,b,None)['full'],[0.,0.])

    def test_adapter_unchanged_on_abstention(self):
        msg,_,d=self.packet(1)
        fix=dict(frame=1,mission_id='abc',sim_time_s=.1,latitude=41.5,longitude=2.1,position_source='motion')
        old=dict(navigation_fix=fix,pose_xy_yaw=[2.,4.,.5],motion_xy_m=[2.,4.],expanded=False,
                 correction_east_north_m=[0.,0.],map_from_odom=[1.,2.,.5],odom_from_ego=[1.,1.,0.])
        new=correct(msg,old,d,None,Fusion(Empty()))
        for k in old:
            self.assertEqual(old[k],new[k])

    def test_sensor_only_gradient(self):
        net=RoadHead()
        x=torch.randn(1,56,28,24,requires_grad=True)
        y=net(x)
        self.assertEqual(y.shape,(1,10,56,48))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.norm()>0)


if __name__=='__main__':
    unittest.main()
