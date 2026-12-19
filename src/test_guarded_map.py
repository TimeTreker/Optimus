"""Causality, calibration and geometry invariants for the optional guarded branch."""
import unittest
import torch

from guarded_camera_map import GuardedCameraMap
import test_metis_camera_map as fixture


class GuardedTests(unittest.TestCase):
    def setUp(self):
        data=fixture.CameraMapTest()
        data.setUp()
        self.enc=data.enc
        self.args=data.args
        self.net=GuardedCameraMap().eval()
        self.rig=data.rig

    def test_identity_and_zero_history(self):
        result=self.net(self.enc,*self.args,None)
        self.assertFalse(result['mass'][0].any())
        self.assertFalse(result['valid'][0].any())
        self.assertTrue(result['writes'][0].any())
        self.assertTrue((result['writes'].sum(1)<=1.).all())
        torch.testing.assert_close(result['adjusted'][0],self.rig)
        self.assertTrue(torch.equal(result['adjusted'][...,:3],result['coarse'][...,:3]))
        self.assertTrue(torch.equal(result['adjusted'][...,4:],result['coarse'][...,4:]))

    def test_incremental(self):
        result=self.net(self.enc,*self.args,None)
        prev=None
        for i in range(3):
            step=self.net(self.enc,*(k[i:i+1] for k in self.args),prev)
            for k in ('delta','mass','adjusted','writes','past'):
                torch.testing.assert_close(result[k][i],step[k][0],atol=1.e-5,rtol=1.e-4)
            prev=step['memory']
        torch.testing.assert_close(prev,result['memory'],atol=1.e-5,rtol=1.e-4)

    def test_observation_only(self):
        tokens,coarse,lidar,history,step=self.args
        images=self.net.image_planes(tokens)
        obs,mask=self.net.sample(images,coarse)
        past,tail,w=self.net.write_stream(self.enc,obs,mask,lidar,step,None,history)
        alpha=w[-1].sum(0)
        now=torch.cat(((w[-1]*obs[-1]).sum(0),alpha*lidar[-1],alpha))
        torch.testing.assert_close(tail[0],now+.94*(1-alpha)*past[-1])
        self.assertTrue((w[mask==0]==0).all())
        lidar[:,1]=1.
        hidden=self.net(self.enc,*self.args,None)
        self.assertFalse(hidden['writes'].any())
        self.assertFalse(hidden['memory'].any())
        self.assertFalse(hidden['valid'].any())

    def test_yaw_sign_and_clean(self):
        # Same observed texture reprojected with a known rotation, no rig in estimator.
        images=self.net.image_planes(self.args[0])
        coarse=self.args[1]
        lidar=self.args[2]
        y,mask=self.net.sample(images,coarse)
        past=torch.cat((self.args[3],y[:,0],lidar,mask[:,0]),1)
        nominal,active=self.net.estimate(images,coarse,lidar,past)
        self.assertFalse(active[:,0].any())
        for sign in (1.,-1.):
            alt=coarse.clone()
            alt[:,:,3]+=sign*torch.pi/180.
            est,valid=self.net.estimate(images,alt,lidar,past)
            self.assertTrue(valid[:,0].all())
            self.assertTrue(((alt[:,0,3]-est[:,0,3])*sign>0).all())
            self.assertTrue(torch.all((est[:,0,3]-nominal[:,0,3]).abs()<torch.pi/180.))

    def test_geometry(self):
        c=torch.zeros(3,2,12,2)
        c[...,0]=torch.linspace(-3,22,12)
        g=dict(center=c,left=c-1,right=c+1,presence=torch.randn(3,2),edges=torch.randn(3,2,2))
        cam=self.net(self.enc,*self.args,None)
        cam['past'][:,0:2]=1.
        cam['past'][:,2]=0.
        cam['past'][:,-1]=1.
        with torch.no_grad():
            self.net.lateral[-1].bias.fill_(1.)
        new=self.net.refine(g,cam)
        self.assertIs(g['presence'],new['presence'])
        self.assertIs(g['edges'],new['edges'])
        self.assertTrue(torch.equal(new['center'][...,0],c[...,0]))
        self.assertTrue(torch.equal(new['center'][:,:,[0,-1]],c[:,:,[0,-1]]))
        self.assertTrue(torch.equal(new['center'][0],c[0]))
        self.assertGreater((new['center']-c).abs().max(),0.)
        self.assertLessEqual((new['center']-c).abs().max(),.12001)
        torch.testing.assert_close(new['right']-new['left'],g['right']-g['left'])


if __name__=='__main__':
    unittest.main()
