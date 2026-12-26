"""No state mutations, direction checks, degeneracy and causal V1.3 replay."""
import json
import unittest

import torch

from acs_v12_labels import Stream
from acs_v13 import ACS13, ReadPose
from acs_v13_pose import ACS13Pose, PoseSuggestionHead
from cache_acs_v13 import CHECKPOINT, entries


class TestPose(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)
        i,j = torch.meshgrid(torch.arange(200),torch.arange(100),indexing='ij')
        self.x,self.y = (i+.5)*.4-20,(j+.5)*.4-20
        self.mask = self.x.abs()<19
        self.head = PoseSuggestionHead()

    @staticmethod
    def features(x,y):
        return torch.stack([(x*.6).sin(),(y*.42).cos(),(.4*x+.2*y).cos(),
                            (.25*y-.6*x).sin(),(.31*x+.57*y).sin()],-1)

    def test_direction_and_covariance(self):
        x,y = self.x,self.y
        old = self.features(x,y)
        for d in ([.13,-.09,.005],[-.06,.12,-.007],[.0,.0,.01]):
            a,b,angle = torch.tensor(d)
            current = self.features(x*angle.cos()-y*angle.sin()+a,x*angle.sin()+y*angle.cos()+b)
            result=self.head(old,current,self.mask)
            self.assertTrue(result['valid'],result)
            torch.testing.assert_close(torch.tensor(result['delta']),torch.tensor(d),atol=.0015,rtol=.02)
            self.assertTrue((torch.linalg.eigvalsh(torch.tensor(result['covariance']))>0).all())
            self.assertGreater(result['quality'],.5)

    def test_abstain(self):
        field = self.features(self.x,self.y)
        self.assertFalse(self.head(field,field,self.mask)['valid'])
        self.assertFalse(self.head(field,field,~torch.ones_like(self.mask))['valid'])
        corridor = self.y.cos()[...,None]
        self.assertFalse(self.head(corridor,corridor,self.mask)['valid'])
        self.assertFalse(self.head(field,self.features(self.x+1.,self.y),self.mask)['valid'])
        wrong = torch.where(self.x[...,None]<0,self.features(self.x+.18,self.y),
                            self.features(self.x-.18,self.y))
        self.assertFalse(self.head(field,wrong,self.mask)['valid'])

    def test_actual_trunk(self):
        e = entries()[0]
        raw = Stream(e,0,supervise=False,hold=-1,drop=False).window(0,5,False)[0]
        source = ACS13().eval()
        source.load_trunk(torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['model'])
        model=ACS13Pose().eval()
        model.load_state_dict(source.state_dict(),strict=True)
        args=dict(stream_id=e['tag'],pose_versions=list(range(70,75)))
        with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
            base = source(raw)
            out = model(raw,**args)
            for k in ('feature','stamp','xy','chart','surface','flow','score'):
                torch.testing.assert_close(base[k],out[k],rtol=0,atol=0)
            records = out['pose_suggestion']
            self.assertEqual(records[0]['reason'],'reset')
            self.assertEqual(len(records),5)
            self.assertTrue(any('cells' in p for p in records[1:]))
            print('recorded poses',[(p['frame'],p['reason'],p.get('cells'),p['delta'])
                                    for p in records])
            json.dumps(records,allow_nan=False)
            for i,(step,p) in enumerate(zip(raw[0],records)):
                self.assertEqual(p['input_version'],70+i)
                self.assertEqual(p['target_us'],step.deadline)
                self.assertLessEqual(p.get('history_published_us',0),step.deadline)
            poses=[ReadPose(f.deadline,f.cap,f.pose,0.,0.) for f in raw[0]]
            f=raw[0][-1]
            poses[-1]=ReadPose(f.deadline,f.cap,(f.pose[0]+.17,f.pose[1],f.pose[2]),.02,.01)
            shifted=model(raw,poses=poses,**args)
            self.assertEqual(shifted['pose_suggestion'][:-1],records[:-1])
            self.assertEqual(shifted['pose_suggestion'][-1]['input_pose'],list(poses[-1].pose))
            torch.testing.assert_close(shifted['state'].value,out['state'].value,atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
