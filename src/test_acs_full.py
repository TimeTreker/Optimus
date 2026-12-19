"""Full-epoch ACS checks, including the real gap and truncated-window restart."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from acs_full_stream import TrainingStream, FullSensors, cached, save_target, boundaries, correspondences
from metis_joint_data import splits
from train_metis_joint import batch_stream


class FullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.dev = splits()

    def test_real_gap_resume(self):
        e = next(e for e in self.train if e['tag']=='expert-61')
        with TemporaryDirectory() as d:
            s = FullSensors(torch.nn.Identity(),'test',Path(d))
            with TrainingStream(s,'cpu',s.raw_cache,workers=2,depth=2) as stream:
                # Begin off the usual 8-frame boundary so the split is observable.
                batches = list(stream.sequence([e],8,offset=83))
                self.assertEqual([(a,b) for _,a,b in batches[:2]],[(83,88),(88,96)])
                self.assertEqual([i for _,a,b in batches for i in range(a,b)],list(range(83,330)))
                observed = list(stream.read(iter(batches[:2])))
                clip,a,b,first,_,_ = observed[-1]
                self.assertEqual(clip.reset,[88])
                self.assertEqual(first['interval_us'][0],0)
                self.assertFalse(first['step'][0].any())
                self.assertEqual(first['back'][0].tolist(),[0,0])
                resume = list(stream.sequence([e],8,offset=88))
                rest = next(stream.read(iter(resume[:1])))[3]
                self.assertTrue(all(torch.equal(first[k],rest[k]) for k in first))
                self.assertEqual((resume[-1][1],resume[-1][2]),(328,330))

    def test_order_and_expiry(self):
        self.assertEqual(boundaries(np.array([0,100000,300000,600000,1000000])),[4])
        with self.assertRaises(AssertionError):
            boundaries(np.array([2,1]))

    def test_cache_key(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'a.pt'
            item = dict(index=torch.tensor([1,2]),weight=torch.ones(2),value=torch.ones(2,384).half())
            from unittest.mock import patch
            with patch('acs_full_stream.BUDGET',0):
                save_target(p,'key',4,item)
            self.assertIsNone(cached(p,'other',4))
            self.assertIsNone(cached(p,'key',3))
            actual = cached(p,'key',4)
            for k in item:
                self.assertTrue(torch.equal(actual[k],item[k]))
            p.write_bytes(b'')
            self.assertIsNone(cached(p,'key',4))

    def test_no_points(self):
        m = correspondences([np.zeros((0,4),'f4')])
        self.assertEqual(len(m['index']),0)
        self.assertEqual(tuple(m['grid'].shape),(4,1,1,2))

    def test_dev_excludes_teacher(self):
        with TemporaryDirectory() as d:
            s = FullSensors(torch.nn.Identity(),'test',Path(d))
            batches = batch_stream(self.dev[:1],s,'cpu',8,single_sample=True)
            rows = list(batches)
            self.assertEqual(sum(b-a for _,a,b,*_ in rows),32)
            self.assertTrue(all('teacher' not in x and 'teacher' not in y for _,_,_,x,y,_ in rows))
            self.assertFalse(list(s.cache.iterdir()))


if __name__=='__main__':
    unittest.main()
