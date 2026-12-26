"""Exercise the group handoff with real sensors, no production writes."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
import cv2
import acs_quick_review as review
from acs_shards import INDEX,validate,grouped_order
from acs_staged import ROOT, read, student, protocol, NoTrajectory
from acs_v12 import ACS12
from acs_v12_labels import Stream


class ShortClip(Stream):
    def batches(self,*args,**kwargs):
        yield 0,3,self.window(0,3,False)


class GroupEnd(unittest.TestCase):
    def test_real_pair_and_resume(self):
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        m,_=protocol()
        index=validate(m,read(INDEX))
        jobs,groups=grouped_order(m,index,1)
        net=student()
        net.planner=NoTrajectory()
        ck=torch.load(ROOT/'latest-1.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(ck['model'])
        s=dict(ck['progress'])
        # Test fixture has only three held-out frames. Write the results only
        # into this disposable Docker container, never into /job or the site.
        ix=dict(index,quick=index['quick'][:1],quick_n=3)
        s.update(offset=0,frames=10000,trained=10000,closed=0,epoch=1,group_start={},
                 groups={k:groups[0][k] for k in ('scale','expert')})
        calls=[]
        with tempfile.TemporaryDirectory() as tmp, patch.object(review,'ROOT',Path(tmp)), \
                patch.object(review,'WEB',Path(tmp)),patch.object(review,'Stream',ShortClip):
            def finish():
                review.boundary(net,'cpu',1,s,m,groups,ix,lambda:None,
                    lambda phase,**d:calls.append((phase,d['dev_frames'])),lambda:None)
            finish()
            self.assertTrue(net.training)
            self.assertEqual(calls,[('quick',0),('quick',3),('quick',0),('quick',3)])
            self.assertTrue((Path(tmp)/'group-weights/epoch-001/group-001.pt').exists())
            self.assertEqual(review.progress(s,groups)['frames'],0)
            self.assertEqual(review.progress(s,groups)['id'],2)
            self.assertEqual(review.difference(s)['means'],{})
            finish()
            rows=read(Path(tmp)/'group-results.json')
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['metrics']['n'],3)
            self.assertEqual(s['closed'],1)
