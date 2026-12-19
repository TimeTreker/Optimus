import json
import tempfile
import unittest
from pathlib import Path

from record_acs_native_epochs import open_db, capture, publish, summary


class Reports(unittest.TestCase):
    def test_missing_start_repeated_snapshot_and_resume(self):
        db = open_db(':memory:')
        s = dict(epoch=1, frames=20, steps=2, device='cpu', phase='train',
                 total=40, last=dict(loss=2., terms=dict(plan=1.98, cl=.2)), skips=0,
                 history=[], updated=10, elapsed=10)
        capture(db, s)
        s.update(phase='switch')
        capture(db, s)
        s.update(phase='train', device='cuda', frames=30, steps=3,
                 last=dict(loss=.02, terms=dict(cl=.2)))
        capture(db, s)
        row = summary(db,1,s)
        self.assertEqual((row['observed'],row['expected']), (2,3))
        self.assertEqual(row['metrics']['with_plan']['mean'],2.)
        self.assertEqual(row['metrics']['plan']['n'],1)
        self.assertEqual(row['metrics']['without_plan']['mean'],.02)
        self.assertEqual(row['metrics']['all']['mean'],1.01)
        self.assertIsNone(row['metrics']['mask']['mean'])
        self.assertEqual(row['devices'],{'cpu':1,'cuda':1})
        s.update(frames=20,steps=2)
        capture(db,s)
        self.assertEqual(summary(db,1,s)['observed'],1)

    def test_completion_dev_replay_and_new_epoch(self):
        db = open_db(':memory:')
        s = dict(epoch=1,frames=10,steps=1,device='cuda',phase='dev',
                 total=10,last=dict(loss=.2,terms=dict(cl=2.0)),skips=0,
                 history=[],updated=10,elapsed=10)
        capture(db,s)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            publish(db,p,s)
            self.assertFalse((p/'epoch-001.json').exists())
            s.update(epoch=2,steps=2,phase='train',history=[dict(epoch=1,n=9598,ade=2.,fde=5.)])
            capture(db,s)
            publish(db,p,s)
            rep=json.loads((p/'report.json').read_text())
            self.assertEqual(rep['current']['expected'],1)
            self.assertEqual(rep['completed'][0]['dev']['ade'],2.)
            self.assertTrue((p/'epoch-001.json').exists())
            s.update(epoch=3,frames=0,phase='done')
            s['history'].append(dict(epoch=2,n=9598,ade=1.,fde=3.))
            capture(db,s)
            publish(db,p,s)
            rep=json.loads((p/'report.json').read_text())
            self.assertEqual(len(rep['completed']),2)
            self.assertIsNone(rep['current'])
            self.assertIn('已评估',(p/'index.html').read_text())
