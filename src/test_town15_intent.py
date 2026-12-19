"""Native Town15 mission inputs. Run with mounted recording index and Town15.xodr."""
import unittest
import numpy as np
from acs_native_data import ROOT, read, load, intent
from audit_town15_intent import legacy
from town15_intent import mission


class Navigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (ROOT/'manifest.json').exists():
            cls.m=read(ROOT/'manifest.json')
        else:
            from acs_native_data import split
            train,dev=split()
            cls.m=dict(train=train,dev=dev)

    def test_reference_point_and_goal(self):
        e=next(x for x in self.m['dev'] if x['tag']=='dev-26')
        rows,meta=load(e)
        goal=intent(meta,rows)
        np.testing.assert_allclose(goal[0,:3]*40,[16.83735,-.15704,16.83808],atol=.005)
        self.assertEqual(legacy(meta,rows)[0,2],2.)
        self.assertFalse((goal[:,2]>=2.).any())
        self.assertNotIn('anchors',meta['route'])

    def test_prefix_and_source(self):
        rows,meta=load(self.m['dev'][0])
        current=[{'gnss':r['gnss'],'imu':{'compass_rad':r['imu']['compass_rad']}} for r in rows[:12]]
        np.testing.assert_array_equal(intent(meta,rows)[:12],intent(meta,current))

    def test_unchanged_expert(self):
        rows,m=load(next(e for e in self.m['train'] if e['name']=='expert'))
        self.assertIs(mission(m),m)
        anchors=m['route']['anchors']
        self.assertIs(mission(m)['route']['anchors'],anchors)
        self.assertTrue(np.isfinite(intent(m,rows)).all())

    def test_stride_and_terminal(self):
        for n in (2,10,11,19,20):
            meta={'route':{},'site':{'path':[[i,0,0] for i in range(n)]}}
            path=mission(meta)['route']['anchors']
            self.assertEqual(len(path),len({*range(0,n,9),n-1}))
            self.assertTrue(all(p['command']=='follow' for p in path))

    def test_clip_starts_mid_route(self):
        e=next(e for e in self.m['train'] if e['tag']=='scale-207')
        rows,meta=load(e)
        goal=intent(meta,rows)
        np.testing.assert_array_equal(goal[0],intent(meta,rows[:1])[0])
        self.assertTrue((goal[:,0]>=0).all())

    def test_no_path(self):
        with self.assertRaises(ValueError):
            mission({'route':{},'site':{'path':[]}})


if __name__=='__main__':
    unittest.main()
