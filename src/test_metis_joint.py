import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import monitor_metis_joint as monitor
import torch
import numpy as np
from monitor_metis_joint import classify
from metis_joint import lane_field
from metis_joint_data import splits
from train_metis_joint import EPOCHS


class InputTests(unittest.TestCase):
    def test_resumed_prefetch(self):
        from metis_joint_stream import Prefetch, StreamClip
        from metis_joint_data import Clip, Sensors
        sensors = Sensors()
        e = splits()[0][0]
        old = Clip(e, sensors)
        with TemporaryDirectory() as d, patch('metis_joint_stream.BUDGET', 0):
            for field in ('read', 'cached'):
                with Prefetch(sensors, 'cpu', Path(d), workers=2, depth=3) as loader:
                    stream = StreamClip(e, sensors, loader.pool, loader.cache)
                    seen = []
                    for _, a, b, x, y, _ in loader.read(loader.batches(stream, 37, 64, 8)):
                        seen.extend(range(a,b))
                        self.assertTrue((x['back'][:,0] <= x['back'][:,1]).all())
                        for actual, expected in zip((x,y), old.batch(a,b,'cpu')):
                            for key in expected:
                                self.assertTrue(torch.equal(actual[key], expected[key]), key)
                                self.assertEqual(actual[key].stride(), expected[key].stride(), key)
                    self.assertEqual(seen, list(range(37,64)))
                    self.assertEqual(stream.count[field], 96)

    def test_optics(self):
        from export_joint_projection import optics, CAMERAS, RIG
        from project_road_camera import mount_matrix, camera_projection
        for name in CAMERAS:
            cam = RIG[name]
            xyz = np.array([[12.,-2.,.3,1.], [7.,1.,-.9,1.], [10.,0.,0.,1.]])@mount_matrix(cam).T
            uvz = xyz@np.array(optics(cam)['matrix']).T
            uv = uvz[:,:2]/uvz[:,2:]
            self.assertTrue(np.allclose(uv[-1], (240,135), atol=.001))
            expected = camera_projection(np.eye(4), {}, cam, [(xyz[:,:3], dict(geometry='LineString'))])
            self.assertTrue(np.allclose(uv, expected['features'][0]['points_px'], atol=.006))

    def test_plane(self):
        from export_joint_projection import ground
        x, y = np.meshgrid(np.arange(-8,28,.5),np.arange(-16,16,.5))
        pts = np.stack([x,y,.02*x-.01*y+.05],-1).reshape(-1,3)
        heights, coef, _ = ground(pts)
        self.assertTrue(np.allclose(coef,[.02,-.01,.05]))
        self.assertAlmostEqual(heights[-1],.45)


class MonitorTest(unittest.TestCase):
    def test_free(self):
        gpu = [32607, 810, 31797, 3]
        self.assertTrue(classify(gpu, [(92, '/usr/bin/ptyxis', 34)])['allowed'])
        self.assertFalse(classify(gpu, [(17, 'python', 10)])['allowed'])
        self.assertFalse(classify([32607, 22000, 10607, 0], [])['allowed'])
        self.assertFalse(classify([32607, 810, 31797, 22], [])['allowed'])

    def test_yield(self):
        busy = [32607, 18000, 14000, 85]
        self.assertTrue(classify(busy, [(11, 'python', 16000)], {11})['allowed'])
        self.assertFalse(classify(busy, [(11, 'python', 16000), (98, 'python', 12)], {11})['allowed'])

    def test_half_hour_handoff_and_release(self):
        # Advance a virtual clock, leaving all real devices and processes untouched.
        when = [0]
        launches, polls = [], []

        def probe(own):
            polls.append((when[0], own))
            return dict(checked=when[0], allowed=1800 <= when[0] < 3600)

        def sleep(_):
            when[0] += 600

        class FakeWorker:
            def __init__(self, args):
                launches.append((when[0], args[-1]))

            def poll(self):
                self.returncode = (75 if monitor.SWITCH.exists() else
                                   0 if len(launches) == 3 else None)
                return self.returncode

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (patch.multiple(monitor, ROOT=path, WEB=path, SWITCH=path/'yield-request',
                                 probe=lambda own=None: probe(own)),
                  patch.object(monitor.time, 'time', side_effect=lambda: when[0]),
                  patch.object(monitor.time, 'sleep', side_effect=sleep),
                  patch.object(monitor.signal, 'signal'),
                  patch.object(monitor.subprocess, 'Popen', FakeWorker),
                  patch.object(monitor.subprocess, 'check_output', return_value='PID\n38\n')):
                monitor.monitor()
                self.assertEqual([v[1] for v in launches], ['cpu', 'cuda', 'cpu'])
                self.assertEqual(polls[1], (1800, None))
                self.assertEqual(polls[3], (4200, {38}))
                self.assertEqual(json.loads((path/'device.json').read_text())['device'], 'done')

    def test_fail_closed(self):
        with patch.object(monitor, 'query', side_effect=RuntimeError('driver unavailable')):
            self.assertFalse(monitor.probe()['allowed'])

    def test_per_run_epoch_limit(self):
        from train_metis_joint import epoch_limit
        with TemporaryDirectory() as folder:
            root=Path(folder)
            self.assertEqual(epoch_limit(root),500)
            path=root/'epoch-limit.json'
            path.write_text(json.dumps({'max_epochs':88}))
            self.assertEqual(epoch_limit(root),88)
            for bad in (0,-1,True,88.5,501,'88'):
                path.write_text(json.dumps({'max_epochs':bad}))
                with self.assertRaises(ValueError):
                    epoch_limit(root)

    def test_manifest(self):
        train, dev = splits()
        self.assertEqual(EPOCHS, 500)
        self.assertEqual((len(train), len(dev)), (1811, 43))
        self.assertFalse(set(e['route'] for e in train) & set(e['route'] for e in dev))

    def test_directed_evidence(self):
        q = torch.tensor([[[[0., 1.], [1., 1.], [2., 1.]], [[2., 1.], [4., 1.], [6., 1.]]]], requires_grad=True)
        edges = torch.tensor([[[-9., 2.], [-9., -9.]]], requires_grad=True)
        p = torch.ones(1, 2, requires_grad=True)
        field = lane_field(dict(center=q, presence=p, edges=edges))
        self.assertEqual(field.shape, (1, 5, 32, 32))
        self.assertTrue(field[0, 3:].sum() > .5)
        field.square().sum().backward()
        for v in q, p, edges:
            self.assertGreater(v.grad.norm(), 0)


if __name__ == '__main__':
    unittest.main()
