import unittest
from dataclasses import replace

import numpy as np
import torch

from metis_location import MapLocation
from metis_map import EMPTY, Frame, MetisMap, observe
from metis_model import MapFusion, integrate


def lane(i, start=0., y=0.):
    p = np.column_stack([np.arange(start, start+12), np.full(12, y)])
    return dict(id=i, center=p.tolist(), confidence=.9)


GRAPH = dict(lanes=[lane(5), lane(6, 12.)],
             successors=[{'from': 5, 'to': 6, 'confidence': .9}])
ROAD = dict(id=7, points=[[0., 0.], [12., 0.]], junction=False, successors=[])
FIELD = np.zeros((5, 64, 64), 'f4')
FIELD[[1, 4]] = 1.


def frame(seq, **kwargs):
    f = Frame('a', seq, seq / 10., (.1 if seq else 0., 0., 0., 0.), 'map', 1.)
    return replace(f, **kwargs)


def step(state, i, roads=(), graph=GRAPH, prediction=GRAPH, **kw):
    return state.publish(state.read(frame(i, **kw), graph, FIELD, roads), prediction)


class MapTests(unittest.TestCase):
    def test_compose_per_frame_odometry(self):
        np.testing.assert_allclose(integrate([(.1, 2., 0., np.pi/2), (.1, 3., 1., -.1)]),
                                   [1., 3., np.pi/2-.1])

    def test_raw_points_do_not_move_or_inherit_ids(self):
        m = MetisMap()
        changed = dict(lanes=[lane(42, y=.5)], successors=[])
        pub = step(m, 0, [ROAD], prediction=changed)
        self.assertEqual(pub.sensor_view['lanes'][0]['center'], GRAPH['lanes'][0]['center'])
        self.assertEqual(pub.sensor_view['lanes'][0]['id'], 5)
        self.assertEqual(pub.sensor_view['successors'], GRAPH['successors'])
        self.assertEqual(pub.tracks['lanes'][0]['center'][0, 1], .5)
        r = m.read(frame(1), GRAPH, FIELD, [ROAD])
        self.assertEqual(r.history['lanes'][0]['center'][0, 1], .5)
        self.assertTrue((np.abs(r.layers).sum((1, 2, 3)) > 0).all())
        self.assertGreater(r.layers[0, 3].sum(), 0)
        self.assertGreater(r.layers[0, 4].sum(), 0)
        self.assertEqual(r.sensor_view['lanes'], pub.sensor_view['lanes'])
        for version, roads, quality in [('map', [], 1.), ('v2', [ROAD], 1.), ('map', [ROAD], 0.)]:
            r = m.read(frame(1, version=version, quality=quality), GRAPH, FIELD, roads)
            self.assertEqual(r.history['lanes'][0]['center'][0, 1], 0.)
            self.assertEqual(r.sensor_view['lanes'], pub.sensor_view['lanes'])

    def test_optional_directed_feedback(self):
        m = MetisMap(edge_feedback=True)
        pred = dict(GRAPH, successors=[{'from': 5, 'to': 6, 'confidence': .72},
                                       {'from': 6, 'to': 5, 'confidence': .99}])
        pub = step(m, 0, [ROAD], prediction=pred)
        self.assertEqual(pub.sensor_view['successors'], GRAPH['successors'])
        self.assertEqual(len(pub.tracks['successors']), 1)
        same = m.read(frame(1), GRAPH, FIELD, [ROAD])
        self.assertAlmostEqual(same.history['successors'][0]['confidence'], .81)
        self.assertEqual(same.history['successors'][0]['support'], 1)
        missing = m.read(frame(1, quality=0.), GRAPH, FIELD, [])
        self.assertAlmostEqual(missing.history['successors'][0]['confidence'], .9)
        self.assertGreater(missing.layers[1, 3].sum(), same.layers[1, 3].sum())

    def test_no_self_confirmation(self):
        m = MetisMap()
        for j in range(5):
            r = m.read(frame(j), EMPTY, FIELD, [ROAD, ROAD], np.ones((64, 64), bool))
            pub = m.publish(r, GRAPH)
            self.assertFalse(pub.tracks['lanes'])
            self.assertEqual(len(pub.roads), 1)
            self.assertEqual(pub.roads[0]['support'], 0)
            self.assertFalse(pub.sensor_view['lanes'])
            self.assertFalse(pub.sensor_view['successors'])

    def test_visibility_and_edge(self):
        m = MetisMap()
        step(m, 0)
        mask = np.zeros((64, 64), bool)
        mask[33:35, :] = True
        r = m.read(frame(1), GRAPH, FIELD, occluded=mask)
        self.assertFalse(r.evidence['successors'])
        self.assertEqual(len(r.sensor_view['lanes']), 1)
        pub = m.publish(r, GRAPH)
        points = pub.tracks['lanes'][0]
        self.assertEqual(points['support'][0], 2)
        self.assertEqual(points['support'][-1], 1)
        self.assertGreater(points['age'][-1], 0)
        self.assertEqual(pub.tracks['successors'][0]['support'], 1)
        self.assertGreater(pub.tracks['successors'][0]['age'], 0)
        with self.assertRaises(ValueError):
            observe(pub.graph, FIELD)

    def test_bad_crop_and_conflict(self):
        outside = np.zeros_like(FIELD)
        outside[3] = 1.
        m = MetisMap()
        for i in range(3):
            r = m.read(frame(i), EMPTY, outside, [ROAD])
            s = m.publish(r, EMPTY)
            self.assertEqual(r.layers[2].sum(), 0.)
        self.assertEqual(s.roads[0]['state'], 'invalidated')
        self.assertEqual(m.read(frame(3, version='new'), GRAPH, FIELD, [ROAD]).roads[0]['support'], 1)

    def test_sequential_publish(self):
        m = MetisMap()
        first = m.read(frame(0), GRAPH, FIELD)
        m.publish(first, GRAPH)
        with self.assertRaises(ValueError):
            m.publish(first, GRAPH)
        with self.assertRaises(ValueError):
            step(m, 0)
        for f in (frame(1, stream='b'), frame(1, step=(.1, 10., 0., 0.)), frame(1, stamp=.5)):
            self.assertFalse(m.read(f, GRAPH, FIELD).history['lanes'])
        self.assertEqual(m.latest.frame.seq, 0)

    def test_odom_and_expiry(self):
        m = MetisMap()
        step(m, 0)
        pub = m.coast(frame(1, step=(.1, 1., 0., 0.)))
        self.assertAlmostEqual(pub.graph['lanes'][0]['center'][0][0], -1.)
        self.assertFalse(pub.sensor_view['lanes'])
        for j in range(2, 17):
            pub = m.coast(frame(j))
        self.assertFalse(pub.tracks['lanes'])
        self.assertFalse(pub.graph['successors'])

    def test_location_is_delayed(self):
        class Nav:
            def local(self, lat, lon, compass, **kwargs):
                self.lon = lon
                return [ROAD]
        nav = Nav()
        loc = MapLocation(nav, 'map')
        pose = (41.5, 2.1, 1.)
        f, roads = loc.predict(frame(0), pose)
        m = MetisMap()
        snap = m.publish(m.read(f, GRAPH, FIELD, roads), GRAPH)
        loc.matcher.observe = lambda *args: dict(decision='move', correction_east_north_m=[1., 0.])
        self.assertIsNotNone(loc.correct(snap))
        self.assertEqual(nav.lon, pose[1])
        self.assertIsNone(loc.correct(snap))
        loc.predict(frame(1), pose)
        self.assertGreater(nav.lon, pose[1])
        self.assertIsNone(loc.correct(snap))
        missing, roads = loc.predict(frame(2), None)
        self.assertFalse(roads)
        self.assertEqual(missing.quality, 0)

    def test_opt_in_and_gradients(self):
        m = MetisMap(sd=False, history=False)
        step(m, 0, [ROAD])
        r = m.read(frame(1), GRAPH, FIELD, [ROAD])
        self.assertFalse(r.layers[1:].any())
        shared = torch.randn(1, 48, 32, 32)
        layers = torch.randn(1, 3, 5, 32, 32, requires_grad=True)
        model = MapFusion()
        self.assertTrue(torch.equal(shared, model(shared, layers)))
        torch.nn.init.normal_(model.project.weight, std=.05)
        self.assertTrue(torch.equal(shared, model(shared, torch.zeros_like(layers))))
        model(shared, layers).mean().backward()
        self.assertTrue((layers.grad.abs().sum((2, 3, 4)) > 0).all())
