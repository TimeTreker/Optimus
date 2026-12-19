"""CPU contract tests for the independent road-topology localizer."""
from http.client import HTTPConnection
import json
import threading
import unittest
import numpy as np
from topology_location import (TopologyLocation, RoadIndex, from_joint, direct_packet,
                               server, rot, translated)


def road_index(links=True):
    g = [dict(id=i, count=1, p=[[a, 0.], [b, 0.]]) for i,(a,b) in enumerate([(-30,0),(0,40)])]
    return RoadIndex(dict(schema='Optimus.SD.roads/1', source='test', crs='metres east,south',
                          groups=g, links=[[0,1]] if links else []))


def packet(i, edges=True):
    step = .15*i
    lat, lon = translated(41.5, 2.1, [2.+step, 1.])
    lanes = [dict(id=j*9, center=np.stack([np.linspace(a-step,b-step,12),np.zeros(12)],1))
             for j,(a,b) in enumerate([(-7.,0.),(0.,16.)])]
    graph = dict(coordinate_frame='ego', units='m', lanes=lanes,
                 successors=[{'from':0,'to':9}] if edges else [])
    return dict(mission_id='abc', frame=i, sim_time_s=.1*i, latitude=lat, longitude=lon,
                step=[.1,.15,0,0], compass_rad=np.pi/2, gnss_accuracy_m=3.,
                bev=direct_packet(graph,i,.1*i))


class ServiceTests(unittest.TestCase):
    def test_decode_only_direct(self):
        import torch
        from lane_graph import decode_lane_graph
        centers = torch.tensor(np.array(packet(0)['bev']['centers'])[None])
        pred = dict(center=centers, left=centers, right=centers, presence=torch.full((1,2), 5.),
                    edges=torch.tensor([[[-5.,5.],[-5.,-5.]]]))
        out = dict(fused=None, direct=dict(traffic=dict(lanes=pred)))
        self.assertEqual(from_joint(decode_lane_graph, out, 0, 0, 0), packet(0)['bev'])

    def test_ablations_and_feedback(self):
        nav = road_index()
        full, geo, no_edges = [TopologyLocation(nav, m) for m in ('topology','geometry','topology')]
        wrong = TopologyLocation(road_index(False))
        for i in range(12):
            x = packet(i)
            v = full.observe(**x)
            g = geo.observe(**x)
            n = no_edges.observe(**packet(i,False))
            w = wrong.observe(**x)
            np.testing.assert_allclose(v['geometry_xy_m'],g['pose_xy_yaw'][:2])
            np.testing.assert_allclose(n['pose_xy_yaw'],g['pose_xy_yaw'])
            np.testing.assert_allclose(w['pose_xy_yaw'],g['pose_xy_yaw'])
            np.testing.assert_allclose(v['odom_from_ego'],g['odom_from_ego'])
            o = v['odom_from_ego']
            m = v['map_from_odom']
            np.testing.assert_allclose(m[:2]+rot(m[2])@o[:2],v['pose_xy_yaw'][:2],atol=1.e-6)
            if i < 3:
                self.assertNotEqual(v['decision'],'topology')
            if i:
                np.testing.assert_allclose(v['predicted_xy_m'],np.add(old,[.15,0]),atol=1.e-6)
            old = v['pose_xy_yaw'][:2]
        self.assertEqual(v['decision'],'topology')
        self.assertLess(v['pose_xy_yaw'][0],g['pose_xy_yaw'][0]-.15)
        self.assertLess(v['pose_xy_yaw'][1],1.)
        self.assertEqual(full.observe(**packet(12,False))['decision'],'geometry')

    def test_rejection_and_order(self):
        node = TopologyLocation(road_index())
        for change in [dict(source='fused'),dict(source='sd'),dict(time=1.),dict(frame=10),
                       dict(truth=[]),dict(links=[[0,1,1]]),dict(links=[[4,0]]),
                       dict(links=[[0,0]]),dict(centers=[[[np.nan]*2]*12])]:
            x = packet(1)
            x['bev'].update(change)
            with self.assertRaises(ValueError):
                node.observe(**x)
        node.observe(**packet(1))
        with self.assertRaises(ValueError):
            node.observe(**packet(1))

    def test_no_sd_and_restart(self):
        nav = road_index()
        node = TopologyLocation(nav)
        for i in range(6):
            node.observe(**packet(i))
        x = packet(6)
        v = node.observe(**dict(x,sd_available=False))
        self.assertEqual(v['decision'],'motion')
        self.assertEqual(v['motion_xy_m'],v['pose_xy_yaw'][:2])
        self.assertEqual(node.observe(**dict(packet(7),bev=None))['decision'],'motion')
        for sample in [packet(16),dict(packet(0),mission_id='new')]:
            self.assertEqual(node.observe(**sample),TopologyLocation(nav).observe(**sample))

    def test_directionality(self):
        node = TopologyLocation(road_index())
        for i in range(10):
            x = packet(i)
            x['bev']['links'] = [[1,0]]
            self.assertNotEqual(node.observe(**x)['decision'],'topology')

    def test_unreported_bias_requires_consensus(self):
        node = TopologyLocation(road_index())
        for i in range(10):
            msg = packet(i,False)
            msg['latitude'], msg['longitude'] = translated(41.5,2.1,[.15*i,3.])
            msg['gnss_accuracy_m'] = .85
            fix = node.observe(**msg)
            if i < 6:
                self.assertFalse(fix['expanded'])
        self.assertTrue(fix['expanded'])
        self.assertLess(fix['pose_xy_yaw'][1],1.5)

    def test_yaw_and_offset_modes(self):
        node = TopologyLocation(road_index())
        for i in range(12):
            msg = packet(i)
            msg['latitude'], msg['longitude'] = translated(41.5,2.1,[.15*i,0.])
            msg.update(compass_rad=np.pi/2+np.deg2rad(2), compass_std_deg=2., gnss_accuracy_m=.85)
            fix = node.observe(**msg)
            self.assertFalse(fix['expanded'])
        self.assertLess(abs(fix['pose_xy_yaw'][2]),np.deg2rad(2))

    def test_http(self):
        with server('127.0.0.1',0,'/roads.json') as app:
            thread = threading.Thread(target=app.serve_forever,daemon=True)
            thread.start()
            try:
                for method,path,msg,expected in [('GET','/health',None,200),('POST','/locate',packet(1),200),
                                                 ('POST','/locate',packet(1),400)]:
                    conn = HTTPConnection(*app.server_address,timeout=3)
                    conn.request(method,path,json.dumps(msg) if msg else None)
                    res = conn.getresponse()
                    body = json.loads(res.read())
                    self.assertEqual(res.status,expected)
                    if method=='POST' and expected==200:
                        self.assertEqual(body['navigation_fix']['frame'],1)
                    conn.close()
            finally:
                app.shutdown()
                thread.join()


if __name__ == '__main__':
    unittest.main()
