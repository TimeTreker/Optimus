"""Town15 map-only pilot and causal truncated-gradient fit. Inputs and targets stay separate."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from lane_graph import batched_graph_loss
from memory5k_inputs import CKPT, WORK
from metis_location import MapLocation
from metis_map import Frame, MetisMap
from metis_model import MapFusion, MetisMapping, MetisStream
from metis_sensors import graph_logits
from prepare_fusion5k import RIG, ROOT, arr, atomic_json, base_scene, digest, read
from sd_local_map import NavigationRoads
from topology_v5_data import MANIFEST, OUT

OSM = Path('/maps/Town15-navigation.osm')
SEED = 151224


class Cache:
    def __init__(self, pilot=False):
        src = OUT / ('pilot' if pilot else 'sensors')
        audit = read(OUT / 'check.json')
        meta = read(src / 'complete.json')
        assert len(audit['locked']) == 6 and audit['min_distance_m'] >= 68
        assert meta['inputs'] == audit['inputs']
        assert meta['inputs']['manifest'] == digest(ROOT / 'samples.json') == MANIFEST
        assert meta['inputs']['checkpoint'] == digest(CKPT)
        assert meta['inputs']['odometry'] == digest(WORK / 'steps.npy')
        self.version = digest(OSM)
        self.nav = NavigationRoads(OSM)
        self.steps = np.load(WORK / 'steps.npy')
        self.rows = read(ROOT / 'samples.json')
        self.shared, self.detail, self.field = [np.load(src / (k+'.npy'), mmap_mode='r')
                                               for k in ('shared', 'detail', 'field')]
        with (src / 'direct.jsonl').open() as f:
            self.raw = [json.loads(s) for s in f]
        n = 20 if pilot else 5000
        assert len(self.raw) == len(self.field) == len(self.shared) == len(self.detail) == n
        self.scene, _ = base_scene(CKPT)
        self.scene.requires_grad_(False).eval()
        assert self.scene.traffic.graph.decode_thresholds == meta['thresholds']
        self.poses = []
        for start in range(0, n, 100):
            clip = self.rows[start:min(n, start+100)]
            with (Path(clip[0]['folder']) / 'samples.jsonl').open() as log:
                sensors = {x['frame']: (x['gnss']['latitude'], x['gnss']['longitude'], x['imu']['compass_rad'])
                           for x in map(json.loads, log)}
            self.poses.extend(sensors[x['frame']] for x in clip)

    def frame(self, i, locator):
        row = self.rows[i]
        f = Frame(row['route'], row['frame'], (i % 100)/10., tuple(self.steps[i]))
        return locator.predict(f, self.poses[i])

    def batch(self, ids):
        return torch.from_numpy(self.shared[ids]), torch.from_numpy(self.detail[ids])

    def load(self):
        saved = torch.load(OUT / 'fusion.pt', map_location='cpu', weights_only=True)
        assert saved['sd'] == self.version and saved['manifest'] == MANIFEST
        assert saved['checkpoint'] == digest(CKPT)
        model = MapFusion()
        model.load_state_dict(saved['model'])
        return model.eval()


@torch.no_grad()
def live_smoke(data, fusion):
    # Also exercise the actual RGB -> DINOv3 -> camera lift -> shared scene path.
    model = MetisMapping(data.scene, fusion).eval()
    enc = data.scene.encoder
    history = MetisMap()
    locator = MapLocation(data.nav, data.version)
    current = None
    for i in range(2):
        f, roads = data.frame(i, locator)
        pair = [data.rows[i]['previous'], i]
        rgb = torch.from_numpy(arr('rgb')[pair])[None]
        lidar = torch.from_numpy(arr('lidar')[pair]).float()[None]
        motion = torch.tensor(arr('motion')[i]).float()[None]
        returns = torch.tensor(arr('returns')[i]).float()[None]
        result = model.step(history, f, rgb, lidar, motion, returns, roads=roads,
                            calibration=enc.camera_parameters(RIG))
        snap = result['snapshot']
        assert snap is history.latest and snap.frame == f
        assert locator.correct(snap) is not None
        assert all(torch.isfinite(result[k]).all() for k in ('features', 'virtual_divider', 'occupancy', 'future_1s'))
        current = result['map_inputs'][0].abs().sum((1, 2, 3)).tolist()
        print('RGB forward', i, 'map magnitudes', current, 'tracks', len(snap.tracks['lanes']))
    assert min(current) > 0


def fit(pilot):
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    if not pilot:
        assert read(OUT/'smoke.json')['frames'] == 20
    dst = OUT / ('smoke.json' if pilot else 'fit.json')
    if dst.exists() or (not pilot and (OUT/'fusion.pt').exists()):
        raise FileExistsError('select a fresh run')
    data = Cache(pilot)
    fusion = MapFusion()
    if pilot:
        live_smoke(data, fusion)
    opt = torch.optim.AdamW(fusion.parameters(), lr=.001, weight_decay=.001)
    labels = list(map(arr, ('lane_geometry', 'lane_links', 'lane_count')))
    curve = []
    activity = np.zeros(3, dtype=int)
    start = time.monotonic()
    # Each batch contains distinct streams at exactly one time. No reference enters memory.
    groups = [[0]] if pilot else np.random.default_rng(SEED).permutation(50).reshape(5, 10)
    for clips in groups:
        maps = [MetisMap() for _ in clips]
        locators = [MapLocation(data.nav, data.version) for _ in clips]
        for j in range(20 if pilot else 100):
            ids = np.asarray(clips)*100+j
            reads = []
            for i, m, loc in zip(ids, maps, locators):
                f, roads = data.frame(i, loc)
                reads.append(m.read(f, data.raw[i], data.field[i], roads))
            layers = torch.from_numpy(np.stack([r.layers for r in reads]))
            activity += (layers.abs().sum((2, 3, 4)) > 0).sum(0).numpy()
            shared, detail = data.batch(ids)
            fused = fusion(shared, layers)
            graph = graph_logits(data.scene, fused, detail)
            for k, (m, r, loc) in enumerate(zip(maps, reads, locators)):
                snap = m.publish(r, data.scene.traffic.graph.decode(graph, k))
                loc.correct(snap)
            geom, links, count = [torch.from_numpy(x[ids]) for x in labels]
            parts = batched_graph_loss(graph, geom.float(), links[:, 0], links[:, 1], count,
                                       torch.ones_like(count, dtype=torch.bool), focus_connections=True)
            loss = parts[0] + parts[1] + .35 * parts[2]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1., error_if_nonfinite=True)
            assert torch.isfinite(loss) and all(p.grad is None for p in data.scene.parameters())
            if not pilot:
                opt.step()
            curve.append(dict(step=len(curve)+1, loss=loss.item(), grad=norm.item(),
                              presence=parts[0].item(), geometry=parts[1].item(), edges=parts[2].item()))
            if len(curve) % 50 == 0:
                print(len(curve), curve[-1], 'seconds', round(time.monotonic()-start, 1))
    assert min(activity) > 0 and max(row['grad'] for row in curve) > 0
    if not pilot:
        assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in fusion.parameters())
        torch.save(dict(model=fusion.state_dict(), manifest=MANIFEST, checkpoint=digest(CKPT), sd=data.version,
                        seed=SEED), OUT/'fusion.pt')
    info = dict(frames=len(data.raw), activity=activity.tolist(), steps=len(curve),
                parameters=sum(p.numel() for p in fusion.parameters()), seed=SEED, sd=data.version,
                manifest=MANIFEST, checkpoint=digest(CKPT), curve=curve)
    atomic_json(dst, info)
    print('OK', {k:v for k,v in info.items() if k != 'curve'})


@torch.inference_mode()
def verify_stream():
    """Reload the trained adapter and run real, uncached spatial inputs across a dropout."""
    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    data = Cache(pilot=True)
    stream = MetisStream(MetisMapping(data.scene, data.load()), MapLocation(data.nav, data.version))
    rig = data.scene.encoder.camera_parameters(RIG)
    records = []
    history_sizes = []
    for i in range(9):
        row = data.rows[i]
        f = Frame(row['route'], row['frame'], i/10., tuple(data.steps[i]))
        args = [torch.tensor(arr(k)[i:i+1]) for k in ('rgb', 'lidar', 'returns')]
        args[1:] = [t.float() for t in args[1:]]
        snap = stream.step(f, data.poses[i] if i != 7 else None, *(args if i != 5 else [None]*3),
                           calibration=rig, calibration_id='Town15')
        result = stream.locator.correct(snap)
        assert (result is None) == (i == 7)
        assert (snap.scene is None) == (i == 5)
        assert (not snap.roads) == (i == 7)
        if snap.scene:
            for k in ('features', 'detail', 'space', 'occupancy', 'future_1s', 'virtual_divider'):
                assert torch.isfinite(snap.scene[k]).all()
            assert snap.scene['traffic']['vectors']
        else:
            assert not snap.sensor_view['lanes']
        records.append(dict(seq=f.seq, tracks=len(snap.tracks['lanes']), sd=len(snap.roads),
                            measured=len(snap.sensor_view['lanes']), sensor=snap.scene is not None))
        history_sizes.append(len(stream.past))
    assert history_sizes == [1, 2, 3, 4, 4, 0, 1, 2, 3]
    atomic_json(OUT/'stream.json', dict(frames=records, cache=history_sizes, sha=digest(OUT/'fusion.pt')))
    print('stream OK', records)
