"""Immutable Town15 inputs. Only the loss, scoring and replay writer request targets."""
from pathlib import Path
import numpy as np
import torch
from bev_policy import relative_pose
from prepare_fusion5k import ARCH, ROOT, arr, read_rows, read, digest, atomic_json
from memory5k_inputs import WORK, CKPT, load_clip

OUT = Path('/results')
V4 = Path('/v4')
EVIDENCE = Path('/evidence.npy')
MANIFEST = '6762c3e0750287efcc2888be862b1ef5200683df88124347f5b8f5cc0a056ffe'


def provenance():
    meta = read(WORK/'observations.json')
    cache = read(Path('/evidence.json'))
    assert meta == cache['meta'] and cache['sha'] == digest(EVIDENCE)
    assert meta['checkpoint'] == digest(CKPT) == read(ROOT/'verification.json')['fit']['sha256']
    assert meta['manifest'] == digest(ROOT/'samples.json') == MANIFEST
    assert all(read(V4/file)['manifest'] == MANIFEST for file in ('automatic.json','protected.json','results.json'))
    assert meta['frames'] == 5000
    return dict(manifest=MANIFEST, checkpoint=meta['checkpoint'], evidence=cache['sha'],
                odometry=digest(WORK/'steps.npy'), raw=[digest(WORK/f'raw-{c:02d}.json.gz') for c in range(50)])


def check():
    inputs = provenance()
    inventory = read(ARCH/'inventory.json')
    assert digest(ARCH/'inventory.json') == read(ROOT/'info.json')['inventory']
    locked = read(Path('/locks.json'))
    assert locked['map_sha256'] == inventory['map_sha256'] and len(locked['sites']) == 6
    routes = {v['directory']:v for v in inventory['routes']}
    excluded = {v['path_id'] for v in inventory['pixel_validation']}
    samples = read(ROOT/'samples.json')
    assert len(samples) == len({(s['route'],s['frame']) for s in samples}) == 5000
    assert len({s['path_id'] for s in samples}) == 50
    steps = np.load(WORK/'steps.npy')
    assert steps.shape == (5000,4) and np.isfinite(steps).all()
    motion = arr('motion')
    distances, gaps = [], []
    for start in range(0,5000,100):
        clip = samples[start:start+100]
        route = routes[clip[0]['folder']]
        folder = Path(route['directory'])
        assert folder.parent == Path('/out/captures/train') and route['masks']
        assert route['route'] not in locked['sites'] and route['path_id'] not in excluded
        distances.append(route['min_distance_m'])
        rows,_ = read_rows(folder, route['samples_sha256'], True)  # re-integrates speed and IMU
        first = next(k for k,r in enumerate(rows) if r['frame'] == clip[0]['frame'])
        for j,s in enumerate(clip):
            i = start+j
            assert s['path_id'] == route['path_id'] and s['folder'] == str(folder)
            now = rows[first+j]
            assert now['frame'] == s['frame'] and now['files'] == s['files']
            prev = s['previous']
            assert start <= prev <= i and (j == 0 or prev < i)
            gaps.append(i-prev)
            np.testing.assert_allclose(motion[i], relative_pose(rows[first+prev-start],now), atol=1.e-5)
            old = rows[first+max(j-1,0)]
            dt = now['sim_time_s']-old['sim_time_s']
            assert abs(dt-(.1 if j else 0.)) < .001
            np.testing.assert_allclose(steps[i], [dt,*relative_pose(old,now)], atol=1.e-6)
    assert min(distances) >= 68
    evidence = np.load(EVIDENCE,mmap_mode='r')
    assert evidence.shape == (5000,5,64,64)
    for chunk in np.split(evidence,50):
        assert np.isfinite(chunk).all() and chunk.min() >= 0 and chunk.max() <= 1
    summary = dict(frames=len(samples), clips=50, pairs=4950, locked=sorted(locked['sites']),
                   min_distance_m=min(distances), sensor_lags=np.bincount(gaps).tolist())
    atomic_json(OUT/'check.json',dict(inputs=inputs, **summary))
    print(summary)


class Inputs:
    def __init__(self):
        self.steps = np.load(WORK/'steps.npy',mmap_mode='r')
        self.field = np.load(EVIDENCE,mmap_mode='r')
        self.cuts = read(WORK/'observations.json')['cuts']

    def clip(self,c):
        rows = load_clip(c)
        assert len(rows) == 100
        for j,(_,graph) in enumerate(rows):
            i = 100*c+j
            yield i, self.steps[i], self.field[i].astype('f4'), graph


class Targets:
    def __init__(self):
        self.geometry, self.links, self.count = map(arr,('lane_geometry','lane_links','lane_count'))

    def __call__(self,i):
        n = int(self.count[i])
        geom = torch.from_numpy(self.geometry[i,:n].astype('f4'))
        known, edges = torch.from_numpy(self.links[i,:,:n,:n].copy())
        return dict(center=geom[:,0], left=geom[:,1], right=geom[:,2],
                    known=known, edges=edges, junction=torch.zeros(n,dtype=torch.bool))
