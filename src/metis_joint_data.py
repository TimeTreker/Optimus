"""Raw, time-ordered Town15 inputs. Features and supervision have disjoint interfaces."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from bev_policy import CAMERAS, lidar_grid, relative_pose
from metis_map import raster
from metis_horizon import SLOTS
from native_raster import Raster
from prepare_fusion5k import RIG, MANIFEST, read
from prepare_metis_horizon import jobs, CACHE, ROOT
from sd_local_map import NavigationRoads
from town15_scene_targets import fine_returns, sensor_motion, outside_vehicle
from train_metis_head_b import source

KINDS = tuple(MANIFEST['classes'])
TOTAL = 444877
SCENE = ('state', 'road', 'topology', 'future', 'divider', 'paint_cells', 'paint_points', 'supported')
TARGETS = ('lane_geometry', 'lane_links', 'lane_count', 'cells', 'points', 'styles')


@lru_cache(None)
def table(name, key):
    if name == 'expert' and key in (*SCENE, 'index'):
        return np.load('/out/labels-v2/'+key+'.npy', mmap_mode='r')
    return source(name)(key)


@lru_cache(None)
def reverse():
    idx = table('expert', 'index')
    inv = np.full(len(table('expert', 'frame')), -1, np.int64)
    inv[idx] = np.arange(len(idx))
    return inv


def splits():
    train = jobs('prepare')
    dev = [e for e in jobs('sample') if e['name'] == 'dev']
    audit = read(ROOT/'prepare.json')
    assert [e['tag'] for e in train] == audit['tags'] and audit['locked'] == 6
    assert len(set(e['sha'] for e in train+dev)) == len(train)+len(dev)
    for group, expected in ((train, TOTAL), (dev, 9598)):
        assert sum(e['end']-e['begin'] for e in group) == expected
    return train, dev


class Sensors:
    def __init__(self):
        cv2.setNumThreads(1)
        self.native = Raster(RIG, 256)
        self.nav = NavigationRoads(Path('/maps/Town15-navigation.osm'))

    def raw(self, folder, row):
        images = np.stack([cv2.imread(str(folder/row['files'][k])) for k in CAMERAS])
        cloud = np.load(folder/row['files']['lidar'], allow_pickle=False)
        return self.features(images, cloud)

    def features(self, images, cloud):
        assert cloud.ndim == 2 and cloud.shape[1] == 4 and len(cloud) >= 300 and np.isfinite(cloud).all()
        native = self.native(images, outside_vehicle(cloud))
        return (images[..., ::-1].transpose(0, 3, 1, 2), lidar_grid(cloud, RIG['lidar']['mount']),
                native, fine_returns(cloud, RIG['lidar']))

    def prior(self, row):
        g = row['gnss']
        roads = self.nav.local(g['latitude'], g['longitude'], row['imu']['compass_rad'])
        return raster([dict(v, trust=.25) for v in roads], roads=True)


class Clip:
    def __init__(self, e, sensors, *, inputs_only=False):
        self.inputs_only = inputs_only
        self.e, self.sensors = e, sensors
        self.folder, self.name = Path(e['folder']), e['name']
        self.start = e['begin']
        raw = (self.folder/'samples.jsonl').read_bytes()
        assert sha256(raw).hexdigest() == e['sha']
        rows = [json.loads(line) for line in raw.splitlines()]
        sensor_motion(rows)  # rebuild from wheel speed and gyroscope, including expert records
        self.rows = [{k: r[k] for k in ('frame', 'files', 'sim_time_s', 'gnss', 'imu', 'odom')} for r in rows]
        self.size = len(rows)
        assert self.size == e['end']-self.start
        ids = np.arange(self.start, e['end'])
        assert np.array_equal(table(self.name, 'frame')[ids], [r['frame'] for r in rows])
        self.prev = table(self.name, 'previous')[ids] - self.start
        assert ((self.prev >= 0) & (self.prev <= np.arange(self.size))).all()
        with np.load(CACHE/(e['tag']+'.npz')) as shard:
            assert shard['sha'].item() == e['sha']
            self.grid = shard['grid']
            assert len(self.grid) == self.size
            if not self.inputs_only and self.name != 'dev':
                self.keys, self.labels = shard['keys'], shard['labels']
        self.recent = {}

    def read_frames(self, frames):
        return {i: self.recent[i] if i in self.recent else self.sensors.raw(self.folder, self.rows[i])
                for i in frames}

    def batch(self, start, end, device):
        cur = np.arange(start, end)
        pair = np.stack((self.prev[cur], cur), 1)
        frames, inv = np.unique(pair, return_inverse=True)
        self.recent = self.read_frames(frames)
        rgb, lidar, native, returns = [np.stack(a) for a in zip(*self.recent.values())]
        motion = np.stack([relative_pose(self.rows[p], self.rows[i]) for p, i in pair])
        step = np.stack([relative_pose(self.rows[max(0, i-1)], self.rows[i]) for i in cur])
        sd = np.stack([self.sensors.prior(self.rows[i]) for i in cur])
        inputs = dict(rgb=rgb, lidar=lidar, native=native, returns=returns, wide=self.grid[frames],
                      back=inv.reshape(-1, 2), motion=motion, step=step, sd=sd)
        if self.inputs_only:
            return {k: torch.from_numpy(v).to(device) for k, v in inputs.items()}
        ids = cur+self.start
        select = reverse()[ids] if self.name == 'expert' else ids
        assert (select >= 0).all()
        target = {k: table(self.name, k)[ids] for k in TARGETS}
        target.update({k: table(self.name, k)[select] for k in SCENE})
        assert target.pop('supported').all()
        stop = KINDS.index('stop_line')
        target['cells'][:, stop] = target.pop('paint_cells')
        target['points'][:, stop, :, :2] = target.pop('paint_points')
        if self.name != 'dev':
            take = (self.keys >= start*SLOTS) & (self.keys < end*SLOTS)
            target.update(keys=self.keys[take].astype('i8')-start*SLOTS, labels=self.labels[take])
        return tuple({k: torch.from_numpy(v).to(device) for k, v in data.items()} for data in (inputs, target))
