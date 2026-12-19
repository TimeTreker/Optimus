"""On-demand causal METIS replay. Only the derived inference cache is writable."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from threading import Event, Lock
import time
import traceback

import numpy as np
import torch

from bev_policy import X_RANGE, Y_RANGE
from bev_topology import decode_topology
from export_joint_projection import ground, mount_matrix
from metis_joint import Joint
from metis_joint_data import Clip, RIG, Sensors, splits
from town15_fit_cache import atomic_json
from town15_scene_targets import outside_vehicle
from train_metis_joint import prediction_frames

ROOT = Path('/inference')
WEIGHTS = Path('/joint/latest.pt')
REVISION = 'joint-replay-v2'
MOUNT = mount_matrix(RIG['lidar'])


def identity(entry, stat):
    # latest.pt is published by atomic rename. An open fd remains bound to one generation.
    key = (REVISION, entry['tag'], entry['sha'], stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return hashlib.sha256(repr(key).encode()).hexdigest()[:32]


def load_checkpoint(f):
    checkpoint = torch.load(f, map_location='cpu', weights_only=True)
    step = int(checkpoint['state']['steps'])
    checkpoint_arm=checkpoint['state'].get('arm')
    keep_context=checkpoint_arm=='context'
    model = checkpoint.pop('model')
    del checkpoint  # discard optimizer and training-clip recurrence
    gated = any(k.startswith('detail_fusion.') for k in model)
    mode = 'protected' if 'detail_fusion.gain' in model else gated
    if any(k.startswith('query_refine.') for k in model):
        mode='query'
    if any(k.startswith('camera_map.') for k in model):
        mode='guarded' if checkpoint_arm=='guarded' else ('context' if keep_context else 'camera')
    if checkpoint_arm=='e7-full':
        from acs_async import AsyncACS
        net = AsyncACS()
    elif checkpoint_arm=='e6-full':
        from acs_bev import ACS
        net = ACS(ssl=True)
    else:
        net = Joint(gated=mode)
    net.load_state_dict(model, strict=True)
    net.requires_grad_(False).eval()
    return net, step


def terrain(clip, i):
    row = clip.rows[i]
    raw = outside_vehicle(np.load(clip.folder/row['files']['lidar'], allow_pickle=False))
    xyz = raw[:, :3]@MOUNT[:3, :3].T + MOUNT[:3, 3]
    try:
        heights, plane, _ = ground(xyz)
    except (ValueError, IndexError, np.linalg.LinAlgError):
        # The fallback only affects the display, never the model.
        return dict(points=len(xyz), approximate=True)
    return dict(points=len(xyz), plane=plane.tolist(), mm=np.rint(heights*1000).astype(int).tolist())


@torch.no_grad()
def predict(net, clip, begin, end, memory):
    if hasattr(net,'source_map'):
        from acs_bev import inputs
        from acs_full_stream import timestamps, boundaries
        if not hasattr(clip,'reset'):
            clip.reset = boundaries(timestamps(clip.rows))
            for i in clip.reset:
                clip.prev[i:] = np.maximum(clip.prev[i:],i)
        for i in clip.reset:
            if begin<i<end:
                left,_ = predict(net,clip,begin,i,memory)
                right,state = predict(net,clip,i,end,None)
                return left+right,state
        if begin in clip.reset:
            memory = None
        x = inputs(clip.batch(begin,end,'cpu'),clip,begin,end)
        if getattr(net,'arm',None)=='e7-full':
            from acs_replay import bind
            x['plan']=bind(clip,begin,end,x,'async')
    else:
        x = clip.batch(begin, end, 'cpu')
    out = net(x, memory)
    decoder = net.scene.traffic.graph
    graphs = [{k: v.float().cpu() for k, v in out[branch]['traffic']['lanes'].items() if k != 'tokens'}
              for branch in ('direct', 'fused')]
    records = [[decoder.decode(g, i) for g in graphs] for i in range(end-begin)]
    frames = prediction_frames(net, clip, begin, out, x, records)
    traffic = out['direct']['traffic']
    topology = traffic['topology'].float().sigmoid().cpu().numpy()
    markings = traffic['markings']
    for j, frame in enumerate(frames):
        i = begin+j
        frame.update(index=i, time=clip.rows[i]['sim_time_s'], terrain=terrain(clip, i))
        for item, lane in zip(frame['lanes']['lanes'], records[j][0]['lanes'], strict=True):
            for side in ('left','right'):
                item[side] = np.round(lane[side], 2).tolist()
        topo = decode_topology(topology[j], (.35,.35,.4), X_RANGE, Y_RANGE)
        frame['raster'] = dict(size=topo['size'], nodes=topo['nodes_xy_confidence'],
                               edges=topo['edges'], roads=np.flatnonzero(topology[j,0]>=.35).tolist())
        if markings is not None:
            mark = markings[j].detach().float().cpu().numpy()
            frame['marking'] = dict(shape=list(mark.shape[1:]), masks=[np.flatnonzero(v>=0).tolist() for v in mark])
    return frames, out['memory'].detach()


def frame_path(key, index):
    return ROOT/key/f'{index:06d}.json.gz'


class Runner:
    """One bounded CPU job at a time. Readers only see fully committed batches."""
    def __init__(self, entries):
        self.entries = entries
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='clip-replay')
        self.lock = Lock()
        self.active = None
        self.stop = Event()

    def status(self, key):
        if not re.fullmatch('[a-f0-9]{32}', key):
            raise KeyError(key)
        file = ROOT/key/'status.json'
        if not file.is_file():
            raise KeyError(key)
        data = json.loads(file.read_text())
        e = self.entries[data['tag']]
        if data['sha'] != e['sha'] or data['id'] != key:
            raise KeyError(key)
        if data['phase'] in ('loading','running') and key != self.active:
            data['phase'] = 'interrupted'
        data['latest'] = WEIGHTS.is_file() and key == identity(e, WEIGHTS.stat())
        return data

    def lookup(self, tag):
        e = self.entries[tag]
        pointer = ROOT/(tag+'.json')
        current = identity(e, WEIGHTS.stat()) if WEIGHTS.is_file() else None
        saved = self.status(json.loads(pointer.read_text())['id']) if pointer.is_file() else None
        return dict(run=saved, active=self.active, latest=current)

    def start(self, tag):
        entry = self.entries[tag]
        with self.lock:
            snap = WEIGHTS.open('rb')
            try:
                key = identity(entry, os.fstat(snap.fileno()))
                dest = ROOT/key
                if (dest/'status.json').exists():
                    old = self.status(key)
                    if old['phase'] == 'done' or self.active == key:
                        return old
                if self.active:
                    return dict(busy=self.status(self.active))
                dest.mkdir(exist_ok=True)
                job = dict(id=key, tag=tag, sha=entry['sha'], phase='loading', device='cpu',
                           total=entry['end']-entry['begin'], ready=0, step=None, started=time.time())
                atomic_json(dest/'status.json', job)
                atomic_json(ROOT/(tag+'.json'), dict(id=key))
                self.stop.clear()
                self.active = key
                self.pool.submit(self.work, entry, snap, job)
                snap = None
                return self.status(key)
            finally:
                if snap:
                    snap.close()

    def cancel(self, key):
        with self.lock:
            if key == self.active:
                self.stop.set()
            return self.status(key)

    def work(self, entry, snap, job):
        key = job['id']
        def update(phase):
            job.update(phase=phase, elapsed=round(time.time()-job['started'], 3))
            atomic_json(ROOT/key/'status.json', job)

        try:
            with snap:
                net, job['step'] = load_checkpoint(snap)
            clip = Clip(entry, Sensors(), inputs_only=True)
            memory = None
            update('running')
            for start in range(0, clip.size, 8):
                if self.stop.is_set():
                    update('cancelled')
                    return
                if shutil.disk_usage(ROOT).free < 2*1024**3:
                    raise OSError('insufficient cache space')
                end = min(start+8, clip.size)
                frames, memory = predict(net, clip, start, end, memory)
                assert len(frames) == end-start
                for i, frame in enumerate(frames, start):
                    assert frame['frame'] == clip.rows[i]['frame']
                    frame.update(run=key, step=job['step'])
                    path = frame_path(key, i)
                    tmp = path.with_suffix('.part')
                    data = json.dumps(frame, separators=(',', ':'), allow_nan=False).encode()
                    tmp.write_bytes(gzip.compress(data, compresslevel=2))
                    tmp.replace(path)
                job['ready'] = end
                update('done' if end == clip.size else 'running')
            print('completed', job, flush=True)
        except Exception as exc:
            traceback.print_exc()
            job['error'] = type(exc).__name__
            update('error')
        finally:
            with self.lock:
                self.active = None


def smoke(entries):
    with WEIGHTS.open('rb') as snap:
        net, step = load_checkpoint(snap)
    sensors = Sensors()
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    for tag in ('scale-0','expert-4'):
        clip = Clip(entries[tag], sensors, inputs_only=True)
        assert not hasattr(clip, 'labels') and not hasattr(clip, 'keys')
        memory = None
        for i in (0, 4):
            frames, memory = predict(net, clip, i, i+4, memory)
            assert [r['frame'] for r in frames] == [r['frame'] for r in clip.rows[i:i+4]]
            assert all('scores' not in r and 'occupancy' in r and 'fused' in r for r in frames)
            assert all(r['terrain']['points']>0 for r in frames)
            json.dumps(frames, allow_nan=False)
            print(step, tag, i, len(frames), len(frames[0]['fused']['lanes']), len(frames[0]['history']))


if __name__ == '__main__':
    torch.set_num_threads(7)
    entries = {e['tag']: e for group in splits() for e in group}
    if sys.argv[1] == 'infercheck':
        smoke(entries)
    elif sys.argv[1] == 'inferdemo':
        runner = Runner(entries)
        result = runner.start(sys.argv[2])
        runner.pool.shutdown()
        print(runner.status(result['id']))
        assert runner.status(result['id'])['phase'] == 'done'
