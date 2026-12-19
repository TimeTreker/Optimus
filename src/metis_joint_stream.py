"""Bounded host prefetch for the joint trainer. Keep temporal order and raw sensor precision."""
import io
import zipfile
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch

from metis_joint_data import Clip, CAMERAS

STREAMS = (*CAMERAS, 'lidar')
BLOCK = 48
BUDGET = 240 * 1024**3


class StreamClip(Clip):
    def __init__(self, e, sensors, pool, cache=None):
        super().__init__(e, sensors)
        self.pool = pool
        self.cache = cache
        self.blocks = {}
        self.count = dict(read=0, cached=0, packed=0)
        if self.cache:
            self.cache.mkdir(exist_ok=True)

    def paths(self, start):
        return [self.folder/r['files'][key] for key in STREAMS for r in self.rows[start:start+BLOCK]]

    def fetch(self, start):
        # Packs only original JPEG and NPY bytes. Use the immutable source manifest as cache identity.
        n = min(BLOCK, self.size-start)
        file = self.cache/(self.e['sha']+'-'+str(start)+'.npz') if self.cache else None
        if file and file.is_file():
            try:
                with np.load(file, allow_pickle=False) as packed:
                    bounds, buf = packed['bounds'], packed['data']
                    if (bounds.shape != (n*len(STREAMS)+1,) or bounds[0] != 0 or
                            bounds[-1] != len(buf) or not (np.diff(bounds) > 0).all()):
                        raise ValueError('Invalid sensor pack')
                    view = memoryview(buf)
                    self.count['cached'] += n
                    return [view[i:j] for i, j in zip(bounds, bounds[1:])]
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                pass  # reread immutable source; the archive CRC is checked by numpy
        paths = self.paths(start)
        for path in paths:
            with path.open('rb') as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
        data = [path.read_bytes() for path in paths]
        self.count['read'] += n
        if file and shutil.disk_usage(self.cache).free > BUDGET:
            tmp = file.with_suffix('.'+str(os.getpid())+'.part')
            try:
                with tmp.open('wb') as f:
                    np.savez(f, bounds=np.cumsum([0]+list(map(len, data))),
                             data=np.frombuffer(b''.join(data), dtype='u1'))
                tmp.replace(file)
                self.count['packed'] += n
            except OSError as exc:
                print('sensor pack skipped', exc, flush=True)
                tmp.unlink(missing_ok=True)
        return data

    def decode(self, blobs):
        views = [cv2.imdecode(np.frombuffer(v, 'u1'), cv2.IMREAD_COLOR) for v in blobs[:-1]]
        cloud = np.load(io.BytesIO(blobs[-1]), allow_pickle=False)
        bgr = np.stack(views)
        _, lidar, native, returns = self.sensors.features(bgr, cloud)
        # Preserve the reference channels-last storage as well as CHW indexing. Changing the
        # strides selects different BF16 kernels and changes geometry even for identical pixels.
        pixels = cv2.cvtColor(bgr.reshape(-1, bgr.shape[2], 3), cv2.COLOR_BGR2RGB)
        return pixels.reshape(bgr.shape).transpose(0, 3, 1, 2), lidar, native, returns

    def read_frames(self, frames):
        raw = {}
        for i in frames:
            if i in self.recent:
                continue
            block, index = divmod(int(i), BLOCK)
            start = block*BLOCK
            if start not in self.blocks:
                self.blocks[start] = self.fetch(start)
            data = self.blocks[start]
            raw[i] = data[index::min(BLOCK, self.size-start)]
        self.blocks = {k: v for k, v in self.blocks.items() if k+BLOCK > frames[-1]}
        jobs = {i: self.pool.submit(self.decode, data) for i, data in raw.items()}
        return {i: self.recent[i] if i in self.recent else jobs[i].result() for i in frames}


def stage(batch, pinned):
    if not pinned:
        return batch
    return tuple({k: v.pin_memory() for k,v in part.items()} for part in batch)


def transfer(batch, device):
    return tuple({k: v.to(device, non_blocking=True) for k,v in part.items()} for part in batch)


class Prefetch:
    """One ordered producer owns all history access. Workers only decode independent files."""
    def __init__(self, sensors, device, cache, workers=5, depth=8):
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix='sensors')
        self.producer = ThreadPoolExecutor(1, thread_name_prefix='batch')
        self.sensors, self.device, self.cache = sensors, device, cache
        self.depth = depth

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.producer.shutdown(wait=True, cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)

    def batches(self, clip, start, finish, size):
        for begin in range(start, finish, size):
            yield clip, begin, min(begin+size, finish)

    def sequence(self, entries, size, offset=0):
        for i, entry in enumerate(entries):
            clip = StreamClip(entry, self.sensors, self.pool, self.cache)
            yield from self.batches(clip, 0 if i else offset, clip.size, size)

    def prepare(self, iterator):
        item = next(iterator, None)
        if item is None:
            return None
        clip, start, end = item
        batch = stage(clip.batch(start, end, 'cpu'), self.device == 'cuda')
        return clip, start, end, batch

    def read(self, iterator):
        queue = deque(self.producer.submit(self.prepare, iterator) for _ in range(self.depth))
        while queue:
            job = queue.popleft()
            start_wait = time.perf_counter()
            result = job.result()
            if result is None:
                break
            clip, start, end, batch = result
            wait = time.perf_counter()-start_wait
            queue.append(self.producer.submit(self.prepare, iterator))
            x, y = transfer(batch, self.device)
            yield clip, start, end, x, y, wait
