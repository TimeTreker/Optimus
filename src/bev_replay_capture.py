"""Record synchronized camera views while the CARLA policy owns the simulation clock."""

from concurrent.futures import ThreadPoolExecutor
from threading import Condition

import numpy as np
from PIL import Image

from bev_preview import write_json


class ReplayCapture:
    def __init__(self, directory):
        self.directory = directory / 'camera'
        self.directory.mkdir()
        self.condition = Condition()
        self.chase_frames = {}
        self.last_frame = -1
        self.jobs = []
        self.writer = ThreadPoolExecutor(max_workers=2)

    def chase(self, measurement):
        with self.condition:
            self.chase_frames[measurement.frame] = measurement
            while len(self.chase_frames) > 24:
                self.chase_frames.pop(next(iter(self.chase_frames)))
            self.condition.notify_all()

    def record(self, front, *, force=False):
        if front is None or front.frame <= self.last_frame or (not force and front.frame - self.last_frame < 4):
            return
        with self.condition:
            self.condition.wait_for(lambda: front.frame in self.chase_frames, timeout=.025)
            chase = self.chase_frames.pop(front.frame, None)
        self.jobs.append(self.writer.submit(self.write, front, chase))
        self.last_frame = front.frame

    def write(self, front, chase):
        files = {}
        for channel, measurement in (('front', front), ('chase', chase)):
            if measurement is None:
                continue
            bgra = np.frombuffer(measurement.raw_data, dtype=np.uint8).reshape(measurement.height, measurement.width, 4)
            filename = f'{front.frame:08d}-{channel}.jpg'
            Image.fromarray(np.ascontiguousarray(bgra[:, :, 2::-1])).save(self.directory / filename, quality=87)
            files[channel] = f'camera/{filename}'
        return {'frame': front.frame, 'files': files}

    def close(self):
        self.writer.shutdown(wait=True)
        write_json(self.directory.parent / 'camera-frames.json', [job.result() for job in self.jobs])
