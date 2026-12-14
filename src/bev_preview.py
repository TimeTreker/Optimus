"""Publish display frames without blocking the TemporalBEV control loop."""

import json
from threading import Condition, Thread

import numpy as np
from PIL import Image

from bev_topology import decode_topology
from local_topology import reconstruct


def write_json(path, values):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, allow_nan=False, separators=(',', ':')))
    temporary.replace(path)


class Preview:
    def __init__(self, directory):
        self.directory = directory
        self.condition = Condition()
        self.pending = {}
        self.pending_diagnostics = None
        self.closed = False
        self.worker = Thread(target=self.write_frames, daemon=True)
        self.worker.start()

    def frame(self, name, measurement):
        with self.condition:
            self.pending[name] = measurement
            self.condition.notify()

    def status(self, **values):
        write_json(self.directory / 'status.json', values)

    def diagnostics(self, **values):
        with self.condition:
            self.pending_diagnostics = values
            self.condition.notify()

    def write_frames(self):
        example_edges = 0
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending or self.pending_diagnostics)
                if self.closed and not self.pending and self.pending_diagnostics is None:
                    return
                frames, self.pending = self.pending, {}
                telemetry, self.pending_diagnostics = self.pending_diagnostics, None
            for name, measurement in frames.items():
                bgra = np.frombuffer(measurement.raw_data, dtype=np.uint8).reshape(
                    measurement.height, measurement.width, 4)
                rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
                path = self.directory / f'{name}.jpg'
                temporary = path.with_suffix('.tmp')
                Image.fromarray(rgb).save(temporary, format='JPEG', quality=86)
                temporary.replace(path)
            if telemetry is not None:
                bev = telemetry['bev']
                grid = telemetry.pop('lidar')
                bev['lidar'] = np.rint(np.clip(grid / 1.2, 0, 1) * 255).astype(np.uint8).ravel().tolist()
                probability = telemetry.pop('topology_probability')
                config = telemetry.pop('topology_config')
                if probability is not None:
                    bev['topology'] = decode_topology(probability, config['thresholds'], bev['x_m'], bev['y_m'])
                    bev['topology']['epoch'] = config['epoch']
                bev['local'] = reconstruct(telemetry.pop('local_cloud'), telemetry.pop('lidar_xyz_m'),
                                           bev['x_m'], bev['y_m'])
                write_json(self.directory / 'diagnostics.json', telemetry)
                edges = len(bev.get('topology', bev['local'])['edges'])
                if 30 <= telemetry['traveled_m'] <= 65 and edges > example_edges:
                    example_edges = edges
                    write_json(self.directory / 'map-example.json', telemetry)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.worker.join(timeout=2)
