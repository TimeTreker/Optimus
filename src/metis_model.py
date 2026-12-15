"""Opt-in METIS mapping forward. No trajectory, action, route or controller dependency."""
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from metis_sensors import sensor_features
from metis_map import MetisMap


class MapFusion(nn.Module):
    """Separate region gates for E, H and SD. Zero initialization preserves the frozen model."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Conv2d(15, 24, 3, padding=1, groups=3, bias=False)
        self.gates = nn.Conv2d(48 + 24, 3, 1)
        self.project = nn.Conv2d(24, 48, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, shared, maps):
        x = F.silu(self.encode(maps.flatten(1, 2)))
        gates = self.gates(torch.cat((shared, x), 1)).sigmoid()
        context = x * gates.repeat_interleave(8, dim=1)
        return shared + .25 * self.project(context).tanh()


class MetisMapping(nn.Module):
    """Explicit state per stream. Raw current evidence and feature history are separate."""
    def __init__(self, scene, fusion):
        super().__init__()
        self.scene = scene.requires_grad_(False).eval()
        self.fusion = fusion

    def forward(self, shared, detail, returns, layers):
        features = self.fusion(shared, layers)
        scene = self.scene.decode(features, detail, returns)
        # Continuous features stay available. Discrete association is a detached readout.
        return dict(features=features, detail=detail, **scene)

    @torch.no_grad()
    def step(self, memory, frame, rgb, lidar, motion, returns, *, calibration=None, roads=(), occluded=None):
        if self.training or len(rgb) != 1 or rgb.shape[1] != 2:
            raise ValueError('eval() with one pair per stream required')
        enc = self.scene.encoder
        if calibration is not None:
            calibration = enc.camera_parameter_frames(calibration, 1, 2)
        spatial, fine, _ = enc.encode_spatial_bev(rgb.flatten(0, 1), lidar.flatten(0, 1),
                                                 return_detail=True, camera_calibration=calibration)
        return self.from_spatial(memory, frame, spatial, fine, motion, returns, roads, occluded)

    @torch.no_grad()
    def from_spatial(self, memory, frame, spatial, fine, motion, returns, roads, occluded):
        shared, detail, independent, surface = sensor_features(
            self.scene, spatial[None], fine[None], motion, returns)
        decoder = self.scene.traffic.graph
        direct = decoder.decode(independent['traffic']['lanes'])
        read = memory.read(frame, direct, surface[0].cpu().numpy(), roads, occluded)
        layers = torch.as_tensor(read.layers[None], device=shared.device, dtype=shared.dtype)
        result = self.forward(shared, detail, returns, layers)
        prediction = decoder.decode(result['traffic']['lanes'])
        snapshot = memory.publish(read, prediction, scene=dict(result))
        result.update(snapshot=snapshot, map_inputs=layers, road_prior=read.roads,
                      sensor_view=snapshot.sensor_view)
        return result


def integrate(steps):
    """Compose previous-ego increments into the coordinate frame of the first image."""
    x = y = yaw = 0.
    for _, dx, dy, angle in steps:
        c, s = np.cos(yaw), np.sin(yaw)
        x += dx*c - dy*s
        y += dx*s + dy*c
        yaw += angle
    return x, y, yaw


class MetisStream:
    """Single-observation runtime. Cache unconditioned spatial features only."""
    def __init__(self, model, locator, **switches):
        self.model = model.eval()
        self.locator = locator
        self.memory = MetisMap(**switches)
        self.past = deque(maxlen=4)
        self.calibration_id = None

    def reset(self):
        self.past.clear()
        self.memory.reset()
        self.locator.reset()

    @torch.no_grad()
    def step(self, frame, pose, rgb, lidar, returns, *, calibration, calibration_id,
             quality=1., occluded=None):
        """Use one [1,4,3,H,W] RGB frame, its LiDAR and returns, or three None values."""
        last = self.memory.latest
        if last and last.frame.stream == frame.stream and (
                frame.seq <= last.frame.seq or frame.stamp <= last.frame.stamp):
            raise ValueError('duplicate or late frame')
        if last:
            dt, dx, dy, yaw = frame.step
            if (frame.stream != last.frame.stream or self.calibration_id != calibration_id
                    or not np.isfinite(frame.step).all() or not 0 < dt <= .35
                    or np.hypot(dx, dy) > 4 or abs(yaw) > .6
                    or abs(frame.stamp-last.frame.stamp-dt) > .02):
                self.reset()
        self.calibration_id = calibration_id
        missing = (rgb is None, lidar is None, returns is None)
        if any(missing) and not all(missing):
            raise ValueError('missing modalities: use an explicit outage')
        if not all(missing):
            if len(rgb) != 1 or rgb.ndim != 5 or rgb.size(1) != 4 or len(lidar) != 1 or len(returns) != 1:
                raise ValueError('one synchronized observation required')
            enc = self.model.scene.encoder
            rig = enc.camera_parameter_frames(calibration, 1, 1) if calibration is not None else None
            spatial, fine, _ = enc.encode_spatial_bev(rgb, lidar, return_detail=True, camera_calibration=rig)
        frame, roads = self.locator.predict(frame, pose, quality)
        if all(missing):
            self.past.clear()
            snap = self.memory.coast(frame, roads)
        else:
            candidates = [*self.past, (frame, spatial, fine)]
            # Never cross a missing interval. Under jitter choose the nearest available past time.
            k = min(range(len(candidates)), key=lambda j: abs(frame.stamp-candidates[j][0].stamp-.4))
            _, previous, detail = candidates[k]
            motion = integrate(x[0].step for x in candidates[k+1:])
            result = self.model.from_spatial(self.memory, frame, torch.cat([previous, spatial]),
                                             torch.cat([detail, fine]), spatial.new_tensor([motion]),
                                             returns, roads, occluded)
            snap = result['snapshot']
            self.past.append(candidates[-1])
        # The caller may submit snap to locator.correct after publication. Only later crops see it.
        return snap
