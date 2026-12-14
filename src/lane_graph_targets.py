"""Create cropped directed lane graphs from Town15 OpenDRIVE supervision."""

import math
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point, box
import torch

from bev_policy import X_RANGE, Y_RANGE
from bev_vector_targets import parts
from export_road_context import RoadContext, lane_key, physical_lane_segments


class LaneGraphTargets:
    def __init__(self, source: Path | RoadContext, points=12, coverage=None):
        context = source if isinstance(source, RoadContext) else RoadContext(source.read_text())
        self.map_sha256 = context.map_sha256
        self.points = points
        self.window = box(X_RANGE[0], Y_RANGE[0], X_RANGE[1], Y_RANGE[1])
        self.radius = math.hypot(max(map(abs, X_RANGE)), max(map(abs, Y_RANGE)))
        self.records = []
        self.links = {}
        for key,lane,native_start,native_end in physical_lane_segments(context,coverage):
            left, right = lane.left, lane.right
            center = (left + right) / 2.
            start, end = context.lane_endpoints[key]
            forward = start.transform.get_forward_vector()
            original = context.lanes[key]
            direction = (original.left[1] + original.right[1] - original.left[0] - original.right[0]) / 2.
            if direction @ np.array([forward.x, forward.y, forward.z]) < 0:
                center, left, right = center[::-1], left[::-1], right[::-1]
                native_start,native_end = native_end,native_start
                end = start
            world = LineString(center[:, :2])
            if world.length < .05:
                continue
            distances = np.r_[0., np.linalg.norm(np.diff(center[:, :2], axis=0), axis=1).cumsum()]
            self.records.append((key,world,center,left,right,distances,context.junctions[key[0]]>=0,native_start,native_end))
            direct = {lane_key(wp) for wp in end.next(.15)}
            if not direct - {key}:
                direct = {lane_key(wp) for wp in end.next(.5)}
            self.links[key] = (direct | context.successors.get(key, set())) - {key}
        self.tree = STRtree([world for _, world, *_ in self.records])

    def __call__(self, pose):
        x, y, z = pose['xyz_m']
        yaw = pose['yaw_rad']
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        origin = np.array([x, y])
        query = box(x - self.radius, y - self.radius, x + self.radius, y + self.radius)
        fragments = []
        for record in sorted(self.tree.query(query)):
            key, _, center, left, right, distances, junction, native_start, native_end = self.records[record]
            ego_center = (center[:, :2] - origin) @ rotation
            line = LineString(ego_center)
            for fragment in parts(line.intersection(self.window), 'LineString'):
                if fragment.length < .75:
                    continue
                start, end = sorted(line.project(Point(point)) for point in (fragment.coords[0], fragment.coords[-1]))
                if end - start < .75:
                    continue
                samples = np.linspace(start, end, self.points)
                if np.min(np.abs(np.interp(samples, distances, center[:, 2]) - z)) > 3.:
                    continue
                geometry = []
                for path in (center, left, right):
                    projected = (path[:, :2] - origin) @ rotation
                    sampled = np.stack([np.interp(samples, distances, axis) for axis in projected.T], axis=-1)
                    geometry.append(np.clip(sampled, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]]))
                fragments.append((key,native_start and start<=.1,native_end and end>=line.length-.1,junction,geometry))

        total = len(fragments)
        known, edges = np.zeros((total, total), bool), np.zeros((total, total), np.float32)
        for i, (source, _, tail, _, _) in enumerate(fragments):
            for j, (target, head, _, _, _) in enumerate(fragments):
                if i != j and tail and head and source != target:
                    known[i, j] = True
                    edges[i, j] = target in self.links[source]
        combined = np.asarray([frag[4] for frag in fragments], dtype=np.float32).reshape(total, 3, self.points, 2)
        target = {name: torch.from_numpy(combined[:, index]) for index, name in enumerate(('center', 'left', 'right'))}
        target.update(known=torch.from_numpy(known), edges=torch.from_numpy(edges),
                      junction=torch.tensor([frag[3] for frag in fragments], dtype=torch.bool))
        return target
