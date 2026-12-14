"""Offline supervision for Town15 traffic markings and landmark locations."""

import math

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import Point, Polygon, box

from bev_policy import X_RANGE, Y_RANGE
from bev_vector_targets import GeometryIndex, OpenDriveVectors, parts, polygon_points
from project_road_camera import recorded_planar_pose
from traffic_vectors import SHAPES, vector_record


PAVEMENT_CLASSES = {
    'Stencil_Arrow': 'direction_arrow', 'Stencil_GiveWay': 'yield_marking',
    'Stencil_STOP': 'stop_marking', 'Stencil_SpeedLimit': 'speed_marking',
}


class TrafficTargets:
    def __init__(self, context):
        self.road = OpenDriveVectors(context, (X_RANGE, Y_RANGE))
        records = []
        for item in context.objects:
            kind = item['kind']
            world = item['world']
            if kind == 'pavement_marking':
                kind = next((category for name, category in PAVEMENT_CLASSES.items()
                             if item['source_name'].startswith(name)), None)
            if kind == 'traffic_sign':
                location = np.array(item['anchor_world'] if world is None else world.mean(0))
                records.append((Point(location[:2]), location[2], location[2], kind, None))
            elif kind in PAVEMENT_CLASSES.values() or kind == 'parking_space':
                footprint = Polygon(world[:, :2]).buffer(0)
                if not footprint.is_empty:
                    records.append((footprint, world[:, 2].min(), world[:, 2].max(), kind, None))
        for item in context.signals:
            if item['kind'] in {'traffic_sign', 'traffic_light'}:
                x, y, z = item['world']
                height = np.clip(item['width_m'] or 0, 0, 1.5)
                records.append((Point(x, y), z - height, z + height, item['kind'], None))
        self.traffic = GeometryIndex(records)

    def features(self, rows, index, core=None):
        pose = rows[index].get('label_pose')
        (x, y, z), yaw = (pose['xyz_m'], pose['yaw_rad']) if pose else recorded_planar_pose(self.road.map, rows, index)
        c, s = math.cos(yaw), math.sin(yaw)
        matrix = [c, s, -s, c, -c * x - s * y, s * x - c * y]
        radius = self.road.radius
        query = box(x - radius, y - radius, x + radius, y + radius)
        if core is None:
            core = self.road.features(rows, index)
        features = [(kind, points) for kind, _, points in core if kind in ('stop_line', 'crosswalk')]
        for shape, kind, _ in self.traffic.nearby(query, z):
            local = affine_transform(shape, matrix).intersection(self.road.window)
            if local.is_empty:
                continue
            if SHAPES[kind] == 1:
                points = np.asarray(local.coords, dtype=np.float32)
                if not any(other == kind and np.linalg.norm(points - existing) < .65
                           for other, existing in features):
                    features.append((kind, points))
            else:
                for polygon in parts(local, 'Polygon'):
                    if polygon.area >= .4:
                        features.append((kind, polygon_points(polygon, SHAPES[kind])))
        return features

    def supplemental_records(self, rows, index, core):
        return [vector_record(kind, np.round(points, 3).tolist()) for kind, points in self.features(rows, index, core)
                if kind not in ('stop_line', 'crosswalk')]
