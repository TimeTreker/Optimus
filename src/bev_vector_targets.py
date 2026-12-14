"""Build metric vector supervision from the simulator's authored road geometry."""

import math

import numpy as np
from shapely import STRtree, union_all
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Polygon, box
from shapely.ops import substring

from export_road_context import marking_runs
from project_road_camera import recorded_planar_pose
from semantic_vectors import GRID, KINDS, OFFSET_M, POINT_COUNTS, SLOTS, STYLES, anchor_centers


def parts(geometry, kind):
    if geometry.is_empty:
        return
    if geometry.geom_type == kind:
        yield geometry
    elif hasattr(geometry, 'geoms'):
        for piece in geometry.geoms:
            yield from parts(piece, kind)


def line_points(line, count):
    return np.array([line.interpolate(distance, normalized=True).coords[0]
                     for distance in np.linspace(0, 1, count)], dtype=np.float32)


def polygon_points(polygon, count):
    outline = polygon.simplify(.08, preserve_topology=True)
    points = np.array(outline.exterior.coords[:-1])
    while len(points) > count:
        previous, following = np.roll(points, 1, 0), np.roll(points, -1, 0)
        a, b = points - previous, following - previous
        points = np.delete(points, abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).argmin(), axis=0)
    while len(points) < count:
        following = np.roll(points, -1, 0)
        longest = np.square(points - following).sum(1).argmax()
        points = np.insert(points, longest + 1, (points[longest] + following[longest]) / 2, axis=0)
    return points.astype(np.float32)


class GeometryIndex:
    def __init__(self, records):
        self.records = records
        self.tree = STRtree([shape for shape, *_ in records])

    def nearby(self, region, height):
        for index in sorted(self.tree.query(region)):
            shape, low, high, kind, style = self.records[index]
            if low - 3 <= height <= high + 3:
                yield shape, kind, style


class OpenDriveVectors:
    def __init__(self, context, bounds):
        self.map = context.map
        self.window = box(bounds[0][0], bounds[1][0], bounds[0][1], bounds[1][1])
        self.radius = math.hypot(*(max(map(abs, limit)) for limit in bounds)) + 1
        regions, markings = [], []
        for lane in context.lanes.values():
            world = np.concatenate((lane.left, lane.right[::-1]))
            polygon = Polygon(world[:, :2]).buffer(0)
            if not polygon.is_empty:
                # Close centimetre seams caused by sampling lane section endpoints.
                regions.append((polygon.buffer(.035, join_style=2), world[:, 2].min(), world[:, 2].max(),
                                'road_boundary', None))
            for points, styles in zip((lane.left, lane.right), lane.markings):
                for start, end, (style, _) in marking_runs(styles, 0, len(points)):
                    if style not in STYLES:
                        continue
                    run = points[start:end]
                    markings.append((LineString(run[:, :2]), run[:, 2].min(), run[:, 2].max(),
                                     'lane_marking', style))
        for obj in context.objects:
            kind, world = obj['kind'], obj['world']
            if kind not in {'stop_line', 'crosswalk'} or world is None:
                continue
            shape = Polygon(world[:, :2]).buffer(0) if kind == 'crosswalk' else LineString(world[:, :2])
            if not shape.is_empty:
                markings.append((shape, world[:, 2].min(), world[:, 2].max(), kind, None))
        self.regions, self.markings = GeometryIndex(regions), GeometryIndex(markings)

    def features(self, rows, index):
        pose = rows[index].get('label_pose')
        (x, y, z), yaw = (pose['xyz_m'], pose['yaw_rad']) if pose else recorded_planar_pose(self.map, rows, index)
        c, s = math.cos(yaw), math.sin(yaw)
        matrix = [c, s, -s, c, -c * x - s * y, s * x - c * y]
        query = box(x - self.radius, y - self.radius, x + self.radius, y + self.radius)
        regions = [shape for shape, *_ in self.regions.nearby(query, z)]
        paint = list(self.markings.nearby(query, z))
        if regions:
            exterior = union_all(regions).buffer(-.035, join_style=2).boundary
            paint.insert(0, (exterior, 'road_boundary', None))
        detections, lane_shapes = [], []
        for world, kind, style in paint:
            geometry = affine_transform(world, matrix).intersection(self.window)
            count = POINT_COUNTS[KINDS.index(kind)]
            if kind == 'crosswalk':
                for polygon in parts(geometry, 'Polygon'):
                    if polygon.area >= 1.5:
                        detections.append((kind, style, polygon_points(polygon, count)))
                continue
            for line in parts(geometry, 'LineString'):
                if line.length < (1.0 if kind == 'stop_line' else 1.6):
                    continue
                if kind == 'lane_marking':
                    if any(style == other_style and abs(line.length - other.length) < .5
                           and line.hausdorff_distance(other) < .25 for other_style, other in lane_shapes):
                        continue
                    lane_shapes.append((style, line))
                count_parts = 1 if kind == 'stop_line' else math.ceil(line.length / 12)
                distances = np.linspace(0, line.length, count_parts + 1)
                for start, end in zip(distances, distances[1:]):
                    segment = substring(line, start, end) if count_parts > 1 else line
                    detections.append((kind, style, line_points(segment, count)))
        return detections


def encode_labels(features, bounds):
    anchors = anchor_centers(bounds)
    shape = (len(KINDS), SLOTS, *GRID)
    presence = np.zeros(shape, dtype=np.bool_)
    offsets = np.zeros((*shape, max(POINT_COUNTS), 2), dtype=np.float32)
    styles = np.zeros((SLOTS, *GRID), dtype=np.int64)
    # A second slot handles nearby parallel or crossing vectors without merging classes.
    for kind, style, points in sorted(features, key=lambda feature: tuple(feature[2].mean(0))):
        category = KINDS.index(kind)
        distance = np.square(anchors - points.mean(0)).sum(-1)
        for anchor in np.argsort(distance, axis=None, kind='stable')[:5]:
            row, col = np.unravel_index(anchor, GRID)
            free = np.flatnonzero(~presence[category, :, row, col])
            if len(free):
                slot = free[0]
                presence[category, slot, row, col] = True
                offsets[category, slot, row, col, :len(points)] = (points - anchors[row, col]) / OFFSET_M
                if kind == 'lane_marking':
                    styles[slot, row, col] = STYLES.index(style)
                break
    return presence, offsets, styles


def feature_records(features):
    result = []
    for kind, style, points in features:
        coords = np.round(points, 3).tolist()
        if kind == 'crosswalk':
            coords.append(coords[0].copy())
        result.append({'kind': kind, 'geometry': 'Polygon' if kind == 'crosswalk' else 'LineString',
                       'points': coords, **({'style': style} if style else {})})
    return result
