"""Taxonomy and offline vector supervision for the requested road elements."""

from collections import Counter
from dataclasses import dataclass
import math

import carla
import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import substring

from bev_policy import X_RANGE, Y_RANGE
from bev_vector_targets import GeometryIndex, line_points, parts, polygon_points
from export_road_context import marking_runs, physical_lane_segments
from semantic_vectors import STYLES
from traffic_vectors import vector_record


@dataclass(frozen=True)
class RoadElement:
    zh: str
    en: str
    geometry: str
    vertices: int


ELEMENTS = {
    'traffic_control_signal': RoadElement('机动车信号灯', 'Traffic Control Signal', 'Point', 1),
    'pedestrian_signal': RoadElement('行人信号灯', 'Pedestrian Signal', 'Point', 1),
    'arrow_signal': RoadElement('方向箭头信号灯', 'Arrow Signal', 'Point', 1),
    'lane_use_control_signal': RoadElement('车道使用控制灯', 'Lane-Use Control Signal', 'Point', 1),
    'flashing_beacon': RoadElement('闪烁警示灯', 'Flashing Beacon', 'Point', 1),
    'emergency_vehicle_signal': RoadElement('应急车辆优先信号灯', 'Emergency-Vehicle Signal', 'Point', 1),
    'stop_line': RoadElement('停止线', 'Stop Line', 'LineString', 2),
    'yield_line': RoadElement('让行线', 'Yield Line', 'LineString', 2),
    'crosswalk': RoadElement('人行横道', 'Pedestrian Crossing Line', 'Polygon', 8),
    'no_entry_line': RoadElement('禁止驶入线', 'No Entry Line', 'LineString', 2),
    'center_line': RoadElement('道路中心线', 'Center Line', 'LineString', 6),
    'lane_divider': RoadElement('车道分隔线', 'Lane Divider', 'LineString', 6),
    'edge_line': RoadElement('车行道边缘线', 'Edge Line', 'LineString', 6),
    'channelizing_line': RoadElement('导流线', 'Channelizing Line', 'LineString', 6),
    'hatched_marking': RoadElement('斜纹导流区', 'Hatched Markings', 'Polygon', 8),
    'direction_arrow': RoadElement('地面导向箭头', 'Directional Arrows', 'Polygon', 4),
    'stop_slow_marking': RoadElement('STOP / SLOW 字标', 'Stop / Slow Markings', 'Polygon', 4),
    'keep_clear_marking': RoadElement('保持畅通标记', 'Keep Clear Marking', 'Polygon', 8),
    'zigzag_marking': RoadElement('锯齿标线', 'Zig-Zag Markings', 'LineString', 8),
    'yellow_box_marking': RoadElement('黄色网格线', 'Yellow Box Marking', 'Polygon', 8),
}
SHAPES = {kind:element.vertices for kind, element in ELEMENTS.items()}
GEOMETRIES = {kind:element.geometry for kind, element in ELEMENTS.items()}
STYLED = ('center_line', 'lane_divider', 'edge_line', 'channelizing_line')
SIGNALS = tuple(kind for kind, geometry in GEOMETRIES.items() if geometry == 'Point')


def marking_roles(context, coverage=None):
    """Classify painted longitudinal boundaries from the driving lanes on each side."""
    for _,lane,_,_ in physical_lane_segments(context,coverage):
        for (edge, other), markings in zip(((lane.left, lane.right), (lane.right, lane.left)), lane.markings):
            for start, end, (style, color) in marking_runs(markings, 0, len(edge)):
                if style not in STYLES:
                    continue
                labels = []
                for index in {start, (start + end) // 2, end - 1}:
                    normal = edge[index] - other[index]
                    width = np.linalg.norm(normal)
                    if width < 1.:
                        continue
                    ids = []
                    for point in (edge[index] - .35 * normal / width, edge[index] + .35 * normal / width):
                        wp = context.map.get_waypoint(carla.Location(*map(float, point)), project_to_road=False,
                                                       lane_type=carla.LaneType.Driving)
                        ids.append(wp)
                    inner, outer = ids
                    if inner is None:
                        continue
                    if outer is None:
                        labels.append('edge_line')
                    elif (inner.road_id, inner.lane_id) != (outer.road_id, outer.lane_id):
                        cosine = math.cos(math.radians(inner.transform.rotation.yaw - outer.transform.rotation.yaw))
                        if cosine < -.75:
                            labels.append('center_line')
                        elif cosine > .75:
                            labels.append('lane_divider')
                if labels and len(set(labels)) == 1:
                    yield labels[0], edge[start:end], {'style':style, 'color':color,
                                                       'source':'opendrive_adjacent_driving_lanes'}


class Town15ElementTargets:
    def __init__(self, context, additional=(), *, coverage=None):
        """Load native labels and reviewed world-space additions with explicit class IDs."""
        self.window = box(X_RANGE[0], Y_RANGE[0], X_RANGE[1], Y_RANGE[1])
        self.radius = math.hypot(max(map(abs, X_RANGE)), max(map(abs, Y_RANGE)))
        records = []

        def add(kind, world, attributes):
            if kind not in ELEMENTS:
                raise ValueError(f'Unknown road element {kind}')
            points = np.asarray(world, dtype=np.float64).reshape(-1, 3)
            constructor = {'Point':Point, 'LineString':LineString, 'Polygon':Polygon}[GEOMETRIES[kind]]
            xy = points[0, :2] if kind in SIGNALS else points[:, :2]
            shape = constructor(xy)
            if GEOMETRIES[kind] == 'Polygon':
                shape = shape.buffer(0)
            if not shape.is_empty and shape.is_valid:
                reference_height = points[:, 2].min() - (7. if kind in SIGNALS else 0.)
                records.append((shape, reference_height, points[:, 2].max(), kind, attributes))

        for item in context.objects:
            kind, world, name = item['kind'], item['world'], item['source_name']
            attributes = {'id':item['id'], 'source':'opendrive_object'}
            if world is None:
                continue
            if kind in ('stop_line', 'crosswalk'):
                add(kind, world, attributes)
            elif name.startswith('Stencil_Arrow'):
                add('direction_arrow', world, {**attributes, 'asset':name})
            elif name in ('Stencil_STOP', 'Stencil_SLOW'):
                add('stop_slow_marking', world, {**attributes, 'text':name.removeprefix('Stencil_')})
        for signal in context.signals:
            if signal['kind'] == 'traffic_light':
                add('traffic_control_signal', [signal['world']], {
                    'id':str(signal['id']), 'state':'unknown', 'source':'opendrive_signal',
                    'governed_lanes':[list(pair) for pair in signal['governed_lanes']]})
        for kind, points, attributes in marking_roles(context,coverage):
            add(kind, points, attributes)
        for label in additional:
            if not label.get('scenario_id'):
                raise ValueError('Scenario labels require a scene ID matching the sensor recording')
            add(label['kind'], label['world'], {key:value for key, value in label.items() if key not in ('kind', 'world')})
        self.locations = GeometryIndex(records)
        self.inventory = {kind:0 for kind in ELEMENTS}
        self.inventory.update(Counter(kind for _, _, _, kind, _ in records))

    def frame(self, row):
        (x, y, z), yaw = row['label_pose']['xyz_m'], row['label_pose']['yaw_rad']
        c, s = math.cos(yaw), math.sin(yaw)
        transform = [c, s, -s, c, -c * x - s * y, s * x - c * y]
        extent = self.radius
        area = box(x - extent, y - extent, x + extent, y + extent)
        vectors, lines = [], []
        for shape, kind, attributes in self.locations.nearby(area, z):
            if 'scenario_id' in attributes and attributes['scenario_id'] != row.get('scenario_id'):
                continue
            geometry, size = GEOMETRIES[kind], SHAPES[kind]
            local = affine_transform(shape, transform).intersection(self.window)
            if local.is_empty:
                continue
            for part in parts(local, geometry):
                if geometry == 'Point':
                    encoded = [part.coords[0]]
                    labels = dict(attributes)
                    actor = next((actor for actor in row.get('signals', ())
                                  if str(actor['opendrive_id']) == attributes.get('id')), None)
                    if actor is not None:
                        labels['state'] = actor['state']
                    vectors.append({**vector_record(kind, encoded, shape_type=geometry), **labels})
                    continue
                if geometry == 'Polygon':
                    if part.area >= .4:
                        encoded = polygon_points(part, size).round(3).tolist()
                        vectors.append({**vector_record(kind, encoded, shape_type=geometry), **attributes})
                    continue
                if part.length < (1. if size == 2 else 1.6):
                    continue
                style = attributes.get('style')
                if style and any((kind, style) == (k, st) and abs(part.length - other.length) < .5
                                 and part.hausdorff_distance(other) < .25 for k, st, other in lines):
                    continue
                if style:
                    lines.append((kind, style, part))
                bounds = np.linspace(0, part.length, math.ceil(part.length / 12.) + 1 if size > 2 else 2)
                for start, end in zip(bounds, bounds[1:]):
                    encoded = line_points(substring(part, start, end), size).round(3).tolist()
                    vectors.append({**vector_record(kind, encoded, shape_type=geometry), **attributes})
        return vectors
