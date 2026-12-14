"""Export offline OpenDRIVE road edges, lane markings, and traffic-light references."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import carla
import numpy as np
from PIL import Image, ImageDraw

from opendrive_features import ReferenceLine, traffic_objects
from project_road_camera import camera_projection, recorded_camera_pose


RESOLUTION_M = 0.20


@dataclass
class Lane:
    left: np.ndarray
    right: np.ndarray
    markings: tuple


def xyz(location):
    return location.x, location.y, location.z


def lane_key(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


def lane_id(key):
    return 'lane:' + ':'.join(str(value) for value in key)


def marking_runs(styles, first, end):
    start = first
    for index in range(first + 1, end + 1):
        if index == end or styles[index] != styles[start]:
            if styles[start] and index - start >= 2:
                yield start, index, styles[start]
            start = index


def marking_style(marking):
    if marking is None or str(marking.type).lower() in {'curb', 'none', 'other'}:
        return None
    return str(marking.type).lower(), str(marking.color).lower()


def lane_geometry(waypoints):
    centers = np.array([xyz(wp.transform.location) for wp in waypoints])
    right = np.array([xyz(wp.transform.get_right_vector()) for wp in waypoints])
    half = np.array([wp.lane_width / 2 for wp in waypoints])[:, None] * right
    return Lane(centers - half, centers + half,
                tuple([marking_style(getattr(wp, f'{side}_lane_marking')) for wp in waypoints]
                      for side in ('left', 'right')))


def physical_lane_segments(context, coverage=None):
    """Cut only the segments with explicitly recorded simulator surface exclusions."""
    coverage = coverage or {}
    excluded_roads = {item['road_id'] for item in coverage.get('physically_unavailable_roads',())}
    intervals = defaultdict(list)
    for item in coverage.get('physically_unavailable_lane_intervals',()):
        key = item['road_id'],item['section_id'],item['lane_id']
        intervals[key].append(item['s_m'])
    for key,lane in context.lanes.items():
        if key[0] in excluded_roads:
            continue
        if key not in intervals:
            yield key,lane,True,True
            continue
        distance = context.lane_positions[key]
        valid = np.ones(len(distance),dtype=bool)
        for low,high in intervals[key]:
            valid &= (distance<low)|(distance>high)
        boundaries = np.flatnonzero(np.diff(np.r_[False,valid,False]))
        for start,end in boundaries.reshape(-1,2):
            if end-start>=2:
                yield key,Lane(lane.left[start:end],lane.right[start:end],
                               tuple(markings[start:end] for markings in lane.markings)),start==0,end==len(distance)


def simplify(points, tolerance):
    if len(points) <= 2:
        return points
    a, b = points[0], points[-1]
    direction = b - a
    norm = float(direction @ direction)
    nearest = a + np.clip(((points - a) @ direction) / norm, 0, 1)[:, None] * direction if norm else a
    distance = np.square(points - nearest).sum(1)
    pivot = int(distance.argmax())
    if distance[pivot] <= tolerance ** 2:
        return points[[0, -1]]
    return np.concatenate((simplify(points[:pivot + 1], tolerance)[:-1], simplify(points[pivot:], tolerance)))


def outline(mask):
    """Follow exposed cell edges. Clockwise turns keep diagonal cells separate."""
    neighbors = np.pad(mask, 1)
    sides = (neighbors[:-2, 1:-1], neighbors[1:-1, 2:], neighbors[2:, 1:-1], neighbors[1:-1, :-2])
    corners = ((0, 0), (0, 1), (1, 1), (1, 0))
    edges = defaultdict(dict)
    for index, neighbor in enumerate(sides):
        a, b = corners[index], corners[(index + 1) % 4]
        for row, col in np.argwhere(mask & ~neighbor):
            edges[row + a[0], col + a[1]][index] = row + b[0], col + b[1]
    while edges:
        start = next(iter(edges))
        point, direction = start, next(iter(edges[start]))
        path = [start]
        while point in edges:
            available = edges[point]
            direction = next((d for d in ((direction + 1) % 4, direction, (direction - 1) % 4,
                                           (direction + 2) % 4) if d in available))
            following = available.pop(direction)
            if not available:
                del edges[point]
            path.append(following)
            point = following
            if point == start:
                break
        yield np.asarray(path)


def rounded(points):
    return np.round(points, 3).tolist()


def predicted_boundary(bev):
    topology = bev.get('topology')
    if topology is None:
        return None
    size = topology['size']
    threshold = topology['thresholds']['road']
    mask = np.asarray(topology['road_probability']).reshape(size, size) / 255 >= threshold
    lower = np.array([bev['x_m'][0], bev['y_m'][0]])
    cell = (np.array([bev['x_m'][1], bev['y_m'][1]]) - lower) / size
    lines = []
    for path in outline(mask):
        on_window = ((((path[:-1] == 0) & (path[1:] == 0)) |
                      ((path[:-1] == size) & (path[1:] == size))).any(1))
        spans = np.flatnonzero(np.diff(np.r_[False, ~on_window, False]))
        for a, b in spans.reshape(-1, 2):
            if b - a >= 2:
                lines.append(rounded(simplify(path[a:b + 1] * cell + lower, .25)))
    return {'source': 'TemporalBEV road probability contour', 'threshold': threshold, 'lines': lines}


class RoadContext:
    def __init__(self, text):
        self.map = carla.Map('Town15', text)
        self.map_sha256 = hashlib.sha256(text.encode()).hexdigest()
        description = ET.fromstring(text)
        self.waypoints = self.map.generate_waypoints(1.0)
        samples = defaultdict(dict)
        for wp in self.waypoints:
            samples[lane_key(wp)][round(wp.s, 4)] = wp
        for road in description.findall('road'):
            road_id = int(road.get('id'))
            sections = road.findall('lanes/laneSection')
            ends = [float(section.get('s')) for section in sections[1:]] + [float(road.get('length'))]
            for index, (section, end) in enumerate(zip(sections, ends)):
                start = float(section.get('s'))
                for lane in section.findall('.//lane[@type="driving"]'):
                    lane_id = int(lane.get('id'))
                    inset = min(.01, (end - start) / 3)
                    for distance in (start + inset, end - inset):
                        wp = self.map.get_waypoint_xodr(road_id, lane_id, distance)
                        if wp is not None and wp.section_id == index:
                            samples[road_id, index, lane_id][round(wp.s, 4)] = wp
        self.lanes = {key: lane_geometry([group[s] for s in sorted(group)])
                      for key, group in samples.items() if len(group) > 1}
        self.lane_positions = {key:np.asarray(sorted(samples[key])) for key in self.lanes}
        self.lane_endpoints = {key: (samples[key][min(samples[key])], samples[key][max(samples[key])])
                               for key in self.lanes}
        self.successors = defaultdict(set)
        for source, target in self.map.get_topology():
            first, following = lane_key(source), lane_key(target)
            if following != first and first in self.lanes and following in self.lanes:
                self.successors[first].add(following)
        self.junctions = {int(road.get('id')): int(road.get('junction')) for road in description.findall('road')}
        self.junction_links = [{'junction_id': junction.get('id'),
                                'incoming_road': int(connection.get('incomingRoad')),
                                'connecting_road': int(connection.get('connectingRoad')),
                                'contact_point': connection.get('contactPoint'), 'from_lane': int(link.get('from')),
                                'to_lane': int(link.get('to'))}
                               for junction in description.findall('junction') for connection in junction.findall('connection')
                               for link in connection.findall('laneLink')]
        self.signal_references = [{'signal': f"signal:{ref.get('id')}", 'road_id': int(road.get('id')),
                                   'orientation': ref.get('orientation'), 's_m': float(ref.get('s')),
                                   't_m': float(ref.get('t', 0)),
                                   'lane_ranges': [[int(lane.get('fromLane')), int(lane.get('toLane'))]
                                                   for lane in ref.findall('validity')]}
                                  for road in description.findall('road') for ref in road.findall('signals/signalReference')]
        self.positions = np.array([xyz(wp.transform.location) for wp in self.waypoints])
        self.signals = self.read_signals(description)
        self.objects = list(traffic_objects(description))

    def read_signals(self, description):
        links = defaultdict(set)
        definitions = []
        for road in description.findall('road'):
            road_id = int(road.get('id'))
            for signal in road.findall('signals/*'):
                identifier = signal.get('id')
                for lane in signal.findall('validity'):
                    first, last = sorted((int(lane.get('fromLane')), int(lane.get('toLane'))))
                    links[identifier].update((road_id, number) for number in range(first, last + 1) if number)
                if signal.tag != 'signal':
                    continue
                if signal.get('dynamic') == 'yes' and signal.get('name', '').startswith('Signal_3Light'):
                    definitions.append((road_id, identifier, 'traffic_light', signal))
                elif signal.get('name') == 'StopLine':
                    definitions.append((road_id, identifier, 'stop_line_anchor', signal))
                elif signal.get('name', '').startswith('Sign_'):
                    definitions.append((road_id, identifier, 'traffic_sign', signal))
                else:
                    definitions.append((road_id, identifier, 'other_signal', signal))
        roads = {int(road.get('id')): road for road in description.findall('road')}
        result = []
        for road, identifier, kind, definition in definitions:
            landmarks = self.map.get_all_landmarks_from_id(identifier)
            if landmarks:
                # A reference reports the shared signal's transform, not its own s/t.
                transform = landmarks[0].transform
                world = np.asarray(xyz(transform.location))
                right = np.asarray(xyz(transform.get_right_vector()))
            else:
                reference = ReferenceLine(roads[road])
                anchor, yaw = reference.at(*(float(definition.get(k, 0)) for k in ('s', 't', 'zOffset')))
                world = anchor * [1, -1, 1]
                heading = -(yaw + float(definition.get('hOffset', 0)))
                right = np.array([-math.sin(heading), math.cos(heading), 0])
            width = float(definition.get('width', 0))
            half = right * (width / 2)
            shape = np.array([world - half, world + half]) if width > 0 else None
            result.append({'id': identifier, 'kind': kind, 'world': tuple(world), 'road_id': road,
                           'source_name': definition.get('name'), 'width_m': width if width > 0 else None,
                           'source_type': definition.get('type'), 'source_subtype': definition.get('subtype'),
                           'shape': shape,
                           'governed_lanes': sorted(links[identifier]),
                           'state': 'unknown' if kind == 'traffic_light' else None})
        return result

    def recorded_pose(self, log):
        nav = log['navigation']
        location = self.map.geolocation_to_transform(carla.GeoLocation(nav['latitude'], nav['longitude'], 0))
        xy = np.array(xyz(location)[:2])
        height = self.positions[np.square(self.positions[:, :2] - xy).sum(1).argmin(), 2]
        return np.r_[xy, height], nav['heading_rad'] - math.pi / 2

    def signal_approach(self):
        lights = np.array([light['world'] for light in self.signals if light['kind'] == 'traffic_light'])
        if not len(lights):
            raise ValueError('Expected traffic-light landmarks in the Town15 map')
        best = None
        for wp, point in zip(self.waypoints[::3], self.positions[::3]):
            if wp.is_junction:
                continue
            yaw = math.radians(wp.transform.rotation.yaw)
            delta = lights - point
            forward = delta[:, 0] * math.cos(yaw) + delta[:, 1] * math.sin(yaw)
            right = -delta[:, 0] * math.sin(yaw) + delta[:, 1] * math.cos(yaw)
            visible = (forward >= 5) & (forward <= 41) & (abs(right) < 23) & (abs(delta[:, 2]) < 6)
            if not visible.any():
                continue
            score = (int(visible.sum()), -abs(float(forward[visible].min()) - 14))
            if best is None or score > best[0]:
                best = score, point, yaw
        if best is None:
            raise ValueError('No driving approach to a Town15 traffic light')
        return best[1:]

    def double_solid_approach(self):
        sections = defaultdict(list)
        for wp in self.waypoints:
            styles = (marking_style(wp.left_lane_marking), marking_style(wp.right_lane_marking))
            if any(style and style[0] == 'solidsolid' for style in styles):
                sections[wp.road_id, wp.section_id, wp.lane_id].append(wp)
        if not sections:
            return None
        longest = sorted(max(sections.values(), key=len), key=lambda wp: wp.s)
        middle = longest[len(longest) // 2].transform
        return np.array(xyz(middle.location)), math.radians(middle.rotation.yaw)

    def stop_line_approach(self):
        stops = [item for item in self.objects if item['kind'] == 'stop_line']
        if not stops:
            return None
        centers = np.array([item['world'].mean(0) for item in stops])
        spans = np.array([np.linalg.norm(item['world'][-1, :2] - item['world'][0, :2]) for item in stops])
        best = None
        for wp, point in zip(self.waypoints[::4], self.positions[::4]):
            yaw = math.radians(wp.transform.rotation.yaw)
            delta = centers - point
            x = delta[:, 0] * math.cos(yaw) + delta[:, 1] * math.sin(yaw)
            y = -delta[:, 0] * math.sin(yaw) + delta[:, 1] * math.cos(yaw)
            seen = (x > 6) & (x < 27) & (abs(y) < 6) & (abs(delta[:, 2]) < 2.5)
            if seen.any():
                score = (int(seen.sum()), float((spans[seen] - .3 * abs(x[seen] - 13) - abs(y[seen])).max()))
                if best is None or score > best[0]:
                    best = score, point, yaw
        if best is None:
            return None
        return best[1:]

    def snapshot(self, position, yaw, forward, right):
        c, s = math.cos(yaw), math.sin(yaw)
        rotate = np.array([[c, -s], [s, c]])
        lower = np.array([forward[0] - 2, right[0] - 2])
        upper = np.array([forward[1] + 2, right[1] + 2])
        rows, cols = np.ceil((upper - lower) / RESOLUTION_M).astype(int)
        image = Image.new('1', (int(cols), int(rows)))
        painter = ImageDraw.Draw(image)
        markings, lane_regions = [], []
        for key, lane in self.lanes.items():
            surface = np.stack((lane.left, lane.right), axis=1)
            minimum = surface[:, :, :2].min((0, 1)) - position[:2]
            maximum = surface[:, :, :2].max((0, 1)) - position[:2]
            if np.any(minimum > 65) or np.any(maximum < -65):
                continue
            local = (surface[:, :, :2] - position[:2]) @ rotate
            nearby = ((local >= lower) & (local <= upper)).all(2).any(1)
            if not nearby.any():
                continue
            close_height = (abs(surface[:, :, 2] - position[2]) < 3.25).all(1)
            valid = close_height & (nearby | np.r_[nearby[1:], False] | np.r_[False, nearby[:-1]])
            breaks = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            for first, end in breaks.reshape(-1, 2):
                if end - first < 2:
                    continue
                part = local[first:end]
                polygon = np.concatenate((part[:, 0], part[::-1, 1]))
                pixels = (polygon[:, ::-1] - lower[::-1]) / RESOLUTION_M
                painter.polygon([tuple(point) for point in pixels], fill=1)
                if self.junctions[key[0]] != -1:
                    lane_regions.append({'id': lane_id(key), 'junction_id': self.junctions[key[0]],
                                         'successors': [lane_id(k) for k in sorted(self.successors.get(key, ()))],
                                         'points': rounded(np.vstack((polygon, polygon[0])))})
                for side, style in enumerate(lane.markings):
                    for start, stop, (kind, color) in marking_runs(style, first, end):
                        markings.append({'style': kind, 'color': color, 'points': rounded(local[start:stop, side])})

        edges = [rounded(simplify(line * RESOLUTION_M + lower, .18)) for line in outline(np.asarray(image))
                 if len(line) >= 7]
        signals = []
        for signal in self.signals:
            delta = np.asarray(signal['world']) - position
            x, y = delta[:2] @ rotate
            if forward[0] <= x <= forward[1] and right[0] <= y <= right[1]:
                # Some OpenDRIVE pavement-mark landmarks have no trustworthy elevation.
                if signal['kind'] == 'traffic_light' and abs(delta[2]) >= 6:
                    continue
                shape = signal['shape']
                points = rounded((shape[:, :2] - position[:2]) @ rotate) if shape is not None else None
                signals.append({**{k: v for k, v in signal.items() if k != 'shape'},
                                'geometry_m': points, 'xy_m': [round(float(x), 3), round(float(y), 3)]})
        objects = []
        for item in self.objects:
            world = item['world']
            if world is None:
                continue
            if abs(float(np.median(world[:, 2])) - position[2]) >= 4:
                continue
            local = (world[:, :2] - position[:2]) @ rotate
            if np.any(local.max(0) < lower + 2) or np.any(local.min(0) > upper - 2):
                continue
            properties = {k: v for k, v in item.items() if k != 'world'}
            if item['kind'] == 'stop_line':
                properties['length_m'] = round(float(np.linalg.norm(local[-1] - local[0])), 3)
            objects.append({**properties, 'points': rounded(local)})
        return {'forward_m': forward, 'right_m': right, 'road_edges': edges,
                'lane_markings': markings, 'signals': signals, 'traffic_objects': objects,
                'junction_lanes': lane_regions, 'ego_world_m': rounded(position), 'heading_world_rad': yaw}

    def geographic(self, world):
        fix = self.map.transform_to_geolocation(carla.Location(*(float(coordinate) for coordinate in world)))
        return [round(fix.longitude, 9), round(fix.latitude, 9), round(fix.altitude, 3)]

    def camera_features(self, position):
        def nearby(points):
            delta = points - position
            return (np.square(delta[:, :2]).sum(1) < 35 ** 2) & (abs(delta[:, 2]) < 3)

        for item in self.objects:
            if item['kind'] in {'stop_line', 'crosswalk'} and nearby(item['world']).any():
                yield item['world'], {key: item[key] for key in ('id', 'kind', 'geometry')}
        for key, lane in self.lanes.items():
            for side, (points, styles) in enumerate(zip((lane.left, lane.right), lane.markings)):
                ranges = np.flatnonzero(np.diff(np.r_[False, nearby(points), False])).reshape(-1, 2)
                for first, last in ranges:
                    for start, end, (style, _) in marking_runs(styles, first, last):
                        yield simplify(points[start:end], .025), {
                            'id': f'{lane_id(key)}:mark:{side}:{start}', 'kind': 'lane_marking',
                            'geometry': 'LineString', 'style': style,
                        }

    def vector_map(self, name):
        def feature(identifier, kind, world, properties):
            geo = None
            if world is not None:
                coordinates = [self.geographic(point) for point in world]
                if kind == 'Polygon':
                    # Evaluate signed area relative to the first point for precision.
                    ring = np.asarray(coordinates)[:, :2] - coordinates[0][:2]
                    area = float(ring[:-1, 0] @ ring[1:, 1] - ring[1:, 0] @ ring[:-1, 1])
                    coordinates = [coordinates if area >= 0 else coordinates[::-1]]
                geo = {'type': kind, 'coordinates': coordinates}
            return {'type': 'Feature', 'id': identifier, 'geometry': geo, 'properties': properties}

        features = []
        for key, lane in self.lanes.items():
            road, section, number = key
            identifier = lane_id(key)
            region = np.concatenate((lane.left, lane.right[::-1], lane.left[:1]))
            features.append(feature(identifier, 'Polygon', region, {
                'kind': 'driving_lane', 'road_id': road, 'section_id': section, 'lane_id': number,
                'junction_id': self.junctions[road], 'successors': [lane_id(k) for k in sorted(self.successors.get(key, ()))],
            }))
            for side, (points, styles) in enumerate(zip((lane.left, lane.right), lane.markings)):
                for start, end, (style, color) in marking_runs(styles, 0, len(points)):
                    features.append(feature(f'{identifier}:mark:{side}:{start}', 'LineString', points[start:end], {
                        'kind': 'lane_marking', 'lane_ref': identifier, 'style': style, 'color': color,
                    }))

        for obj in self.objects:
            properties = {k: v for k, v in obj.items() if k not in {'id', 'geometry', 'world', 'anchor_world'}}
            if 'anchor_world' in obj:
                properties['anchor_lon_lat_alt'] = self.geographic(obj['anchor_world'])
            if obj['kind'] == 'stop_line':
                properties['length_m'] = round(float(np.linalg.norm(obj['world'][-1, :2] - obj['world'][0, :2])), 3)
            features.append(feature(obj['id'], obj['geometry'], obj['world'], properties))
        for signal in self.signals:
            properties = {k: v for k, v in signal.items() if k not in {'id', 'world', 'shape'}}
            properties['anchor_lon_lat_alt'] = self.geographic(signal['world'])
            features.append(feature(f"signal:{signal['id']}", 'LineString', signal['shape'], properties))

        return {'type': 'FeatureCollection', 'name': 'Town15 road and traffic geometry', 'source': name,
                'map_sha256': self.map_sha256, 'lane_sample_m': 1.0, 'junction_links': self.junction_links,
                'signal_references': self.signal_references, 'features': features}


def camera_snapshot(context, directory, frame):
    with (directory / 'samples.jsonl').open() as source:
        rows = [json.loads(line) for line in source]
    index = next((index for index, sample in enumerate(rows) if sample['frame'] == frame), None)
    if index is None:
        raise ValueError(f'Camera frame {frame} is absent from {directory}')
    row = rows[index]
    filename = directory / row['files']['front']
    times = row['capture_times_s']
    for stream in ('front', 'gnss', 'imu', 'lidar'):
        if abs(times.get(stream, math.inf) - row['sim_time_s']) > .003:
            raise ValueError(f'{stream} is missing or unsynchronized for frame {frame}')
    pose = context.recorded_pose({'navigation': {**row['gnss'], 'heading_rad': row['imu']['compass_rad']}})
    manifest = json.loads((directory / 'manifest.json').read_text())
    calibration = manifest['calibration']
    cloud = np.load(directory / row['files']['lidar'], allow_pickle=False)
    ego, camera_pose = recorded_camera_pose(context.map, context.positions, rows, index, cloud, calibration['lidar'])
    projection = camera_projection(ego, camera_pose, calibration['front'], context.camera_features(ego[:3, 3]))
    with Image.open(filename) as image:
        if list(image.size) != projection['image_size_px']:
            raise ValueError(f'Front camera size differs from calibration for frame {frame}')
    return {'frame': frame, 'scene': 'camera_comparison', 'sim_s': times['front'],
            'route_id': manifest['route']['id'], 'camera_file': str(filename),
            'pose_source': 'recorded GNSS and compass', 'camera_projection': projection,
            **context.snapshot(*pose, [-5, 25], [-13, 13])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--recording', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vector-map', type=Path, help='Also export the full Town15 vector geometry and lane topology')
    parser.add_argument('--camera-sample', nargs=2, metavar=('DATASET', 'FRAME'),
                        help='Include a recorded front camera frame for geometry comparison')
    args = parser.parse_args()
    if args.output.exists() or (args.vector_map and (args.vector_map.exists() or args.vector_map == args.output)):
        parser.error('Choose distinct new output files')
    context = RoadContext(args.map.read_text())
    snapshots = []
    for path in args.recording:
        log = json.loads(path.read_text())
        position, yaw = context.recorded_pose(log)
        view = context.snapshot(position, yaw, log['bev']['x_m'], log['bev']['y_m'])
        snapshots.append({'frame': log['observation_frame'], 'sim_s': log['sim_s'],
                          'traveled_m': log['traveled_m'], 'pose_source': 'recorded GNSS and compass',
                          'plan': log['plan'], 'horizon_s': log['horizon_s'],
                          'predicted_boundary': predicted_boundary(log['bev']),
                          'vehicle_dimensions_m': log['bev']['vehicle_dimensions_m'], **view})
    view = context.snapshot(*context.signal_approach(), [-10, 44], [-26, 26])
    snapshots.append({'frame': None, 'scene': 'signalized_junction',
                      'pose_source': 'map-selected pose on a Town15 driving approach', **view})
    double_solid = context.double_solid_approach()
    if double_solid is not None:
        view = context.snapshot(*double_solid, [-12, 32], [-17, 17])
        snapshots.append({'frame': None, 'scene': 'double_solid_segment',
                          'pose_source': 'map-selected pose beside an authored double solid marking', **view})
    stop_line = context.stop_line_approach()
    if stop_line is not None:
        view = context.snapshot(*stop_line, [-8, 35], [-18, 18])
        snapshots.append({'frame': None, 'scene': 'authored_stop_line',
                          'pose_source': 'map-selected pose beside an authored stop line', **view})
    if args.camera_sample:
        directory, frame = args.camera_sample
        snapshots.append(camera_snapshot(context, Path(directory), int(frame)))
    result = {'schema': 'road-context-reference/v1', 'map': args.map.name, 'map_sha256': context.map_sha256,
              'resolution_m': RESOLUTION_M, 'snapshots': snapshots}
    with args.output.open('x') as output:
        json.dump(result, output, separators=(',', ':'), allow_nan=False)
    if args.vector_map:
        vector = context.vector_map(args.map.name)
        with args.vector_map.open('x') as output:
            json.dump(vector, output, separators=(',', ':'), allow_nan=False)
        print(f"{len(vector['features'])} vector features, {len(vector['junction_links'])} authored junction lane links")
    print(f"{len(snapshots)} snapshots from {sum(s['kind'] == 'traffic_light' for s in context.signals)} mapped lights")


if __name__ == '__main__':
    main()
