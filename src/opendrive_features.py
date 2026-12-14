"""Convert Town15's authored OpenDRIVE traffic objects to CARLA-world vectors."""

from bisect import bisect_right
import math

import numpy as np


QUADRATURE = np.polynomial.legendre.leggauss(24)


class ReferenceLine:
    def __init__(self, road):
        self.geometry = road.findall('planView/geometry')
        self.starts = [float(item.get('s')) for item in self.geometry]
        self.elevation = road.findall('elevationProfile/elevation')
        self.elevation_starts = [float(item.get('s')) for item in self.elevation]

    def at(self, s, t, z_offset=0):
        index = max(0, bisect_right(self.starts, s) - 1)
        geometry = self.geometry[index]
        length = float(geometry.get('length'))
        distance = min(length, max(0., s - self.starts[index]))
        heading = float(geometry.get('hdg'))
        part = geometry[0]
        if part.tag == 'line':
            u, v, angle = distance, 0., 0.
        elif part.tag == 'arc':
            curvature = float(part.get('curvature'))
            angle = distance * curvature
            u = math.sin(angle) / curvature if curvature else distance
            v = 2 * math.sin(angle / 2) ** 2 / curvature if curvature else 0.
        elif part.tag == 'spiral':
            start, end = (float(part.get(field)) for field in ('curvStart', 'curvEnd'))
            slope = (end - start) / length if length else 0.
            nodes, weights = QUADRATURE
            positions = (nodes + 1) * distance / 2
            angles = start * positions + slope * positions ** 2 / 2
            u = float(weights @ np.cos(angles)) * distance / 2
            v = float(weights @ np.sin(angles)) * distance / 2
            angle = start * distance + slope * distance ** 2 / 2
        else:
            raise ValueError(f'Unsupported OpenDRIVE reference geometry: {part.tag}')
        tangent = heading + angle
        c, sn = math.cos(heading), math.sin(heading)
        x = float(geometry.get('x')) + u * c - v * sn - t * math.sin(tangent)
        y = float(geometry.get('y')) + u * sn + v * c + t * math.cos(tangent)
        if self.elevation:
            index = max(0, bisect_right(self.elevation_starts, s) - 1)
            offset = s - self.elevation_starts[index]
            coefficients = [float(self.elevation[index].get(k)) for k in 'abcd']
            z_offset += float(np.polynomial.polynomial.polyval(offset, coefficients))
        return np.array([x, y, z_offset]), tangent


def object_points(obj, reference):
    position, heading = reference.at(*(float(obj.get(k, 0)) for k in ('s', 't', 'zOffset')))
    heading += float(obj.get('hdg', 0))
    pitch, roll = (float(obj.get(k, 0)) for k in ('pitch', 'roll'))
    c, s = math.cos(heading), math.sin(heading)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    yaw = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pitch_rotation = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    roll_rotation = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    rotation = yaw @ pitch_rotation @ roll_rotation
    groups = obj.findall('outline') + obj.findall('outlines/outline')
    geometry = []
    for outline in groups:
        if outline.find('cornerLocal') is not None:
            points = [[float(corner.get(k, 0)) for k in ('u', 'v', 'z')] for corner in outline.findall('cornerLocal')]
            geometry.append(np.asarray(points) @ rotation.T + position)
        elif outline.find('cornerRoad') is not None:
            geometry.append(np.array([reference.at(*(float(corner.get(k, 0)) for k in ('s', 't', 'dz')))[0]
                                      for corner in outline.findall('cornerRoad')]))
    if not geometry:
        length, width = (float(obj.get(k, 0)) / 2 for k in ('length', 'width'))
        if length > 0 and width > 0:
            box = np.array([[-length, -width, 0], [length, -width, 0], [length, width, 0], [-length, width, 0]])
            geometry.append(box @ rotation.T + position)
    return [points * [1, -1, 1] for points in geometry]


def traffic_objects(description):
    for road in description.findall('road'):
        objects = road.findall('objects/object')
        if not objects:
            continue
        reference = ReferenceLine(road)
        for obj in objects:
            name = obj.get('name', '')
            kind = obj.get('type', '')
            if name == 'StopLineCrosswalk':
                category = 'stop_line'
            elif kind == 'crosswalk':
                category = 'crosswalk'
            elif name.startswith('Stencil_'):
                category = 'pavement_marking'
            elif name.startswith('Speed_'):
                category = 'traffic_sign'
            elif kind == 'parkingSpace':
                category = 'parking_space'
            else:
                continue
            shapes = object_points(obj, reference)
            if not shapes and category == 'traffic_sign':
                anchor, _ = reference.at(*(float(obj.get(k, 0)) for k in ('s', 't', 'zOffset')))
                yield {'id': f"object:{road.get('id')}:{obj.get('id')}:0", 'kind': category,
                       'road_id': int(road.get('id')), 'source_name': name, 'geometry': None,
                       'world': None, 'anchor_world': anchor * [1, -1, 1]}
            for index, points in enumerate(shapes):
                if len(points) < 2:
                    continue
                if category != 'stop_line' and len(points) >= 3 and not np.allclose(points[0], points[-1], atol=1e-6, rtol=0):
                    points = np.vstack((points, points[0]))
                yield {'id': f"object:{road.get('id')}:{obj.get('id')}:{index}", 'kind': category,
                       'road_id': int(road.get('id')), 'source_name': name,
                       'geometry': 'LineString' if category == 'stop_line' or len(points) < 4 else 'Polygon',
                       'world': points}
