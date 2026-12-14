"""Score painted stop lines in manually reviewed front-camera regions."""

import math

import numpy as np
from scipy.optimize import brentq

from project_road_camera import mount_matrix


def paint_reference(pixels, overlay, size):
    """Project the manually drawn pixel line onto the local LiDAR road surface for display."""
    camera = overlay.camera
    focal = size[0] / (2 * math.tan(math.radians(float(camera['attributes']['fov'])) / 2))
    mount = overlay.heading_from_ego @ mount_matrix(camera)
    origin = mount[:3, 3]
    points = []
    for pixel in pixels:
        xy = (np.asarray(pixel) - np.asarray(size) / 2) / focal
        ray = mount[:3, :3] @ np.array([1., xy[0], -xy[1]])

        def height(distance):
            world = origin + ray * distance
            return world[2] - overlay.elevation(world[None, :2])[0]

        if height(.7) * height(35.) > 0:
            points = []
            break
        points.append((origin + ray * brentq(height, .7, 35.))[:2].round(3).tolist())
    return {'kind': 'stop_line', 'geometry': 'LineString', 'points': points, 'camera_paths': [pixels]}


def score_frame(pixels, vectors, margin_px, tolerance_px):
    target = np.asarray(pixels)
    lower, upper = target.min(0) - margin_px, target.max(0) + margin_px
    errors = []
    for item in vectors:
        if item['kind'] != 'stop_line':
            continue
        for path in item['camera_paths']:
            coordinates = np.asarray(path)
            if not (np.all(coordinates.max(0) >= lower) and np.all(coordinates.min(0) <= upper)):
                continue
            endpoints = coordinates[[0, -1]]
            errors.append(min(float(np.linalg.norm(points - target, axis=1).mean())
                              for points in (endpoints, endpoints[::-1])))
            break
    best = min(errors, default=None)
    return {'predicted': len(errors), 'matched': int(best is not None and best <= tolerance_px),
            'best_endpoint_error_px': None if best is None else round(best, 2)}


def summarize(frames):
    result = {}
    for name in ('before', 'after'):
        predicted = sum(row[name]['predicted'] for row in frames)
        matched = sum(row[name]['matched'] for row in frames)
        result[name] = {'targets': len(frames), 'predicted': predicted, 'matched': matched,
                        'precision': matched / predicted if predicted else None,
                        'recall': matched / len(frames), 'f1': 2 * matched / (len(frames) + predicted)}
    return result
