"""Check which authored Town15 features are supported by recorded camera depth."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from collect import write_json
from export_road_context import RoadContext
from project_road_camera import mount_matrix, transform
from traffic_vector_targets import PAVEMENT_CLASSES


def sample_trace(points, closed):
    if closed and not np.allclose(points[0], points[-1]):
        points = np.vstack((points, points[0]))
    samples = []
    for start, end in zip(points[:-1], points[1:]):
        count = max(2, int(np.ceil(np.linalg.norm(end - start) / .25)) + 1)
        samples.extend(np.linspace(start, end, count, endpoint=False))
    samples.append(points[-1])
    return np.asarray(samples)


def features_in_range(context, origin):
    for points, attrs in context.camera_features(origin):
        yield attrs['kind'], attrs['id'], sample_trace(points, attrs['geometry'] == 'Polygon')
    for item in context.objects:
        kind = next((tag for prefix, tag in PAVEMENT_CLASSES.items() if item['source_name'].startswith(prefix)), None)
        if item['kind'] == 'parking_space':
            kind = 'parking_space'
        if kind and item['world'] is not None and np.linalg.norm(item['world'].mean(0) - origin) < 33.:
            yield kind, item['id'], sample_trace(item['world'], True)


def image_points(points, world_to_camera, intrinsics):
    width, height, focal = intrinsics
    optical = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    forward = optical[:, 0]
    uv = optical[:, 1:] * [1, -1] * (focal / forward.clip(.1)[:, None]) + [width / 2, height / 2]
    inside = ((forward > .5) & (uv[:, 0] >= 0) & (uv[:, 0] < width)
              & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    return uv[inside].astype(int), forward[inside], np.linalg.norm(optical[inside], axis=1)


def observe(points, cameras, tolerance):
    counts = Counter()
    for world_to_camera, intrinsics, depth in cameras:
        pixels, forward, radial = image_points(points, world_to_camera, intrinsics)
        real = depth[pixels[:, 1], pixels[:, 0]]
        valid = (real > .1) & (real < 999.)
        near, far, real = forward[valid], radial[valid], real[valid]
        # Agree with the interval between optical-axis and radial distance, which coincide near the image center.
        slack = tolerance + .02 * far
        counts['projected_samples'] += len(pixels)
        counts['occluded_samples'] += int((real < near - slack).sum())
        counts['depth_supported_samples'] += int(((real >= near - slack) & (real <= far + slack)).sum())
        counts['behind_reference_samples'] += int((real > far + slack).sum())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new audit output file')
    capture = json.loads((args.capture / 'manifest.json').read_text())
    context = RoadContext(args.map.read_text())
    if capture['map_sha256'] != context.map_sha256:
        raise ValueError('Capture and reference use different OpenDRIVE data')
    totals, semantic, light_states, frames = {}, Counter(), Counter(), []
    for row in capture['frames']:
        roll, pitch, yaw = row['ego_rpy_deg']
        origin = np.asarray(row['ego_xyz_m'])
        ego = transform(origin, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
        views = []
        for name, paths in row['files'].items():
            with Image.open(args.capture / paths['semantic']) as pixels:
                labels = np.asarray(pixels)
            with Image.open(args.capture / paths['rgb']) as rgb:
                width, height = rgb.size
            depth = np.load(args.capture / paths['depth'], allow_pickle=False)
            if labels.shape != depth.shape or depth.shape != (height, width) or not np.isfinite(depth).all():
                raise ValueError(f'Invalid synchronized raster at {row["frame"]}/{name}')
            calib = capture['calibration'][name]
            focal = width / (2 * math.tan(math.radians(float(calib['attributes']['fov'])) / 2))
            views.append((np.linalg.inv(ego @ mount_matrix(calib)), (width, height, focal), depth))
            semantic.update({k:int(v) for k,v in row['semantic_pixel_counts'][name].items()})
        counts = {}
        for kind, _, points in features_in_range(context, origin):
            counts.setdefault(kind, Counter()).update(observe(points, views, tolerance=.55))
        for kind, count in counts.items():
            totals.setdefault(kind, Counter()).update(count)
        light_states.update(light['state'] for light in row['traffic_lights'])
        frames.append({'site':row['site'], 'frame':row['frame'], 'trace_samples':counts})
    result = {'schema':'town15-traffic-supervision-audit/v1', 'frames':len(frames),
              'semantic_pixel_counts':semantic, 'recorded_light_states':light_states,
              'trace_samples':totals, 'frame_details':frames}
    write_json(args.output, result)
    print(json.dumps({key: value for key,value in result.items() if key!='frame_details'}), flush=True)


if __name__ == '__main__':
    main()
