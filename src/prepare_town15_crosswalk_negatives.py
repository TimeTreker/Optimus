"""Prepare camera evidence for false crosswalk candidates on the 26 training routes."""

import argparse
import base64
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import re

import carla
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

from export_road_context import RoadContext
from town15_fit_cache import atomic_json
from traffic_vectors import CELL, ORIGIN


def embedded_replay(path):
    match = re.search(r'<script id="embedded-replay" type="application/json">(.*?)</script>', path.read_text(), re.S)
    if not match:
        raise ValueError('No embedded replay data found')
    return json.loads(match[1])


def transform_xy(points, pose, inverse=False):
    x, y, _ = pose['xyz_m']
    c, s = math.cos(pose['yaw_rad']), math.sin(pose['yaw_rad'])
    axes = np.array([[c, s], [-s, c]])
    xy = np.asarray(points)
    return (xy - [x, y]) @ axes.T if inverse else xy @ axes + [x, y]


def crosswalk_index(context):
    geometries, heights = [], []
    for entry in context.objects:
        if entry['kind'] != 'crosswalk' or entry['world'] is None:
            continue
        xyz = entry['world']
        polygon = Polygon(xyz[:, :2]).buffer(0).buffer(1.5)
        if polygon.is_empty:
            continue
        geometries.append(polygon)
        heights.append(xyz[:, 2].mean())
    return STRtree(geometries), np.asarray(heights)


def opportunity(frame, pose, item, tree, heights):
    if item['inside_review'] or not item['anchor_camera_visible']:
        return None
    polygon = Polygon(item['points'])
    anchor = ORIGIN + (np.asarray(item['cell']) + .5) * CELL
    if not polygon.buffer(.25).covers(Point(anchor)) or not 1.5 <= polygon.area <= 42.:
        return None
    world = transform_xy(item['points'], pose)
    xy = transform_xy(anchor, pose)
    footprint = Polygon(world)
    near = tree.query(footprint, predicate='intersects')
    if np.any(abs(heights[near] - pose['xyz_m'][2]) < 4.):
        return None
    candidates = []
    for camera, paths in item['views'].items():
        if len(paths) != 1:
            continue
        points = np.asarray(paths[0])
        lower, upper = points.min(0), points.max(0)
        size = upper - lower
        if np.any(lower < (12, 18)) or np.any(upper > (468, 253)) or np.any(size < (29, 12)):
            continue
        quality = item['score'] + .065 * min(1., size.prod() / 1400.) + .01 * (camera == 'front')
        candidates.append((quality, camera, points, lower, upper))
    if not candidates:
        return None
    quality, camera, points, lower, upper = max(candidates, key=lambda record: record[0])
    return (quality, {
        'route': frame['route'], 'frame': frame['frame'], 'camera': camera, 'score': item['score'],
        'pixel_polygon': points.tolist(), 'box': [lower.tolist(), upper.tolist()],
        'world_polygon_m': world.round(5).tolist(), 'world_anchor_m': xy.round(5).tolist(),
        'ego_z_m': pose['xyz_m'][2],
    }, frame['images'][camera])


def export_sheets(output, entries):
    width, height = 392, 119
    per_page = 12
    for start in range(0, len(entries), per_page):
        canvas = Image.new('RGB', (3 * width, 4 * height), '#e8eff6')
        label = ImageDraw.Draw(canvas)
        for i, (item, raw) in enumerate(entries[start:start + per_page]):
            x, y = i % 3 * width, i // 3 * height
            name = f'{item["id"]}  r{item["route"][-2:]}  {item["frame"]}  {item["camera"]}  p={item["score"]:.3f}'
            label.text((x + 5, y + 5), name, fill='#1e3d59')
            image = Image.open(io.BytesIO(base64.b64decode(raw.split(',', 1)[1]))).convert('RGB')
            overlay = image.copy()
            draw = ImageDraw.Draw(overlay)
            points = [tuple(point) for point in item['pixel_polygon']]
            draw.line([*points, points[0]], fill='#131c29', width=4)
            draw.line([*points, points[0]], fill='#fa3859', width=2)
            low, high = np.asarray(item['box'])
            center = (high + low) / 2
            width_px, height_px = np.maximum((174, 85), (high - low) + (30, 25)).astype(int)
            left, top = np.clip(center - [width_px / 2, height_px / 2], 0, [480 - width_px, 270 - height_px]).astype(int)
            crop = (left, top, left + width_px, top + height_px)
            for column, source in enumerate((image, overlay)):
                panel = source.crop(crop)
                panel.thumbnail((188, 94))
                canvas.paste(panel, (x + 5 + 192 * column, y + 21))
        canvas.save(output / f'crosswalk-negative-review-{start // per_page + 1:02d}.jpg', quality=94)


def prepare(args):
    replay = embedded_replay(args.replay)
    context = RoadContext(args.map.read_text())
    tree, heights = crosswalk_index(context)
    samples, pool = {}, defaultdict(list)
    for frame in replay['frames']:
        route = frame['route']
        folder = args.collection / 'captures/train' / route
        if route not in samples:
            info = json.loads((folder / 'manifest.json').read_text())
            if info['route']['coverage_split'] != 'train' or info['map_sha256'] != context.map_sha256:
                raise ValueError(f'Unexpected capture {route}')
            samples[route] = {row['frame']: row['label_pose']
                              for row in map(json.loads, (folder / 'samples.jsonl').read_text().splitlines())}
        pose = samples[route][frame['frame']]
        for candidate in frame['road_elements']:
            entry = opportunity(frame, pose, candidate, tree, heights)
            if entry is not None:
                if args.road_only:
                    x, y = entry[1]['world_anchor_m']
                    waypoint = context.map.get_waypoint(carla.Location(x=x, y=y, z=pose['xyz_m'][2]),
                                                        project_to_road=False, lane_type=carla.LaneType.Driving)
                    if waypoint is None:
                        continue
                pool[route].append(entry)
    excluded = defaultdict(list)
    if args.exclude:
        for item in json.loads(args.exclude.read_text())['candidates']:
            excluded[item['route']].append(np.asarray(item['world_anchor_m']))
    entries = []
    for route in sorted(samples):
        selected, new_count = excluded[route][:], 0
        for _, item, image in sorted(pool[route], key=lambda entry: -entry[0]):
            anchor = np.asarray(item['world_anchor_m'])
            if any(np.linalg.norm(anchor - previous) < 2.8 for previous in selected):
                continue
            selected.append(anchor)
            prefix = 'P' if args.road_only else 'N'
            entries.append(({**item, 'id': f'{prefix}{len(entries) + 1:03d}'}, image))
            new_count += 1
            if new_count == args.per_route:
                break
    args.output.mkdir(exist_ok=False)
    atomic_json(args.output / 'candidates.json', {'map_sha256': context.map_sha256, 'route_count': len(samples),
                                                  'candidates': [row for row, _ in entries]})
    export_sheets(args.output, entries)
    print(json.dumps({route: sum(item['route'] == route for item, _ in entries) for route in sorted(samples)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('collection', 'map', 'replay', 'output'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--per-route', type=int, default=4)
    parser.add_argument('--road-only', action='store_true')
    parser.add_argument('--exclude', type=Path)
    prepare(parser.parse_args())
