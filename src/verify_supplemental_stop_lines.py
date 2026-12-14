"""Fit candidate lane-width stop lines to repeated RGB paint observations."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, uniform_filter
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from audit_marking_geometry import ego_transform
from collect_semantic_sites import trajectory
from image_marking_targets import camera_lidar_depth, projection, road_image_rendered, visible_depth
from opendrive_features import traffic_objects
from project_road_camera import mount_matrix


def observed_score(points, world_to_camera, focal, paint, depth):
    optical = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    height, width = depth.shape
    if optical[:, 0].min() < 2.8 or optical[:, 0].max() > 23.:
        return None
    pixels = projection(optical, focal, (width / 2, height / 2))
    if np.linalg.norm(pixels[-1] - pixels[0]) < 19:
        return None
    xy = pixels.round().astype(int)
    if np.any(xy < 3) or np.any(xy >= [width - 3, height - 3]):
        return None
    col, row = xy.T
    visible = visible_depth(optical, xy, depth)
    if visible.mean() < .85:
        return None
    hit = paint[row, col] & visible
    thirds = [part.mean() for part in np.array_split(hit, 3)]
    return float(.7 * hit.mean() + .3 * min(thirds))


def verify(site, folder, excluded_paint):
    manifest = json.loads((folder / 'manifest.json').read_text())
    points = np.array(site['stop_line_proposals'])
    safe = []
    for line in points:
        geometry = LineString(line[:, :2])
        if excluded_paint.query(geometry.buffer(.28), predicate='intersects').size == 0:
            safe.append(line)
    if not safe:
        return None
    samples = np.stack([np.linspace(*line, num=35) for line in safe])
    rig = manifest['calibration']
    camera = rig['front']
    width = int(camera['attributes']['image_size_x'])
    focal = width / (2 * np.tan(np.deg2rad(float(camera['attributes']['fov'])) / 2))
    scores = [[] for _ in safe]
    scripted = trajectory(site)
    rows = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines()]
    for row in rows[::6]:
        with Image.open(folder / row['files']['front']) as source:
            rgb = np.array(source.convert('RGB'))
        cloud = np.load(folder / row['files']['lidar'], allow_pickle=False)
        depth = camera_lidar_depth(cloud, rig['lidar'], camera, rgb.shape[:2])
        if not road_image_rendered(rgb, depth):
            continue
        ego, _ = ego_transform(row, scripted)
        world_to_camera = np.linalg.inv(ego @ mount_matrix(camera))
        grey = rgb.astype(np.float32).mean(-1)
        bright = (grey > 95) & (grey - uniform_filter(grey, size=19) > 11) & (np.ptp(rgb, axis=-1) < 48)
        paint = maximum_filter(bright, size=3)
        for index, points in enumerate(samples):
            result = observed_score(points, world_to_camera, focal, paint, depth)
            if result is not None:
                scores[index].append(result)
    eligible = [(float(np.median(values)), sum(value >= .64 for value in values), index)
                for index, values in enumerate(scores) if len(values) >= 4]
    if not eligible:
        return None
    agreement, support, index = max(eligible)
    if agreement < .67 or support < 4:
        return None
    return {'id':f"observed-stop:{site['id']}", 'kind':'stop_line', 'geometry':'LineString',
            'world':safe[index].tolist(), 'source_name':'repeated RGB paint observations',
            'supporting_views':support, 'median_paint_score':round(agreement, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    features = traffic_objects(ET.fromstring(args.map.read_text()))
    excluded_paint = STRtree([Polygon(item['world'][:, :2]).buffer(0) for item in features
                              if item['kind'] == 'crosswalk' or
                              (item['source_name'] == 'Stencil_STOP' and item['world'] is not None
                               and len(item['world']) >= 3)])
    confirmed = []
    for site in plan['sites']:
        folder = args.collection / 'train' / site['id']
        if not site['stop_line_proposals'] or not (folder / 'manifest.json').is_file():
            continue
        mark = verify(site, folder, excluded_paint)
        print(site['id'], None if mark is None else mark['supporting_views'], flush=True)
        if mark:
            confirmed.append(mark)
    with args.output.open('x') as out:
        json.dump({'map_sha256':plan['map_sha256'], 'marks':confirmed}, out, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
