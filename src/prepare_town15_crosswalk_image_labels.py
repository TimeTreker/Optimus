"""Project reviewed training-only crosswalk and background regions into native camera views."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, Polygon, box

from audit_town15_element_collection import read_frozen_test
from bev_policy import CAMERAS
from export_road_context import RoadContext
from grounded_traffic import estimate_surface
from project_road_camera import camera_projection, mount_matrix, transform
from town15_fit_cache import atomic_json
from train_town15_crosswalk_geometry import accepted_instances
from train_town15_crosswalk_negatives import load_review
from train_town15_reviewed_perception import MONITOR_ROUTES


IMAGE_SIZE = (480, 270)
MASK_SIZE = (240, 135)


def raster(polygons):
    result = Image.new('L', MASK_SIZE)
    draw = ImageDraw.Draw(result)
    for polygon in polygons:
        draw.polygon([tuple(point) for point in np.asarray(polygon) / 2.], fill=255)
    return result


def footprint(ego, calibration, xyz):
    projected = camera_projection(ego, {}, calibration, [(xyz, {'geometry': 'Polygon'})])
    retained = []
    for item in projected['features']:
        points = item['points_px']
        if len(points) < 3:
            continue
        shape = Polygon(points).buffer(0)
        frame_shape = shape.intersection(box(0, 0, *IMAGE_SIZE))
        if frame_shape.area >= 100. and frame_shape.area >= .22 * shape.area:
            retained.append(points)
    return retained


def obstacle_pixels(cloud, rig, camera, labels, mask):
    if not labels:
        return mask
    lidar = mount_matrix(rig['lidar'])
    xyz = cloud[:, :3] @ lidar[:3, :3].T + lidar[:3, 3]
    plane, valid = estimate_surface(cloud, rig['lidar'])
    if not valid:
        return mask
    raised = xyz[:, 2] - (xyz[:, :2] @ plane[:2] + plane[2]) > .48
    if not raised.any():
        return mask
    optical = np.linalg.inv(mount_matrix(rig[camera]))
    xyz = xyz[raised] @ optical[:3, :3].T + optical[:3, 3]
    xyz = xyz[(xyz[:, 0] > 0.8) & (xyz[:, 0] < min(labels))]
    if not len(xyz):
        return mask
    fov = math.radians(float(rig[camera]['attributes']['fov']))
    focal = IMAGE_SIZE[0] / (2. * math.tan(fov / 2.))
    pixels = (xyz[:, 1:] * (1, -1) * (focal / xyz[:, :1]) + np.asarray(IMAGE_SIZE) / 2.) / 2.
    pixels = pixels.astype(int)
    pixels = pixels[np.all((pixels >= 0) & (pixels < MASK_SIZE), axis=1)]
    if not len(pixels):
        return mask
    occlusion = Image.new('L', MASK_SIZE)
    draw = ImageDraw.Draw(occlusion)
    for x, y in pixels:
        if mask[y, x]:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=255)
    return mask & (np.asarray(occlusion) == 0)


def camera_labels(directory, row, rig, camera, ego, candidates, protect, neg_polygons):
    pose = row['label_pose']
    image_polygons, instances, distances = [], [], []
    optical = np.linalg.inv(ego @ mount_matrix(rig[camera]))
    for key, xyz in candidates.items():
        if (abs(xyz[:,2].mean() - pose['xyz_m'][2]) > 4. or
                np.linalg.norm(xyz[:, :2].mean(0) - pose['xyz_m'][:2]) > 51.):
            continue
        shapes = footprint(ego, rig[camera], xyz)
        if shapes:
            image_polygons.extend(shapes)
            instances.append(key)
            distances.append(float((xyz @ optical[0, :3] + optical[0, 3]).min() - .4))
    if not image_polygons and not neg_polygons:
        return None
    painted = raster(image_polygons)
    positive = np.asarray(painted.filter(ImageFilter.MinFilter(3))) > 0
    if positive.any():
        cloud = np.load(directory / row['files']['lidar'], allow_pickle=False)
        positive = obstacle_pixels(cloud, rig, camera, distances, positive)
    known_negative = np.asarray(raster(neg_polygons)) > 0
    surround = np.asarray(painted.filter(ImageFilter.MaxFilter(13))) > 0
    outside_outline = np.asarray(painted.filter(ImageFilter.MaxFilter(5))) == 0
    if np.any(surround & outside_outline):
        protected = []
        for key, xyz in protect.items():
            if key in instances or np.linalg.norm(xyz[:, :2].mean(0) - pose['xyz_m'][:2]) > 53.:
                continue
            projection = camera_projection(ego, {}, rig[camera], [(xyz, {'geometry': 'Polygon'})])
            protected.extend(item['points_px'] for item in projection['features'] if len(item['points_px']) >= 3)
        danger = np.asarray(raster(protected).filter(ImageFilter.MaxFilter(5))) > 0
        known_negative |= surround & outside_outline & ~danger
    mask = np.zeros_like(positive, dtype=np.uint8)
    mask[known_negative] = 1
    mask[positive] = 2
    if camera == 'rear':
        # The roof is visible across the bottom of the rear camera on this rig.
        mask[109:] = 0
        positive = mask == 2
    if not mask.any():
        return None
    # A projected trace with only a few interior pixels is kept unlabeled.
    if 0 < positive.sum() < 7:
        return None
    return mask, instances if positive.any() else []


def prepare(args):
    context = RoadContext(args.map.read_text())
    geometry = json.loads(args.geometry_data.read_text())
    cache = json.loads((args.features / 'manifest.json').read_text())
    lock = json.loads((args.collection / 'heldout-lock.json').read_text())
    if {cache['map_sha256'], lock['map_sha256']} != {context.map_sha256}:
        raise ValueError('Training recordings and the split lock have different map fingerprints')
    frozen = read_frozen_test(args.test, lock)
    plan = json.loads((args.collection / 'plan.json').read_text())
    _, verified, _, _ = accepted_instances(args, context)
    validation_ids = set(geometry['validation']['crosswalk_instances'])
    validation_centers = np.stack([verified[key][:, :2].mean(0) for key in validation_ids])
    negatives, _ = load_review(SimpleNamespace(review=args.negatives), cache)
    seeds = defaultdict(list)
    for item in negatives:
        seeds[item['route'], item['frame'], item['camera']].append(item['pixel_polygon'])
    world = {item['id']: item['world'] for item in context.objects
             if item['kind'] == 'crosswalk' and item['world'] is not None}
    args.output.mkdir(exist_ok=False)
    (args.output / 'masks').mkdir()
    records, successes = [], defaultdict(Counter)
    total = Counter()
    for route in cache['routes']:
        name = route['route']
        directory = args.collection / 'captures/train' / name
        manifest = json.loads((directory / 'manifest.json').read_text())
        rows = list(map(json.loads, (directory / 'samples.jsonl').read_text().splitlines()))
        trace = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
        if manifest['route']['coverage_split'] != 'train' or trace.distance(frozen) < plan['split_separation_m']:
            raise ValueError(f'Camera supervision contains a reserved location: {name}')
        split = 'validation' if name[-2:] in MONITOR_ROUTES else 'fit'
        available = {key: points for key, points in verified.items()
                     if (key in validation_ids) == (split == 'validation')
                     and Polygon(points[:, :2]).distance(trace) < 50.}
        if split == 'fit':
            available = {key: points for key, points in available.items() if
                         np.linalg.norm(validation_centers - points[:, :2].mean(0), axis=1).min() >= 12.}
        protect = {key: points for key, points in world.items() if Polygon(points[:, :2]).distance(trace) < 52.}
        for local, row in enumerate(rows):
            specific = {camera: seeds.get((name, row['frame'], camera), []) for camera in CAMERAS}
            if (local % 3 or not available) and not any(specific.values()):
                continue
            pose = row['label_pose']
            if split == 'fit' and np.linalg.norm(validation_centers - pose['xyz_m'][:2], axis=1).min() <= 25.:
                continue
            ego = transform(pose['xyz_m'], yaw_deg=math.degrees(pose['yaw_rad']),
                            pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
            for camera, hard in specific.items():
                key = f'{name}/{row["files"][camera]}'
                result = camera_labels(directory, row, manifest['calibration'], camera, ego, available, protect, hard)
                if result is None:
                    continue
                mask, ids = result
                path = f'masks/{len(records):05d}.png'
                Image.fromarray(mask).save(args.output / path)
                counts = {'positive_pixels': int((mask == 2).sum()), 'negative_pixels': int((mask == 1).sum())}
                records.append({'image': key, 'mask': path, 'route': name, 'camera': camera, 'frame': row['frame'],
                                'split': split, 'crosswalk_ids': ids, 'hard_negative': bool(hard), **counts})
                successes[split].update(ids)
                total[split] += 1
        print(json.dumps({'route': name, 'labels': len(records)}), flush=True)
    if not all(successes.values()) or successes['fit'].keys() & successes['validation'].keys():
        raise ValueError('Camera masks lack independent physical instances')
    atomic_json(args.output / 'manifest.json', {
        'map_sha256': context.map_sha256,
        'convention': '0 unknown, 1 reviewed background, 2 visible region projected from camera-verified instances',
        'physical_instance_counts': {key: dict(value) for key, value in successes.items()},
        'camera_frames': dict(total), 'records': records})
    print(json.dumps({'frames': total, 'positive_instances_by_split': {k: len(v) for k, v in successes.items()},
                      'direct_hard_negative_images': sum(row['hard_negative'] for row in records)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map', 'test', 'collection', 'positives', 'geometry-data', 'negatives', 'features', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    prepare(parser.parse_args())
