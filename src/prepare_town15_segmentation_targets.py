"""Refine Town15 native scene labels with offline road geometry and audited crosswalks."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, uniform_filter
from scipy.spatial import cKDTree

from bev_policy import CAMERAS
from export_road_context import RoadContext
from image_semantics import RAW_TO_CLASS
from project_road_camera import clip_near, mount_matrix, transform
from town15_fit_cache import atomic_json
from train_town15_crosswalk_geometry import accepted_instances


def lane_quads(context):
    quads, stripes = [], []
    for lane in context.lanes.values():
        steps = np.r_[np.arange(0, len(lane.left)-1, 2), len(lane.left)-1]
        left, right = lane.left[steps], lane.right[steps]
        quads.extend(np.stack((left[:-1], right[:-1], right[1:], left[1:]), axis=1))
        cross = lane.left - lane.right
        unit = cross / np.linalg.norm(cross, axis=1, keepdims=True).clip(.1)
        for points, markings in zip((lane.left,lane.right),lane.markings,strict=True):
            painted = np.array([style is not None for style in markings])
            widths = np.array([.42 if style and style[0].count('solid')+style[0].count('broken')>1
                               else .24 for style in markings])
            offsets = unit * widths[:,None]
            bounds = np.stack((points[:-1]-offsets[:-1],points[:-1]+offsets[:-1],
                               points[1:]+offsets[1:],points[1:]-offsets[1:]),axis=1)
            stripes.extend(bounds[painted[:-1] & painted[1:]])
    return np.asarray(quads), np.asarray(stripes)


def raster(world_shapes, to_camera, size, focal, *, max_depth=56.):
    output = Image.new('L', size)
    draw = ImageDraw.Draw(output)
    center = np.asarray(size) * .5
    scale = np.array([focal, -focal])
    if isinstance(world_shapes, np.ndarray):
        camera_shapes = world_shapes @ to_camera[:3, :3].T + to_camera[:3, 3]
        depth = camera_shapes[...,0]
        potential = (depth.max(1) >= .5) & (depth.min(1) <= max_depth)
        front = depth.min(1) >= .5
        in_front = camera_shapes[potential & front]
        pixels = in_front[...,1:] * scale / in_front[...,:1] + center
        visible = (pixels.max(1) >= 0).all(1) & (pixels.min(1) < size).all(1)
        for shape in pixels[visible].round().astype(int).tolist():
            draw.polygon([tuple(point) for point in shape],fill=255)
        remaining = camera_shapes[potential & ~front]
    else:
        remaining = (world @ to_camera[:3, :3].T + to_camera[:3, 3] for world in world_shapes)
    for camera in remaining:
        if camera[:, 0].min() > max_depth or camera[:, 0].max() < .5:
            continue
        for polygon in clip_near(camera, True):
            if polygon[:,0].min() > max_depth:
                continue
            pixels = polygon[:,1:] * scale / polygon[:,:1] + center
            if (pixels.max(0) < 0).any() or (pixels.min(0) >= size).any():
                continue
            draw.polygon([tuple(point) for point in pixels.round().astype(int)], fill=255)
    return np.asarray(output) > 0


def build_one(job):
    route_dir, destination, row, camera, calibration, lanes, tree, stripes, stripe_tree, crossings, eligible = job
    view = row['files'][camera]
    with Image.open(route_dir / view['mask']) as image:
        native = np.asarray(image)
    height, width = native.shape
    attr = calibration['attributes']
    focal = width / (2. * math.tan(math.radians(float(attr['fov'])) / 2.))
    label_pose = row['pose']
    pos = np.asarray(label_pose['xyz_m'])
    ego = transform(pos, yaw_deg=math.degrees(label_pose['yaw_rad']), pitch_deg=label_pose['pitch_deg'],
                    roll_deg=label_pose['roll_deg'])
    inverse = np.linalg.inv(ego @ mount_matrix(calibration))
    addresses = tree.query_ball_point(pos[:2], 58.)
    adjacent = lanes[addresses]
    adjacent = adjacent[np.abs(adjacent[:,:,2].mean(1) - pos[2]) < 3.2]
    projected_road = raster(adjacent, inverse, (width, height), focal)
    valid_road = binary_erosion(projected_road, iterations=2)
    uncertain_road = binary_dilation(projected_road, iterations=3) & ~valid_road
    scene = np.asarray(RAW_TO_CLASS, dtype=np.uint8)[native]
    native_ground = native == 25
    # Town15 deck materials may be tagged Ground. Geometry is only used on native ground pixels.
    scene[native_ground & valid_road] = RAW_TO_CLASS[1]
    scene[native_ground & uncertain_road] = 255
    candidates = stripes[stripe_tree.query_ball_point(pos[:2],44.)]
    candidates = candidates[np.abs(candidates[:,:,2].mean(1)-pos[2])<3.2]
    stripe_mask = raster(candidates, inverse, (width,height),focal,max_depth=44.)
    if stripe_mask.any():
        with Image.open(route_dir / view['rgb']) as image:
            rgb = np.asarray(image,dtype=np.float32)
        gray = rgb @ np.array([.3,.59,.11],dtype=np.float32)
        local = uniform_filter(gray,size=9)
        plausible_paint = (gray>74.) & (gray-local>np.maximum(11.,local*.11))
        chroma = rgb.max(-1)-rgb.min(-1)
        white_or_yellow = (chroma<50.) | ((rgb[:,:,0]>rgb[:,:,2]+25) & (rgb[:,:,1]>rgb[:,:,2]+19))
        scene[stripe_mask & plausible_paint & white_or_yellow & (native_ground | (native==1))] = RAW_TO_CLASS[24]

    if destination is None:
        # In-memory view for the full-image head. Unreviewed crosswalks have no binary target.
        return scene

    nearby = {key: shape for key, (shape, center) in crossings.items()
              if abs(center[2] - pos[2]) < 3.2 and np.linalg.norm(center[:2] - pos[:2]) < 57.}
    all_regions = raster(nearby.values(), inverse, (width,height), focal)
    selected_regions = raster((shape for key,shape in nearby.items() if key in eligible),
                              inverse, (width,height), focal)
    paint = np.zeros_like(scene)
    valid_surface = ((native == 1) | native_ground | (native == 24)) & projected_road
    positive = binary_erosion(selected_regions, iterations=2) & valid_surface
    # Sky, vegetation and objects provide native evidence against crosswalk predictions.
    # Low-resolution ambiguous ground and unreviewed authored footprints remain unknown.
    confidently_offroad = ~np.isin(native, (0, 1, 20, 21, 22, 24, 25)) & ~all_regions
    known_road = binary_dilation(selected_regions, iterations=13) & valid_surface
    known_road &= ~binary_dilation(all_regions, iterations=4)
    paint[confidently_offroad | known_road] = 1
    if positive.sum() >= 24:
        paint[positive] = 2
    overlay = destination / view['mask']
    overlay.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scene).save(overlay, compress_level=2)
    Image.fromarray(paint).save(overlay.with_suffix('.crosswalk.png'), compress_level=2)
    counts = np.bincount(scene.ravel(), minlength=256)
    return {int(i): int(n) for i,n in enumerate(counts) if n}, int((paint == 2).sum()), int((paint == 1).sum())


def prepare(args):
    if args.calibration_from and not (args.recordings / 'manifest.json').is_file():
        ready = sorted(args.recordings.glob('*/manifest.json'))
        manifest = json.loads(args.calibration_from.read_text())
        manifest['routes'] = [json.loads(path.read_text()) for path in ready]
        if not manifest['routes'] or any(item['map_sha256'] != manifest['map_sha256'] or item['split']=='test'
                                         for item in manifest['routes']):
            raise ValueError('Expected completed development routes from the verified rig')
    else:
        manifest = json.loads((args.recordings / 'manifest.json').read_text())
    context = RoadContext(args.map.read_text())
    if manifest['schema'] != 'town15-segmentation/v1' or not manifest['frozen_site_hashes_verified'] or context.map_sha256 != manifest['map_sha256']:
        raise ValueError('The captured scenes do not match the audited Town15 release')
    _, verified, _, _ = accepted_instances(SimpleNamespace(collection=args.collection, positives=args.positive_review),
                                            context)
    image_review = json.loads(args.image_review.read_text())
    if image_review['map_sha256'] != context.map_sha256:
        raise ValueError('Crosswalk review belongs to a different map')
    validation_ids = set(image_review['physical_instance_counts']['validation'])
    allowed = {'fit': set(verified) - validation_ids, 'validation': validation_ids, 'test': set()}
    crossings = {item['id']: (item['world'], item['world'].mean(0)) for item in context.objects
                 if item['kind'] == 'crosswalk' and item['world'] is not None}
    lanes, stripes = lane_quads(context)
    tree = cKDTree(lanes.mean(1)[:,:2])
    stripe_tree = cKDTree(stripes.mean(1)[:,:2])
    args.output.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for info in manifest['routes']:
            route, split = info['route'], info['split']
            directory = args.recordings / route
            rows = json.loads((directory / 'frames.json').read_text())
            destination = args.output / route
            completed = destination / 'labels.json'
            if completed.is_file():
                results.append(json.loads(completed.read_text()))
                continue
            if split == 'test' and args.development or len(rows) != info['frames']:
                raise ValueError(f'Unexpected or incomplete recording {route}')
            jobs = ((directory, destination, row, camera, manifest['calibration'][camera], lanes, tree, stripes, stripe_tree,
                     crossings, allowed[split]) for row in rows for camera in CAMERAS)
            counts = Counter()
            positive_images, positive, negative = 0, 0, 0
            for scene_counts, n_pos, n_neg in pool.map(build_one, jobs):
                counts.update(scene_counts)
                positive_images += int(n_pos > 0)
                positive += n_pos
                negative += n_neg
            stats = {'route': route, 'split': split, 'images': len(rows)*len(CAMERAS),
                     'scene_pixel_counts': dict(counts), 'crosswalk_positive_images': positive_images,
                     'crosswalk_positive_pixels': positive, 'crosswalk_negative_pixels': negative}
            atomic_json(completed, stats)
            results.append(stats)
            print(json.dumps(stats), flush=True)
    atomic_json(args.output / 'manifest.json', {
        'map_sha256': context.map_sha256, 'source': str(args.recordings), 'reports': results,
        'scene_labels': 'native simulator ids with projected road on Ground, RGB-supported projected lane paint, and ignored boundaries',
        'crosswalk_labels': 'camera-verified physical Town15 crosswalk footprints on visible road; test crosswalk pixels unscored',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('recordings', 'map', 'collection', 'positive-review', 'image-review', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--calibration-from', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    prepare(parser.parse_args())
