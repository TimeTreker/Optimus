"""Export camera-reviewed stop paint separately from OpenDRIVE controls."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from project_road_camera import mount_matrix, transform
from town15_fit_cache import atomic_json


def camera_model(row, camera):
    pose = row['label_pose']
    ego_to_world = transform(pose['xyz_m'], yaw_deg=math.degrees(pose['yaw_rad']),
                             pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
    attrs = camera['attributes']
    size = np.asarray([int(attrs[f'image_size_{axis}']) for axis in ('x', 'y')])
    focal = size[0] / (2. * math.tan(math.radians(float(attrs['fov'])) / 2.))
    return np.linalg.inv(ego_to_world @ mount_matrix(camera)), size / 2., focal


def project(points, camera):
    inverse, center, focal = camera
    xyz = points @ inverse[:3, :3].T + inverse[:3, 3]
    return center + xyz[:, 1:] * (focal / xyz[:, :1]) * [1., -1.]


def reconstruct(line, annotations, expert):
    previous = np.asarray(line['world'], dtype=float)
    initial = previous[[0, -1]]
    cameras, pixels, observations = [], [], []
    for annotation in annotations:
        shot, = (item for item in line['review_frames'] if item['frame'] == annotation['frame'])
        folder = expert/shot['recording']
        manifest = json.loads((folder/'manifest.json').read_text())
        with (folder/'samples.jsonl').open() as stream:
            row = next(item for item in map(json.loads, stream) if item['frame'] == shot['frame'])
        if row['files'][shot['camera']] != shot['image']:
            raise ValueError('The reviewed camera frame no longer matches the evidence')
        camera = camera_model(row, manifest['calibration'][shot['camera']])
        observed = np.asarray(annotation['pixels'], dtype=float)
        expected = project(initial, camera)
        if np.linalg.norm(observed - expected) > np.linalg.norm(observed[::-1] - expected):
            observed = observed[::-1]
        cameras.append(camera)
        pixels.append(observed)
        observations.append({'recording':shot['recording'], 'frame':shot['frame'], 'camera':shot['camera'],
                             'image':shot['image'], 'points_px':observed.tolist()})
    if len(cameras) < 2:
        raise ValueError('World reconstruction needs two reviewed camera observations')

    def residual(flattened):
        world = flattened.reshape(2, 3)
        return np.concatenate([(project(world, camera) - observed).ravel()
                               for camera, observed in zip(cameras, pixels, strict=True)])

    fit = least_squares(residual, initial.ravel(), loss='soft_l1', f_scale=2.)
    world = fit.x.reshape(2, 3)
    rms = float(np.sqrt(np.mean(residual(fit.x)**2)))
    displacement = np.linalg.norm(world - initial, axis=1)
    width = float(np.linalg.norm(world[1] - world[0]))
    accepted = (fit.success and rms <= 3. and displacement.max() <= 2.
                and np.abs(world[:, 2] - initial[:, 2]).max() <= .65 and 1.5 <= width <= 8.)
    for camera, observation in zip(cameras, observations, strict=True):
        observation['fit_points_px'] = project(world, camera).round(2).tolist()
    return {'id':f'paint:{line["id"]}', 'kind':'stop_line', 'control_line_id':line['id'],
            'geometry':'LineString', 'source_name':'multi-frame camera endpoint review',
            'reviewed_camera_frames':[observation['frame'] for observation in observations],
            'camera_observations':observations, 'image_rmse_px':round(rms, 3),
            'endpoint_displacement_m':displacement.round(3).tolist(),
            'world':world.round(4).tolist() if accepted else None,
            'length_m':round(width, 3), 'world_geometry_status':'reconstructed' if accepted else 'uncertain'}


def restore_reviewed(dataset):
    prior = json.loads((dataset/'town15-r2-reviewed-stop-lines.json').read_text())
    audit = json.loads((dataset/'town15-r2-live-audit/audit.json').read_text())
    if audit['map_sha256'] != prior['map_sha256']:
        raise ValueError('Supplemental review has the wrong map')
    recovered = []
    for mark in prior['marks']:
        observations = []
        accepted = set(mark['reviewed_camera_frames'])
        for entry in audit['frames']['train']:
            if entry['frame'] not in accepted:
                continue
            for item in entry['supported']:
                if (item['id'] == mark['id'] and item.get('source') == 'reviewed_camera_endpoints'):
                    image = entry['views'][item['camera']]['image']
                    folder = dataset/'train'/entry['site']
                    with Image.open(folder/image) as frame_image:
                        frame_image.verify()
                    observations.append({'recording':entry['site'], 'frame':entry['frame'],
                                         'camera':item['camera'], 'image':image, 'points_px':item['points_px']})
        if {item['frame'] for item in observations} != accepted:
            raise ValueError(f'Incomplete camera provenance for {mark["id"]}')
        recovered.append({**mark, 'camera_observations':observations, 'world_geometry_status':'previously_reconstructed'})
    return prior['map_sha256'], recovered


def review_montage(path, marks, expert, dataset):
    width, height = 480, 270
    result = Image.new('RGB', (2*width, len(marks)*(height + 24)), '#eef1f4')
    labels = ImageDraw.Draw(result)
    for index, mark in enumerate(marks):
        shot = mark['camera_observations'][0]
        source = (expert/shot['recording'] if shot['recording'].startswith('expert-')
                  else dataset/'train'/shot['recording'])
        with Image.open(source/shot['image']) as original:
            raw = original.convert('RGB')
        overlay = raw.copy()
        ImageDraw.Draw(overlay).line(list(map(tuple, shot['points_px'])), fill='#ffdc63', width=3)
        raw.thumbnail((width, height))
        overlay.thumbnail((width, height))
        y = index*(height + 24)
        labels.text((8, y+6), f'{mark["id"]}   {shot["frame"]}   {shot["camera"]}', fill='#182a3c')
        labels.text((width+8, y+6), 'Reviewed painted stop line', fill='#182a3c')
        result.paste(raw, (0,y+24))
        result.paste(overlay, (width,y+24))
    result.save(path, quality=93)


def export(args):
    controls = json.loads((args.output/'control-lines.json').read_text())
    decisions = json.loads((args.output/'camera-review-decisions.json').read_text())
    lock = json.loads((args.output/'heldout-lock.json').read_text())
    prior_map, prior = restore_reviewed(args.dataset)
    if {controls['map_sha256'], decisions['map_sha256'], lock['map_sha256'], prior_map} != {prior_map}:
        raise ValueError('Camera review and control line map fingerprints differ')
    lookup = {item['id']:item for item in controls['lines']}
    reports, marks = [], []
    for key, split in (('train', 'train'), ('heldout_audit_only', 'test')):
        if set(decisions[key]) != {key for key, item in lookup.items() if item['archived_split'] == split}:
            raise ValueError(f'Review coverage differs from the archived {split} control inventory')
        for identifier, decision in decisions[key].items():
            line = lookup[identifier]
            report = {'control_line_id':identifier, 'split':split,
                      'evidence':line['evidence'], 'reviewed_views':len(line['review_frames']), **decision}
            if split == 'train' and decision['status'] == 'paint_visible':
                label = reconstruct(line, decision['observations'], args.expert)
                marks.append(label)
                report['reconstruction'] = {key:label[key] for key in (
                    'world_geometry_status', 'image_rmse_px', 'endpoint_displacement_m')}
            reports.append(report)
    marks.extend(prior)
    if any(shot['recording'] in lock['sites'] for mark in marks for shot in mark['camera_observations']):
        raise ValueError('A held-out camera observation entered the training paint release')
    accepted = [mark for mark in marks if mark['world'] is not None]
    uncertain = [mark for mark in marks if mark['world'] is None]
    atomic_json(args.output/'painted-stop-lines.json', {
        'schema':'town15-camera-painted-stop-lines/v1', 'map_sha256':prior_map, 'split':'train',
        'coordinate_frame':'CARLA world xyz, metres',
        'supervision':'Paint positives require camera observations. Unreviewed, uncertain and occluded regions are unknown.',
        'marks':accepted, 'image_only_marks':uncertain})
    atomic_json(args.output/'camera-review-results.json', {
        'map_sha256':prior_map, 'reviewed':reports, 'heldout_is_training_input':False,
        'training_summary':Counter(row['status'] for row in reports if row['split'] == 'train'),
        'heldout_summary':Counter(row['status'] for row in reports if row['split'] == 'test'),
        'training_world_paint_lines':len(accepted), 'training_image_only_paint_lines':len(uncertain)})
    review_montage(args.output/'painted-camera-examples.jpg', marks, args.expert, args.dataset)
    print(json.dumps({'camera_reviewed_targets':len(reports), 'world_paint_lines':len(accepted),
                      'image_only_paint_lines':len(uncertain),
                      'reprojection_rmse_px':{mark['id']:mark['image_rmse_px'] for mark in marks}}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'expert', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    export(parser.parse_args())
