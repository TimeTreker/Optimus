"""Reconstruct a physically reviewed stop line from posed camera observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

from export_town15_painted_stops import camera_model, project
from export_town15_training_camera_viewer import RoadElevation
from project_road_camera import transform
from town15_fit_cache import atomic_json


def initial_endpoint(cameras, pixels):
    normal, rhs = [], []
    for (inverse, principal, focal), xy in zip(cameras, pixels, strict=True):
        rotation = inverse[:3, :3]
        origin = -rotation.T @ inverse[:3, 3]
        local = np.array([1., *(xy - principal) / focal * [1., -1.]])
        ray = rotation.T @ local
        ray /= np.linalg.norm(ray)
        orthogonal = np.eye(3) - np.outer(ray, ray)
        normal.append(orthogonal)
        rhs.append(orthogonal @ origin)
    return np.linalg.lstsq(np.concatenate(normal), np.concatenate(rhs), rcond=None)[0]


def ground_error(world, row, calibration, directory):
    pose = row['label_pose']
    origin = np.asarray(pose['xyz_m'])
    yaw = pose['yaw_rad']
    c, s = np.cos(yaw), np.sin(yaw)
    horizontal = (world[:,:2] - origin[:2]) @ np.array([[c, -s], [s, c]])
    rotation = transform([0, 0, 0], pitch_deg=pose['pitch_deg'], roll_deg=pose['roll_deg'])
    surface = RoadElevation(np.load(directory/row['files']['lidar'], allow_pickle=False),
                            calibration['lidar'], rotation)
    if surface.fallback:
        return None
    return float(np.max(np.abs(world[:,2] - origin[2] - surface(horizontal))))


def fit_mark(run, planned, reviewed, map_hash):
    directory = run/'captures/train'/reviewed['route']
    manifest = json.loads((directory/'manifest.json').read_text())
    if (reviewed['route'] not in planned or manifest['status'] != 'complete'
            or manifest['map_sha256'] != map_hash or manifest['route']['coverage_split'] != 'train'):
        raise ValueError('A painted label must come from a completed training recording')
    rows = {row['frame']:row for row in map(json.loads, (directory/'samples.jsonl').read_text().splitlines())}
    calibration = manifest['calibration']
    cameras, manual, evidence = [], [], []
    for item in reviewed['observations']:
        row, name = rows[item['frame']], item['camera']
        cameras.append(camera_model(row, calibration[name]))
        manual.append(np.asarray(item['points_px'], dtype=float))
        evidence.append({**item, 'image':row['files'][name]})
    manual = np.stack(manual)
    if len({item['frame'] for item in evidence}) < 2:
        raise ValueError('Two distinct camera times are required')
    initial = np.stack([initial_endpoint(cameras, manual[:, i]) for i in range(2)])

    def error(coordinates):
        points = coordinates.reshape(2,3)
        return np.stack([project(points, camera) for camera in cameras]).ravel() - manual.ravel()

    solution = least_squares(error, initial.ravel(), loss='soft_l1', f_scale=2.)
    world = solution.x.reshape(2,3)
    rmse = float(np.sqrt(np.mean(error(solution.x)**2)))
    length = float(np.linalg.norm(world[1] - world[0]))
    agreement = [ground_error(world, rows[item['frame']], calibration, directory) for item in evidence]
    agreement = [item for item in agreement if item is not None]
    if not solution.success or rmse > 3. or not 1.5 <= length <= 8. or not agreement or np.median(agreement) > .45:
        raise ValueError(f'Painted geometry needs another camera review: {rmse=:.2f}, {length=:.2f}, {agreement=}')
    for camera, record in zip(cameras, evidence, strict=True):
        record['fitted_pixels'] = project(world, camera).round(2).tolist()
    return {'id':reviewed['id'], 'kind':'stop_line', 'geometry':'LineString', 'route':reviewed['route'],
            'search_candidate':reviewed['search_candidate'], 'source':'multi-view camera paint endpoints',
            'world':world.round(4).tolist(), 'length_m':round(length,3), 'image_rmse_px':round(rmse,3),
            **({'appearance_note':reviewed['appearance_note']} if 'appearance_note' in reviewed else {}),
            'lidar_ground_median_error_m':round(float(np.median(agreement)),3), 'camera_observations':evidence}


def evidence_image(run, mark, output):
    directory = run/'captures/train'/mark['route']
    photos = Image.new('RGB', (960, 292 * len(mark['camera_observations'])), '#eeeef0')
    title = ImageDraw.Draw(photos)
    for index, item in enumerate(mark['camera_observations']):
        with Image.open(directory/item['image']) as source:
            rgb = source.convert('RGB')
        overlay = rgb.copy()
        ImageDraw.Draw(overlay).line(list(map(tuple, item['fitted_pixels'])), fill='#ffcf45', width=3)
        y = index*292
        title.text((8,y+5), f"{mark['route']} · frame {item['frame']}", fill='#263749')
        title.text((488,y+5), 'Reconstructed painted stop line', fill='#263749')
        photos.paste(rgb, (0,y+22))
        photos.paste(overlay, (480,y+22))
    photos.save(output, quality=93)


def main(run):
    plan = json.loads((run/'plan.json').read_text())
    review = json.loads((run/'paint-endpoint-review.json').read_text())
    planned = {site['expert_route_id'] for site in plan['sites'] if site['split'] == 'train'}
    marks = [fit_mark(run, planned, item, plan['map_sha256']) for item in review['marks']]
    atomic_json(run/'observed-painted-stops.json', {
        'map_sha256':plan['map_sha256'], 'split':'train', 'coordinates':'CARLA world xyz in metres',
        'source':'original synchronized RGB; road-height sanity check uses same-frame LiDAR', 'marks':marks})
    for index, mark in enumerate(marks, 1):
        evidence_image(run, mark, run/f'painted-stop-camera-evidence-{index:02d}.jpg')
        print(json.dumps({key:value for key,value in mark.items() if key != 'camera_observations'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    main(parser.parse_args().run)
