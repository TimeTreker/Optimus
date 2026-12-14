"""Export camera and BEV comparisons as a standalone recording viewer."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from project_road_camera import camera_projection, ground_plane, mount_matrix


def road_surface(cloud, lidar):
    mount = mount_matrix(lidar)
    ego = cloud[:, :3] @ mount[:3, :3].T + mount[:3, 3]
    x, y, z = ego.T
    road = ego[(x > 1.5) & (x < 14.) & (abs(y) < 3.8) & (abs(z) < 1.5)]
    try:
        return ground_plane(road, minimum=24)
    except ValueError:
        return np.array([0., 0., np.median(road[:, 2]) if len(road) else 0.])


def pack_vectors(vectors, camera, plane):
    packed = []
    dimensions = [int(camera['attributes'][f'image_size_{axis}']) for axis in 'xy']
    for record in vectors:
        points = np.array(record['points'])
        up = points @ plane[:2] + plane[2]
        projection = camera_projection(np.eye(4), {}, camera, [(np.column_stack((points, up)), record)])
        traces = [(np.asarray(part['points_px']) / dimensions).round(4).tolist()
                  for part in projection['features']]
        packed.append({'kind':record['kind'], 'points':points.round(2).tolist(), 'image':traces})
    return packed


def photo_source(path):
    content = BytesIO()
    with Image.open(path) as photo:
        image = photo.convert('RGB')
    image.thumbnail((384, 216), Image.Resampling.LANCZOS)
    image.save(content, 'JPEG', quality=69, optimize=True)
    return 'data:image/jpeg;base64,' + b64encode(content.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--compare-replay', type=Path, help='Include both heads from the preceding training stage')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text())
    previous = json.loads(args.compare_replay.read_text()) if args.compare_replay else None
    result = {}
    for split, frames in replay.items():
        views, rigs = [], {}
        earlier = previous[split] if previous is not None else [None] * len(frames)
        for entry, before in zip(frames, earlier, strict=True):
            site, name, row = entry['site'], entry['camera'], entry['row']
            if before is not None and (any(entry[key] != before[key] for key in ('site', 'camera', 'frame'))
                                       or entry['expected'] != before['expected']):
                raise ValueError(f'Comparison frames or reference geometry differ at {site}/{entry["frame"]}')
            directory = args.collection / split / site
            if site not in rigs:
                rigs[site] = json.loads((directory / 'manifest.json').read_text())['calibration']
            calib = rigs[site]
            camera = calib[name]
            photo = photo_source(directory / row['files'][name])
            cloud = np.load(directory / row['files']['lidar'], allow_pickle=False)
            surface = road_surface(cloud, calib['lidar'])
            projected_ref = pack_vectors(entry['expected'], camera, surface)
            size = [int(camera['attributes'][f'image_size_{axis}']) for axis in 'xy']
            for label, projected in zip(entry['expected'], projected_ref, strict=True):
                approved = [mark for mark in entry['supported'] if mark['reference'] == label]
                same_camera = next((mark for mark in approved if mark['camera'] == name), None)
                if same_camera:
                    projected['image'] = [(np.asarray(same_camera['points_px']) / size).round(4).tolist()]
            predictions = dict(entry['model'])
            if before is not None:
                predictions.update({f'{model}_before':before['model'][model] for model in ('original_loss','geometry')})
            models = {model:{mode:pack_vectors(vectors, camera, surface) for mode, vectors in modes.items()}
                      for model, modes in predictions.items()}
            views.append({'site':site, 'frame':entry['frame'], 'camera':name, 'photo':photo,
                          'reference':projected_ref, 'models':models})
        result[split] = views
    template = Path(__file__).with_name('marking_geometry_viewer.html').read_text()
    payload = json.dumps(result, separators=(',', ':'), allow_nan=False).replace('<','\\u003c')
    with args.output.open('x') as stream:
        stream.write(template.replace('%%REPLAY%%', payload))


if __name__ == '__main__':
    main()
