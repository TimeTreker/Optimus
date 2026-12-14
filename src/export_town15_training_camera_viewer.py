"""Export the same Town15 training frames with BEV and original-camera overlays."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon, box
import torch

from project_road_camera import camera_projection, ground_plane, mount_matrix, transform
from train_town15_full_fit import CachedFrames, RecordedImages, replay_indices


def ordered_pairs(before, after, dataset):
    previous, following = (directory / 'viewer-frames.jsonl' for directory in (before, after))
    if not np.array_equal(replay_indices(dataset, previous), replay_indices(dataset, following)):
        raise ValueError('Expected both checkpoints on the same recorded training frames in the same order')
    with previous.open() as a, following.open() as b:
        for start, end in zip(map(json.loads, a), map(json.loads, b), strict=True):
            for key in ('index', 'frame', 'route', 'reference', 'reference_graph'):
                if start[key] != end[key]:
                    raise ValueError(f'The two replay records disagree on {key} in frame {start["frame"]}')
            yield start, end


class RoadElevation:
    def __init__(self, cloud, lidar, heading_from_ego):
        heading_from_lidar = heading_from_ego @ mount_matrix(lidar)
        points = cloud[:, :3] @ heading_from_lidar[:3, :3].T + heading_from_lidar[:3, 3]
        x, y, z = points.T
        nearby = points[(x > 1.5) & (x < 14.) & (abs(y) < 3.8) & (abs(z) < 1.5)]
        self.fallback = False
        try:
            self.plane = ground_plane(nearby, minimum=24)
        except ValueError:
            self.plane = np.array([0., 0., np.median(nearby[:, 2]) if len(nearby) else 0.])
            self.fallback = True
        residual = z - (points[:, :2] @ self.plane[:2] + self.plane[2])
        candidates = (x > -.5) & (x < 30.) & (abs(y) < 18.) & (residual > -.8) & (residual < .45)
        ground = points[candidates, :2]
        values = residual[candidates]
        if len(ground):
            # Use the lower return in each voxel to reduce raised surface and vehicle returns.
            sorted_by_height = np.argsort(values)
            _, first = np.unique(np.floor(ground[sorted_by_height] / .65), axis=0, return_index=True)
            retained = sorted_by_height[first]
            self.tree = cKDTree(ground[retained])
            self.residual = np.clip(values[retained], -.35, .35)
        else:
            self.tree = None

    def __call__(self, xy):
        z = xy @ self.plane[:2] + self.plane[2]
        if self.tree is not None:
            distance, index = self.tree.query(xy, k=min(6, self.tree.n))
            distance, index = distance.reshape(len(xy), -1), index.reshape(len(xy), -1)
            weights = np.maximum(0., 1. - distance / 3.) ** 2
            # Shrink sparse corrections toward the local plane.
            z = z + (self.residual[index] * weights).sum(1) / (.45 + weights.sum(1))
        return z


def subdivide(xy):
    pieces = [np.linspace(start, end, max(1, int(np.ceil(np.linalg.norm(end - start)))), endpoint=False)
              for start, end in zip(xy[:-1], xy[1:])]
    return np.concatenate([*pieces, xy[-1:]])


class CameraOverlay:
    def __init__(self, cloud, rig, *, pitch_deg, roll_deg):
        self.heading_from_ego = transform([0, 0, 0], pitch_deg=pitch_deg, roll_deg=roll_deg)
        self.camera = rig['front']
        self.elevation = RoadElevation(cloud, rig['lidar'], self.heading_from_ego)

    @classmethod
    def from_recording(cls, row, rig, directory):
        pose = row['label_pose']
        cloud = np.load(directory / row['files']['lidar'], allow_pickle=False)
        return cls(cloud, rig, pitch_deg=pose.get('pitch_deg', 0), roll_deg=pose.get('roll_deg', 0))

    def project(self, points, geometry='LineString'):
        if len(points) < (1 if geometry == 'Point' else 2):
            return []
        xy = np.asarray(points, dtype=np.float64)[:, :2]
        if geometry != 'Point':
            xy = subdivide(xy)
        xyz = np.column_stack((xy, self.elevation(xy)))
        result = camera_projection(self.heading_from_ego, {}, self.camera, [(xyz, {'geometry': geometry})])
        return [item['points_px'] for item in result['features']]


def vectors(items, overlay=None):
    rows = []
    for item in items:
        geometry = item['geometry']
        if overlay and geometry == 'Point':
            continue
        paths = (overlay.project(item['points'], geometry) if overlay else
                 [np.asarray(item['points']).round(2).tolist()])
        rows.extend({'kind':item['kind'], 'geometry':geometry, 'style':item.get('style'), 'points':path} for path in paths)
    return rows


def lanes(graph, reference, overlay=None):
    if reference:
        paths = [list(sides) for sides in zip(graph['center'], graph['left'], graph['right'], strict=True)]
        pairs = [(start, end) for start, row in enumerate(graph['edges']) for end, value in enumerate(row) if value]
    else:
        ids = {lane['id']: index for index, lane in enumerate(graph['lanes'])}
        paths = [[lane[key] for key in ('center', 'left', 'right')] for lane in graph['lanes']]
        pairs = [(ids[edge['from']], ids[edge['to']]) for edge in graph['successors']]

    def trim(path):
        return overlay.project(path) if overlay else [np.asarray(path).round(2).tolist()]

    centers = [piece for center, _, _ in paths for piece in trim(center)]
    boundaries = [] if overlay else [piece for _, left, right in paths for path in (left, right) for piece in trim(path)]
    connections = [piece for start, end in pairs for piece in trim(paths[start][0][-2:] + paths[end][0][:2])]
    return {'centers':centers, 'boundaries':boundaries, 'connections':connections}


def panel(elements, graph, path, *, reference=False, overlay=None):
    trajectory = []
    if path:
        local_path = [[0., 0.], *[[round(x, 2), round(y, 2)] for x, y, *_ in path]]
        trajectory = overlay.project(local_path) if overlay else [local_path]
    return {'elements':vectors(elements, overlay), 'graph':lanes(graph, reference, overlay),
            'path':trajectory}


def largest_camera_examples(frames):
    largest = {}
    for index, frame in enumerate(frames):
        window = box(0, 0, *frame['size'])
        for row in frame['camera'][0]['elements']:
            if row['geometry'] == 'Polygon':
                footprint = Polygon(row['points']).buffer(0).intersection(window).area
            else:
                footprint = LineString(row['points']).intersection(window).length
            kind = row['kind']
            if footprint > largest.get(kind, (0., 0))[0]:
                largest[kind] = (footprint, index)
    return {kind:index for kind, (_, index) in largest.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('before', 'after', 'cache', 'recordings', 'training-report', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--legacy-recordings', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    torch.set_num_threads(4)
    dataset = CachedFrames(args.cache)
    baseline = torch.load(args.before / 'policy.pt', map_location='cpu', weights_only=True)
    recorded = RecordedImages(dataset, baseline, args).recordings
    before_report, after_report = (json.loads((path / 'report.json').read_text()) for path in (args.before, args.after))
    if before_report['routes'] != after_report['routes'] or after_report['routes'] != dataset.manifest['routes']:
        raise ValueError('The viewer requires one common training split')
    for report in (before_report, after_report):
        results = report['all_training_frames']
        if not report['training_only'] or results['frames'] != dataset.frames:
            raise ValueError('The viewer requires a complete score on that training split')
    args.output.mkdir(exist_ok=False)
    (args.output / 'images').mkdir()
    frames, flat_fallbacks = [], 0
    for old, new in ordered_pairs(args.before, args.after, dataset):
        episode, position = recorded.indices[old['index']]
        capture = recorded.episodes[episode]
        row = capture['rows'][position]
        rig = recorded.calibration
        if row['frame'] != old['frame'] or episode != old['route']:
            raise ValueError('An image frame was paired with a different prediction')
        image_path = capture['directory'] / row['files']['front']
        with Image.open(image_path) as photo:
            image_size = list(photo.size)
            photo.verify()
        if image_size != [int(rig['front']['attributes'][f'image_size_{axis}']) for axis in 'xy']:
            raise ValueError(f'Unexpected native camera dimensions for {image_path}')
        name = f'images/{len(frames):03}.jpg'
        copyfile(image_path, args.output / name)
        overlay = CameraOverlay.from_recording(row, rig, capture['directory'])
        flat_fallbacks += overlay.elevation.fallback
        datasets = [(old['reference'], old['reference_graph'], []),
                    (old['model'], old['graph'], old['trajectory']), (new['model'], new['graph'], new['trajectory'])]
        def view(camera):
            return [panel(*parts, reference=index == 0, overlay=camera) for index, parts in enumerate(datasets)]
        frames.append({'frame':old['frame'], 'index':old['index'],'route':recorded.routes[episode]['route'],
                       'image':name, 'size':image_size, 'bev':view(None), 'camera':view(overlay)})
    scores = []
    for report in (before_report, after_report):
        results = report['all_training_frames']
        scores.append({'epoch':report['selected_epoch'],
                       'map_epoch':report.get('map_epoch', report['selected_epoch']),
                       'elements':{kind:row['f1'] for kind,row in results['map']['classes'].items()},
                       'successors':results['directed_lane_graph']['successor_f1']})
    examples = largest_camera_examples(frames)
    payload = {'frames':frames, 'scores':scores, 'initial':examples.get('crosswalk', 0),
               'camera_examples':examples, 'flat_fallbacks':int(flat_fallbacks)}
    (args.output / 'replay.json').write_text(json.dumps(payload,separators=(',', ':'),allow_nan=False))
    copyfile(Path(__file__).with_name('town15_training_camera_viewer.html'), args.output / 'index.html')
    print(json.dumps({'frames':len(frames), 'front_camera_flat_fallbacks':int(flat_fallbacks),
                      'epochs':[score['epoch'] for score in scores]}), flush=True)


if __name__ == '__main__':
    main()
