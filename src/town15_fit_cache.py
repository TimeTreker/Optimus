"""Cache the frozen spatial encoder and aligned labels for every Town15 training frame."""

import argparse
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from numpy.lib.format import open_memmap
import torch
from torch.utils.data import DataLoader, Dataset, Subset, default_collate

from bev_policy import BEV_SIZE, SECONDS, STATE_SIZE, camera_size, matches_sensor_rig, relative_pose
from export_road_context import RoadContext
from lane_graph_targets import LaneGraphTargets
from town15_element_targets import SHAPES, Town15ElementTargets
from traffic_vectors import MAX_OBJECTS, TrafficVectorHead
from train_bev import Demonstrations, read_sensors
from train_joint_bev import load_model
from train_town15_elements import record_targets


GRAPH_PATHS = ('center', 'left', 'right')


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def training_recordings(base, expert, legacy, map_sha, training_report):
    trained = set(training_report['train_route_ids'])
    if not trained <= set(base['trained_routes']):
        raise ValueError('The checkpoint does not cover the audited training set')
    directories = []
    for path in sorted(expert.glob('expert-*/manifest.json')):
        info = json.loads(path.read_text())
        route = info['route']
        if route['id'] not in trained:
            continue
        if route['coverage_split'] != 'train' or info['map_sha256'] != map_sha:
            raise ValueError(f'Training recording has the wrong map or split: {path}')
        directories.append(path.parent)
    for directory in legacy:
        route = json.loads((directory/'manifest.json').read_text())['route']['id']
        if route not in trained:
            raise ValueError(f'Legacy recording is outside the training set: {directory}')
    recordings = Demonstrations([*legacy, *directories], True, camera_size(base), lazy=True)
    recorded = {item['route'] for item in recordings.routes}
    if recorded != trained:
        raise ValueError(f'Available recordings differ from the audited split: missing {sorted(trained - recorded)}, extra {sorted(recorded - trained)}')
    if not matches_sensor_rig(recordings.calibration, base):
        raise ValueError('Training recordings differ from the checkpoint sensor rig')
    return recordings


class SpatialFrames(Dataset):
    def __init__(self, recordings, elements, graph, centers, kinds, queries):
        self.recordings = recordings
        self.elements = elements
        self.graph = graph
        self.centers = centers
        self.kinds = kinds
        self.kind_indices = [tuple(SHAPES).index(kind) for kind in kinds]
        self.queries = queries

    def __len__(self):
        return len(self.recordings)

    def __getitem__(self, index):
        episode_id, current = self.recordings.indices[index]
        episode = self.recordings.episodes[episode_id]
        row = episode['rows'][current]
        prior = self.recordings.previous_frame(episode, current)
        rgb, lidar = read_sensors(episode['directory'], row, self.recordings.calibration, True,
                                  self.recordings.image_size)
        action, path, valid, weight, _ = self.recordings.driving_targets(episode, current)
        annotated = 'label_pose' in row
        reference = self.elements.frame(row) if annotated else []
        _, cells, offsets, styles = record_targets(reference, self.centers)
        layout = np.zeros((self.queries, 3, self.graph.points, 2), dtype=np.float16)
        links = np.zeros((2, self.queries, self.queries), dtype=bool)
        junction = np.zeros(self.queries, dtype=bool)
        lane_count = 0
        if annotated:
            graph = self.graph(row['label_pose'])
            lane_count = len(graph['center'])
            if lane_count > self.queries:
                raise ValueError(f'Lane query limit exceeded at recording row {index}')
            for i, key in enumerate(GRAPH_PATHS):
                layout[:lane_count, i] = graph[key].numpy()
            for i, key in enumerate(('known', 'edges')):
                links[i, :lane_count, :lane_count] = graph[key].numpy()
            junction[:lane_count] = graph['junction'].numpy()
        result = {
            'lidar': lidar, 'previous': index - current + prior, 'frame': row['frame'], 'route': episode_id,
            'state': episode['state'][current], 'motion': relative_pose(episode['rows'][prior], row),
            'action': action, 'path': path, 'valid': valid, 'weight': weight, 'annotated': annotated,
            'cells': cells[self.kind_indices], 'points': offsets[self.kind_indices], 'styles': styles[self.kind_indices],
            'lane_count': lane_count, 'lane_geometry': layout, 'lane_links': links, 'junction': junction,
            'class_counts': np.asarray([sum(label['kind'] == kind for label in reference) for kind in self.kinds], dtype=np.uint16),
        }
        return rgb, result, reference


def spatial_collate(batch):
    rgb, fields, references = zip(*batch, strict=True)
    return default_collate(rgb), default_collate(fields), references


def cache_arrays(directory, frames, kinds, queries, points, mode):
    specifications = {
        'bev': ('f2', (24, BEV_SIZE, BEV_SIZE)), 'detail': ('f2', (12, 2*BEV_SIZE, 2*BEV_SIZE)),
        'lidar': ('f2', (5, BEV_SIZE, BEV_SIZE)), 'previous': ('i4', ()), 'frame': ('i8', ()), 'route': ('i2', ()),
        'state': ('f4', (STATE_SIZE,)), 'motion': ('f4', (3,)), 'action': ('f4', (3,)),
        'path': ('f4', (len(SECONDS), 3)), 'valid': ('?', (len(SECONDS),)), 'weight': ('f4', ()), 'annotated': ('?', ()),
        'cells': ('i2', (len(kinds), MAX_OBJECTS)), 'styles': ('i1', (len(kinds), MAX_OBJECTS)),
        'points': ('f2', (len(kinds), MAX_OBJECTS, max(SHAPES.values()), 2)),
        'class_counts': ('u2', (len(kinds),)), 'lane_count': ('u1', ()),
        'lane_geometry': ('f2', (queries, 3, points, 2)), 'lane_links': ('?', (2, queries, queries)),
        'junction': ('?', (queries,)), 'reference_offset': ('i8', ()),
    }
    return {name: open_memmap(directory/f'{name}.npy', mode=mode, dtype=dtype, shape=(frames, *shape))
            for name, (dtype, shape) in specifications.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'map', 'coverage', 'expert', 'output', 'training-report'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--legacy', nargs='*', type=Path, default=[])
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('Expected a positive batch size and nonnegative workers')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    args.output.mkdir(parents=True, exist_ok=True)
    progress = args.output/'cache-progress.json'
    checkpoint_sha = sha256(args.checkpoint.read_bytes()).hexdigest()
    base = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    coverage = json.loads(args.coverage.read_text())
    context = RoadContext(args.map.read_text())
    if context.map_sha256 != coverage['map_sha256']:
        raise ValueError('Map does not match the audited Town15 coverage')
    training_report = json.loads(args.training_report.read_text())
    recordings = training_recordings(base, args.expert, args.legacy, context.map_sha256, training_report)
    elements = Town15ElementTargets(context, coverage=coverage)
    kinds = [kind for kind, count in elements.inventory.items() if count]
    graph_config = base['directed_lane_graph']['config']
    queries, points = graph_config['queries'], graph_config['points']
    graph = LaneGraphTargets(context, points, coverage=coverage)
    traffic = TrafficVectorHead.from_checkpoint(base['traffic_vectors']['heads'][0])
    dataset = SpatialFrames(recordings, elements, graph, traffic.centers.numpy(), kinds, queries)
    identity = {'checkpoint_sha256': checkpoint_sha, 'map_sha256': context.map_sha256, 'frames': len(dataset),
                'routes': recordings.routes, 'classes': kinds, 'queries': queries, 'points': points,
                'sensor_rig': recordings.calibration}
    if progress.exists():
        state = json.loads(progress.read_text())
        if state['identity'] != identity:
            raise ValueError('Existing cache has different weights, recordings, or annotations')
    else:
        state = {'identity': identity, 'cached_frames': 0, 'reference_bytes': 0}
    if state['cached_frames'] == len(dataset) and (args.output/'manifest.json').is_file():
        print(json.dumps({'cache_complete': True, 'frames': len(dataset)}), flush=True)
        return
    arrays = cache_arrays(args.output, len(dataset), kinds, queries, points, 'r+' if progress.exists() else 'w+')
    if not progress.exists():
        (args.output/'reference.jsonl').touch(exist_ok=False)
        atomic_json(progress, state)

    model = load_model(base).to(args.device).eval()
    model.image.cpu_bf16 = args.device == 'cpu'
    calibration = model.camera_parameters(recordings.calibration)
    at = state['cached_frames']
    loader = DataLoader(Subset(dataset, range(at, len(dataset))), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=args.device == 'cuda', collate_fn=spatial_collate)
    started = time.monotonic()
    print(json.dumps({'eligible_frames': len(dataset), 'routes': len(recordings.routes), 'cache_start': at}), flush=True)
    with torch.inference_mode(), (args.output/'reference.jsonl').open('r+b') as reference_file:
        reference_file.truncate(state['reference_bytes'])
        reference_file.seek(state['reference_bytes'])
        for batch, (rgb, fields, references) in enumerate(loader, 1):
            end = at + len(rgb)
            lidar = fields['lidar'].to(args.device, non_blocking=True)
            hints = None if calibration is None else calibration.expand(len(rgb), -1, -1)
            bev, detail, _ = model.encode_spatial_bev(rgb.to(args.device, non_blocking=True), lidar,
                                                      return_detail=True, camera_calibration=hints)
            arrays['bev'][at:end] = bev.half().cpu().numpy()
            arrays['detail'][at:end] = detail.half().cpu().numpy()
            for name, tensor in fields.items():
                arrays[name][at:end] = tensor.numpy()
            for index, labels in enumerate(references, at):
                arrays['reference_offset'][index] = reference_file.tell()
                reference_file.write((json.dumps(labels, separators=(',', ':'))+'\n').encode())
            at = end
            if batch % 128 == 0 or at == len(dataset):
                reference_file.flush()
                for array in arrays.values():
                    array.flush()
                count = at - state['cached_frames']
                atomic_json(progress, {'identity': identity, 'cached_frames': at, 'reference_bytes': reference_file.tell()})
                print(json.dumps({'cached_frames': at, 'total': len(dataset),
                                  'frames_per_second': round(count/(time.monotonic()-started), 1)}), flush=True)
    totals = arrays['class_counts'].sum(axis=0)
    manifest = {**identity, 'map_labeled_frames': int(arrays['annotated'].sum()),
                'targets': dict(zip(kinds, map(int, totals), strict=True)),
                'footprint_bytes': sum(path.stat().st_size for path in args.output.glob('*.npy'))}
    atomic_json(args.output/'manifest.json', manifest)
    print(json.dumps({'cache_complete': True, 'frames': len(dataset),
                      'map_labeled_frames': manifest['map_labeled_frames'], 'targets': manifest['targets']}), flush=True)


if __name__ == '__main__':
    main()
