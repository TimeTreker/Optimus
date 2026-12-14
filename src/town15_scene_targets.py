"""Perception-only Town15 split and supervision. Future measurements are labels only."""
import argparse
from bisect import bisect_left
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.ops import unary_union
import torch
from torch.utils.data import DataLoader, Dataset

from bev_policy import BEV_SIZE, plane, relative_pose
from vehicle_common import LocalOdometry
from bev_topology import EDGE_OFFSETS
from collect_semantic_sites import SEPARATION_M
from export_road_context import RoadContext
from freespace_head import OCCUPIED, OUTSIDE_ROAD, FREE, SIZE
from freespace_targets import FreespaceTargets, STEP, ORIGIN, GRID
from project_road_camera import mount_matrix
from town15_fit_cache import atomic_json
from train_joint_freespace import digest, SPATIAL_PREFIXES
from train_town15_full_fit import CachedFrames
from train_town15_reviewed_perception import eligible_vectors
from traffic_vectors import SIZE as VECTOR_SIZE, targets_for


VAN_XY = np.array([5.9151387214660645, 1.988406777381897])
EGO_FILTER = 'sprinter-xy-5.915x1.988-v2'


def require_van(meta):
    if (meta['vehicle']['blueprint'] != 'vehicle.sprinter.mercedes'
            or not np.allclose(meta['vehicle']['dimensions_m'][:2],VAN_XY,atol=.005)):
        raise ValueError('The ego exclusion mask requires the recorded Sprinter dimensions')


def ego_cells(rig):
    center = np.asarray(rig['mount']['xyz_m'][:2])
    return (np.abs(GRID-center) < VAN_XY/2).all(axis=-1)


def outside_vehicle(cloud):
    # This rig is centered on the bounding box in XY, so use LiDAR coordinates.
    return cloud[(np.abs(cloud[:,:2]) > VAN_XY/2 + .025).any(axis=-1)]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'checkpoint', 'cache-policy', 'head', 'prior-policy', 'map', 'coverage', 'sites',
                 'paint', 'recordings', 'split', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=48)
    return parser


def read(path):
    return json.loads(path.read_text())


def sensor_motion(rows, *, masks=False):
    """Replace any pose-derived odometry before pairing two timestamps."""
    odom = LocalOdometry()
    cameras = ('front', 'left', 'right', 'rear')
    streams = (*cameras, 'lidar', 'imu')
    if masks:
        streams += tuple('semantic_' + view for view in cameras)
    last_t, last_frame = -np.inf, -1
    for row in rows:
        time, frame = row['sim_time_s'], row['frame']
        if not (time > last_t and frame > last_frame):
            raise ValueError('Non-monotonic or repeated sensor frame')
        for key in streams:
            if not abs(row['capture_times_s'][key] - time) <= .003:
                raise ValueError(f'{key} is not synchronized at frame {frame}')
            if key != 'imu' and Path(row['files'][key]).stem != f'{frame:08d}':
                raise ValueError(f'Wrong {key} file at frame {frame}')
        speed = row['vehicle']['speed_mps']
        gyro = row['imu']['gyro_radps']
        if not np.isfinite([speed, *gyro, *row['imu']['accelerometer_mps2']]).all():
            raise ValueError(f'Invalid vehicle or inertial reading at {frame}')
        row['odom'] = odom.update(time, speed, gyro[2])
        last_t, last_frame = time, frame


def verify_sources(args, dataset):
    cache_model = torch.load(args.cache_policy, map_location='cpu', weights_only=True)
    policy = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if digest(args.cache_policy) != dataset.manifest['checkpoint_sha256']:
        raise ValueError('Spatial cache fingerprint mismatch')
    for key, value in policy['state_dict'].items():
        if key.startswith(SPATIAL_PREFIXES) and not torch.equal(value, cache_model['state_dict'][key]):
            raise ValueError(f'Incompatible precomputed features at {key}')
    held = read(args.paint/'heldout-lock.json')
    protected = []
    for name, lock in held['sites'].items():
        for key in ('manifest', 'samples'):
            path = args.sites/name/('manifest.json' if key == 'manifest' else 'samples.jsonl')
            if digest(path) != lock[key + '_sha256']:
                raise ValueError(f'Changed held-out inputs: {path}')
        if name in policy['trained_routes']:
            raise ValueError(f'Unexpected training route {name}')
        points = [json.loads(line)['label_pose']['xyz_m'][:2] for line in path.read_text().splitlines()]
        protected.append(LineString(points))
    if len(protected) != 6:
        raise ValueError('Six locked sites are required')
    return unary_union(protected)


def fine_returns(cloud, rig):
    """Extra sensor input at the output resolution. Uses only LiDAR and nominal mount."""
    matrix = mount_matrix(rig)
    points = outside_vehicle(cloud)[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
    cells = np.floor((points[:, :2] - ORIGIN) / STEP).astype(int)
    valid = ((cells >= 0) & (cells < SIZE)).all(1)
    ids = cells[valid, 0] * SIZE + cells[valid, 1]
    height = points[valid, 2].clip(-3, 4)
    counts = np.bincount(ids, minlength=SIZE**2)
    lo, hi = np.full(SIZE**2, 5.), np.full(SIZE**2, -5.)
    np.minimum.at(lo, ids, height)
    np.maximum.at(hi, ids, height)
    lo[counts == 0] = hi[counts == 0] = 0
    average = np.bincount(ids, weights=height, minlength=SIZE**2) / np.maximum(1, counts)
    features = np.stack((np.log1p(counts), lo, hi, average)).reshape(4, SIZE, SIZE).astype(np.float16)
    features[:,ego_cells(rig)] = 0
    return features


def dense_lines(lines, subdivisions=20):
    f = np.arange(subdivisions, dtype=np.float32) / subdivisions
    samples = lines[:, :-1, None] + np.diff(lines, axis=1)[:, :, None] * f[None, None, :, None]
    return np.concatenate((samples.reshape(len(lines), (lines.shape[1]-1)*subdivisions, 2), lines[:, -1:]), 1)


def topology_targets(geometry, road):
    target = np.zeros((6, BEV_SIZE, BEV_SIZE), np.uint8)
    target[0] = road.reshape(BEV_SIZE, 2, BEV_SIZE, 2).sum((1, 3)) >= 2
    divider = np.zeros((SIZE, SIZE), np.uint8)
    if not len(geometry):
        return target, divider
    lines = dense_lines(geometry[:, 0])
    cells = np.floor((lines - ORIGIN) / (2 * STEP)).astype(int)
    valid = ((cells >= 0) & (cells < BEV_SIZE)).all(-1)
    target[1, *cells[valid].T] = 1
    a, b = cells[:, :-1], cells[:, 1:]
    for k, delta in enumerate(EDGE_OFFSETS, 2):
        for start, end in ((a, b), (b, a)):
            use = valid[:, :-1] & valid[:, 1:] & ((end-start) == delta).all(-1)
            target[k, *start[use].T] = 1
    # A separate geometric prior for potential dividers, including unpainted stretches.
    # Require two co-directed lanes with a shared interior boundary, away from crop edges.
    if len(lines) >= 2:
        left, right = (dense_lines(geometry[:, k]) for k in (1, 2))
        tangents = np.gradient(lines, axis=1)
        tangents /= np.maximum(1e-6, np.linalg.norm(tangents, axis=-1, keepdims=True))
        neighbors = cKDTree(left.reshape(-1, 2))
        distance, index = neighbors.query(right)
        neighbor = index // left.shape[1]
        agreement = (tangents * tangents.reshape(-1, 2)[index]).sum(-1)
        width = np.linalg.norm(left - right, axis=-1)
        shared = (distance < .22) & (neighbor != np.arange(len(lines))[:, None]) & (agreement > .94) & (width > 2.)
        positions = np.floor((right[shared] - ORIGIN) / STEP).astype(int)
        interior = ((positions >= 1) & (positions < SIZE - 1)).all(1)
        divider[tuple(positions[interior].T)] = 1
    return target, divider


def future_labels(pose, future, labels):
    """Rebin measurements from t+1 s into the current ego frame, keeping unknowns."""
    result = np.full((SIZE, SIZE), 255, dtype=np.uint8)
    if future is None:
        return result
    def rotation(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]])
    measured = np.argwhere(labels > 0)
    future_xy = ORIGIN + (measured + .5) * STEP
    delta = np.array(future['xyz_m'][:2]) - pose['xyz_m'][:2]
    xy = (future_xy @ rotation(future['yaw_rad']).T + delta) @ rotation(pose['yaw_rad'])
    indices = np.floor((xy - ORIGIN) / STEP).astype(int)
    keep = ((indices >= 0) & (indices < SIZE)).all(1)
    result[tuple(indices[keep].T)] = 0
    occupied = labels[tuple(measured.T)] == OCCUPIED
    result[tuple(indices[keep & occupied].T)] = 1
    return result


def reviewed_paint(args, fingerprint):
    previous = read(args.paint/'painted-stop-lines.json')
    current = read(args.paint/'collection-4jk7US/verified-elements.json')
    if any(item['split'] != 'train' or item['map_sha256'] != fingerprint for item in (previous, current)):
        raise ValueError('Paint review provenance mismatch')
    instances = {}
    for item in previous['marks'] + current['painted_stop_lines']:
        if len(item.get('camera_observations', ())) < 2 or not item.get('world'):
            continue
        points = np.array(item['world'])
        if not any(np.linalg.norm(points.mean(0)-other.mean(0)) < .75 for _, other in instances.values()):
            instances[item['id']] = 'stop_line', points
    return instances


class SceneTargets(Dataset):
    def __init__(self, args, cache, context, coverage, protected):
        self.cache = cache
        self.surface = FreespaceTargets(context, coverage)
        self.instances = reviewed_paint(args, context.map_sha256)
        self.centers = torch.stack(plane(VECTOR_SIZE), -1).numpy()
        self.rig = cache.manifest['sensor_rig']
        self.selected = []
        self.rows = {}
        self.folders = {}
        route_ids = cache.arrays['route']
        for route_id in np.unique(route_ids[cache.annotated_frames]):
            name = cache.manifest['routes'][route_id]['route']
            folder = args.recordings/name
            metadata = read(folder/'manifest.json')
            require_van(metadata)
            if (metadata['map_sha256'] != context.map_sha256 or metadata['route']['coverage_split'] != 'train'
                    or metadata['status'] != 'complete' or metadata['collision_events']
                    or metadata['route']['id'] != name or metadata['calibration']['lidar'] != self.rig['lidar']):
                raise ValueError(f'Invalid training source {folder}')
            rows = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
            indices = np.flatnonzero(route_ids == route_id)
            if not np.array_equal(cache.arrays['frame'][indices], [row['frame'] for row in rows]):
                raise ValueError(f'Frame mismatch in {name}')
            sensor_motion(rows)
            previous = cache.arrays['previous'][indices] - indices[0]
            if np.any((previous < 0) | (previous > np.arange(len(rows)))):
                raise ValueError(f'History crosses recording boundary at {name}')
            motion = [relative_pose(rows[prev], row) for prev, row in zip(previous, rows, strict=True)]
            if not np.allclose(cache.arrays['motion'][indices], motion, rtol=1e-5, atol=1e-6):
                raise ValueError(f'Cached odometry deviates from IMU and speed in {name}')
            line = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
            if line.distance(protected) < SEPARATION_M:
                continue
            times = [row['sim_time_s'] for row in rows]
            for index, row in zip(indices, rows, strict=True):
                wanted = row['sim_time_s'] + 1.
                future = bisect_left(times, wanted - .045)
                neighbor = rows[future] if future < len(rows) and abs(times[future]-wanted) < .05 else None
                self.rows[index] = (row, neighbor)
            self.folders[route_id] = folder
        allowed = np.asarray(sorted(self.rows))
        val_routes = read(args.split)['validation_routes']
        valid = np.isin(route_ids[allowed], val_routes)
        rng = np.random.default_rng(4261)
        if args.frames == 0:
            args.frames = int((~valid).sum())
        self.training = np.sort(rng.choice(allowed[~valid], args.frames, replace=False))
        self.validation = np.sort(rng.choice(allowed[valid], args.validation_frames, replace=False))
        self.selected = np.r_[self.training, self.validation]

    def __len__(self):
        return len(self.selected)

    def __getitem__(self, position):
        index = self.selected[position]
        row, future = self.rows[index]
        folder = self.folders[self.cache.arrays['route'][index]]
        layout = self.cache.arrays['lane_geometry'][index, :self.cache.arrays['lane_count'][index]].astype(np.float32)
        _, labels = self.frame_fields(folder, row, future, layout)
        return dict(index=index, **labels)

    def frame_fields(self, folder, row, future, layout):
        def scan(item):
            cloud = np.load(folder/item['files']['lidar'], allow_pickle=False)
            if cloud.ndim != 2 or cloud.shape[1] != 4 or len(cloud) < 300 or not np.isfinite(cloud).all():
                raise ValueError(f"Invalid LiDAR at {folder} frame {item['frame']}")
            # Preserve the original raw branch for compatibility with frozen spatial features.
            # Neither supervised occupied cells nor fine sensor evidence include the ego body.
            state, road, supported = self.surface.label(item['label_pose'], outside_vehicle(cloud), self.rig['lidar'])
            state[ego_cells(self.rig['lidar'])] = 0
            return cloud, state, road, supported
        cloud, state, road, supported = scan(row)
        forecast = np.full_like(state, 255)
        if future:
            _, next_state, _, available = scan(future)
            if available:
                forecast = future_labels(row['label_pose'], future['label_pose'], next_state)
        topology, divider = topology_targets(layout, road)
        stops = eligible_vectors(row, self.rig, self.instances, {'stop_line': 2})
        _, cells, points = targets_for([('stop_line', np.asarray(item['points'])) for item in stops],
                                      self.centers, shapes={'stop_line': 2})
        return cloud, dict(returns=fine_returns(cloud, self.rig['lidar']), state=state, road=road,
                    supported=supported, future=forecast, topology=topology, divider=divider,
                    paint_cells=cells[0], paint_points=points[0])


def prepare(args):
    cache = CachedFrames(args.cache)
    protected = verify_sources(args, cache)
    context = RoadContext(args.map.read_text())
    coverage = read(args.coverage)
    if context.map_sha256 != cache.manifest['map_sha256'] or coverage['map_sha256'] != context.map_sha256:
        raise ValueError('Town15 geometry differs from training')
    source = SceneTargets(args, cache, context, coverage, protected)
    print('eligible routes', len(source.folders), 'total selected', len(source), 'paint instances', len(source.instances))
    loader = DataLoader(source, batch_size=args.batch_size, num_workers=args.workers)
    out = args.output/'labels-v2'
    out.mkdir(exist_ok=True)
    if (out/'split.json').exists():
        raise ValueError('Prepared set exists. Use a fresh output directory.')
    arrays = {}
    count = 0
    for batch in loader:
        for key, tensor in batch.items():
            data = tensor.numpy()
            if key not in arrays:
                arrays[key] = np.lib.format.open_memmap(out/(key+'.npy'), 'w+', dtype=data.dtype,
                                                        shape=(len(source), *data.shape[1:]))
            arrays[key][count:count+len(data)] = data
        count += len(batch['index'])
        if count % (args.batch_size*32) == 0:
            print('prepared', count)
    if not np.array_equal(arrays['index'], source.selected):
        raise ValueError('Supervision order differs from cache')
    exclusion = ego_cells(source.rig['lidar'])
    for start in range(0,count,2048):
        window = slice(start,start+2048)
        if arrays['state'][window][:,exclusion].any() or arrays['returns'][window][:,:,exclusion].any():
            raise ValueError('Ego-vehicle echoes survived the exclusion mask')
    for array in arrays.values():
        array.flush()
    for ids in (slice(0, args.frames), slice(args.frames, None)):
        print('supported, future occupied, divider, paint', int(arrays['supported'][ids].sum()),
              int((arrays['future'][ids]==1).sum()), int(arrays['divider'][ids].sum()),
              int((arrays['paint_cells'][ids]>=0).sum()))
    atomic_json(out/'split.json', dict(training=args.frames, validation=args.validation_frames,
                routes=len(source.folders), checkpoint=digest(args.checkpoint), map=context.map_sha256,
                ego_filter=EGO_FILTER,
                motion='IMU gyro z + vehicle speed, verified against cached motion', max_skew_ms=3,
                min_site_distance_m=SEPARATION_M, paint_instances=len(source.instances),
                training_routes=sorted(set(map(int, cache.arrays['route'][source.training]))),
                validation_routes=sorted(set(map(int, cache.arrays['route'][source.validation])))))


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--frames', type=int, default=16384)
    parser.add_argument('--validation-frames', type=int, default=1200)
    prepare(parser.parse_args())
