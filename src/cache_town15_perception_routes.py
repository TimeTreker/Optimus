"""Cache frozen TemporalBEV context and ground-view camera features for reviewed routes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bev_policy import camera_size, lidar_grid
from bev_vector_recordings import temporal_pairs
from export_road_context import RoadContext
from grounded_traffic import GroundProjection, estimate_surface
from town15_fit_cache import atomic_json
from train_bev import read_camera_images
from train_joint_bev import load_model
from train_town15_elements import read_route


class Observations(Dataset):
    def __init__(self, directory, rows, rig, image_size):
        self.directory, self.rows, self.rig, self.image_size = directory, rows, rig, image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        lidar = self.rig['lidar']
        cloud = np.load(self.directory / row['files']['lidar'], allow_pickle=False)
        surface, fitted = estimate_surface(cloud, lidar)
        return (read_camera_images(self.directory, row, self.image_size),
                lidar_grid(cloud, lidar['mount']), surface, fitted)


@torch.inference_mode()
def cache(args):
    torch.set_num_threads(4 if args.device == 'cuda' else 8)
    torch.set_num_interop_threads(1)
    context = RoadContext(args.map.read_text())
    plan = json.loads((args.collection / 'plan.json').read_text())
    audit = json.loads((args.collection / 'capture-audit.json').read_text())
    if not (context.map_sha256 == plan['map_sha256'] == audit['map_sha256']) or audit['missing_routes']:
        raise ValueError('Expected the complete, audited Town15 route collection')
    routes = {site['expert_route_id']: site['id'] for site in plan['sites'] if site['split'] == 'train'}
    if len(routes) != 26 or set(routes.values()) != audit['verified_routes'].keys():
        raise ValueError('Expected the 26 verified training routes')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_model(checkpoint).eval().requires_grad_(False).to(args.device)
    args.output.mkdir(exist_ok=False)
    capacity = sum(route['frames'] for route in audit['verified_routes'].values())
    ground_array = shared_array = None
    history, start = [], 0
    for route, site in sorted(routes.items()):
        folder = args.collection / 'captures/train' / route
        manifest = json.loads((folder / 'manifest.json').read_text())
        if manifest['route']['id'] != route or manifest['route']['coverage_split'] != 'train':
            raise ValueError(f'Unexpected route {folder}')
        rig, rows = read_route(folder, context, checkpoint)
        if len(rows) != audit['verified_routes'][site]['frames']:
            raise ValueError(f'Unexpected sample count in {folder}')
        loader = DataLoader(Observations(folder, rows, rig, camera_size(checkpoint)), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=args.device == 'cuda')
        projection = GroundProjection(rig).to(args.device)
        hint = model.camera_parameters(rig)
        spatial, valid_surfaces = [], 0
        used = 0
        for rgb, lidar, planes, fitted in loader:
            rgb, lidar, planes = (value.to(args.device, non_blocking=True) for value in (rgb, lidar, planes))
            parameters = None if hint is None else hint.expand(len(rgb), -1, -1)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                bev, _, _ = model.encode_spatial_bev(rgb, lidar, camera_calibration=parameters)
            spatial.append(bev)
            ground = projection(rgb, planes).half().cpu().numpy()
            if ground_array is None:
                ground_array = np.lib.format.open_memmap(args.output / 'ground.npy', mode='w+', dtype=np.float16,
                                                        shape=(capacity, *ground.shape[1:]))
            ground_array[start + used:start + used + len(ground)] = ground
            used += len(ground)
            valid_surfaces += int(fitted.sum())
        spatial = torch.cat(spatial)
        pairs, delta = temporal_pairs({'time': [row['sim_time_s'] for row in rows], 'rows': rows}, np.arange(len(rows)))
        for offset in range(0, len(rows), args.batch_size):
            block = slice(offset, offset + args.batch_size)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                shared, _ = model.align_bev_history(
                    spatial[pairs[block]], None, torch.from_numpy(delta[block]).to(args.device),
                    use_odometry_prior=checkpoint.get('use_odometry_prior', False))
            shared = shared.half().cpu().numpy()
            if shared_array is None:
                shared_array = np.lib.format.open_memmap(args.output / 'shared.npy', mode='w+', dtype=np.float16,
                                                        shape=(capacity, *shared.shape[1:]))
            shared_array[start + offset:start + offset + len(shared)] = shared
        history.append({'route': route, 'frames': len(rows), 'start': start, 'fitted_lidar_planes': valid_surfaces})
        start += len(rows)
        print(json.dumps({**history[-1], 'cached': start, 'total': capacity}), flush=True)
    if start != capacity:
        raise ValueError('Incomplete feature cache')
    ground_array.flush()
    shared_array.flush()
    atomic_json(args.output / 'manifest.json', {'map_sha256': context.map_sha256, 'frames': capacity,
                                                'checkpoint': str(args.checkpoint), 'device': args.device,
                                                'routes': history})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('map', 'collection', 'checkpoint', 'output'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    cache(parser.parse_args())
