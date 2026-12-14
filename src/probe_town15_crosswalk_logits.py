"""Record raw crosswalk scores and polygon offsets for the zero-match Town15 sites."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit_town15_element_collection import read_frozen_test
from bev_policy import camera_size
from bev_vector_recordings import temporal_pairs
from cache_town15_perception_routes import Observations
from export_road_context import RoadContext
from grounded_traffic import GroundProjection, GroundedTrafficHead
from town15_fit_cache import atomic_json
from train_joint_bev import load_model
from train_town15_elements import read_route


@torch.inference_mode()
def probe(args):
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    context = RoadContext(args.map.read_text())
    checkpoint = torch.load(args.backbone, map_location='cpu', weights_only=True)
    candidate = torch.load(args.head, map_location='cpu', weights_only=True)
    lock = json.loads(args.lock.read_text())
    if {lock['map_sha256'], candidate['map_sha256']} != {context.map_sha256}:
        raise ValueError('Mismatched Town15 map fingerprints')
    read_frozen_test(args.test, lock)
    published = json.loads(args.published.read_text())
    sites = [name for name, entry in published['per_site'].items()
             if entry['after']['classes']['crosswalk']['targets'] and not entry['after']['classes']['crosswalk']['matched']]
    if set(sites) != {'test-01', 'test-04', 'test-06'}:
        raise ValueError(f'The published set of zero-match sites changed: {sites}')
    learned = load_model(checkpoint).eval().requires_grad_(False)
    head = GroundedTrafficHead.from_checkpoint(candidate).eval()
    args.output.mkdir(exist_ok=False)
    site_records = []
    for site in sites:
        directory = args.test / site
        rig, rows = read_route(directory, context, checkpoint)
        pairs, motion = temporal_pairs({'rows': rows, 'time': [row['sim_time_s'] for row in rows]}, np.arange(len(rows)))
        inputs = Observations(directory, rows, rig, camera_size(checkpoint))
        loader = DataLoader(inputs, batch_size=12, num_workers=3)
        hint = learned.camera_parameters(rig)
        projection = GroundProjection(rig).eval()
        spatial, grounded = [], []
        for rgb, lidar, planes, _ in loader:
            parameters = None if hint is None else hint.expand(len(rgb), -1, -1)
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=args.precision == 'bf16'):
                features, _, _ = learned.encode_spatial_bev(rgb, lidar, camera_calibration=parameters)
            spatial.append(features)
            grounded.append(projection(rgb, planes))
        spatial, grounded = torch.cat(spatial), torch.cat(grounded)
        raw = []
        for start in range(0, len(rows), 12):
            batch = slice(start, start + 12)
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=args.precision == 'bf16'):
                aligned, _ = learned.align_bev_history(spatial[pairs[batch]], None, torch.from_numpy(motion[batch]),
                                                       use_odometry_prior=checkpoint.get('use_odometry_prior', False))
                values = head(grounded[batch], aligned)['crosswalk'].float()
            raw.append(values.numpy())
        raw = np.concatenate(raw)
        if len(raw) != len(rows) or not np.isfinite(raw).all():
            raise ValueError(f'Incomplete inference at {site}')
        np.save(args.output / f'{site}.npy', raw, allow_pickle=False)
        entry = {'site': site, 'frames': [item['frame'] for item in rows]}
        site_records.append(entry)
        print(json.dumps({'site': site, 'frames': len(raw), 'device': 'cpu', 'precision': args.precision}), flush=True)
    atomic_json(args.output / 'manifest.json', {'device': 'cpu', 'precision': args.precision,
                                                'threshold': candidate['thresholds']['crosswalk'],
                                                'sites': site_records,
                                                'head_epoch': candidate['crosswalk_negative_epoch']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('map', 'test', 'lock', 'published', 'backbone', 'head', 'output'):
        parser.add_argument('--' + argument, type=Path, required=True)
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    probe(parser.parse_args())
