"""Compare driving decoders on the same recorded Town15 sensor inputs and expert targets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from bev_policy import camera_size, matches_sensor_rig
from town15_fit_cache import atomic_json
from train_bev import Demonstrations
from train_joint_bev import load_model
from train_town15_drive_decoder import measure


@torch.inference_mode()
def capture(args, checkpoint):
    observations = Demonstrations([args.route], checkpoint['use_camera'], camera_size(checkpoint), lazy=True)
    if len(observations.routes) != 1 or not matches_sensor_rig(observations.calibration, checkpoint):
        raise ValueError('The recorded route does not match the Town15 policy sensor rig')
    route = observations.routes[0]['route']
    if route in checkpoint['trained_routes']:
        raise ValueError('Drive replay must come from a route outside the decoder training cache')
    model = load_model(checkpoint).eval()
    if model.image_encoder_config:
        model.image.cpu_bf16 = True
    hints = model.camera_parameters(observations.calibration)
    batches = [[], [], [], [], [], [], []]
    for image, lidar, motion, state, action, path, valid, weight, _ in DataLoader(
            observations, batch_size=args.batch_size, num_workers=4):
        shared = model.encode_bev(image, lidar, motion, camera_calibration=hints,
                                  use_odometry_prior=checkpoint.get('use_odometry_prior', False))
        scene, speed = model.drive_features(shared, lidar, state)
        for group, values in zip(batches, (scene, speed, state, action, path, valid, weight), strict=True):
            if values is not None:
                group.append(values.cpu())
    values = [torch.cat(group) if group else None for group in batches]
    return route, tuple(values[:3]), tuple(values[3:])


def main(args):
    torch.set_num_threads(args.threads)
    checksum = sha256(args.initial.read_bytes()).hexdigest()
    initial = torch.load(args.initial, map_location='cpu', weights_only=True)
    args.output.mkdir(exist_ok=True)
    cache = args.output / 'replay-features.pt'
    if cache.is_file():
        replay = torch.load(cache, map_location='cpu', weights_only=True)
        if replay['checksum'] != checksum or replay['source'] != str(args.route):
            raise ValueError('The replay cache belongs to another model or recorded route')
    else:
        route, inputs, targets = capture(args, initial)
        replay = {'route': route, 'source': str(args.route), 'checksum': checksum, 'inputs': inputs, 'targets': targets}
        temporary = cache.with_suffix('.partial')
        torch.save(replay, temporary)
        temporary.replace(cache)
    ids = torch.arange(len(replay['inputs'][0]))
    output = {'route': replay['route'], 'frames': len(ids), 'mode': 'recorded expert replay',
              'before': measure(load_model(initial).eval(), replay['inputs'], replay['targets'], ids)}
    if args.candidate is not None:
        updated = torch.load(args.candidate, map_location='cpu', weights_only=True)
        mutable = ('condition.', 'head.', 'speed_head.')
        if any(not torch.equal(value, updated['state_dict'][key]) for key, value in initial['state_dict'].items()
               if not key.startswith(mutable)):
            raise ValueError('The candidate used a different encoder, invalidating the fixed replay features')
        output['after'] = measure(load_model(updated).eval(), replay['inputs'], replay['targets'], ids)
        output['candidate_epoch'] = updated['decoder_overfit_epoch']
    atomic_json(args.output / ('comparison.json' if args.candidate is not None else 'baseline.json'), output)
    print(json.dumps(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('initial', 'route', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--threads', type=int, default=14)
    parser.add_argument('--batch-size', type=int, default=8)
    main(parser.parse_args())
