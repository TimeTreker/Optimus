"""Compare global and projected-reference sampling with the rest of TemporalBEV frozen."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from bev_policy import camera_size, matches_sensor_rig
from bev_vector_recordings import VectorRecordings, temporal_inputs
from bev_vector_targets import feature_records
from camera_calibration_hint import biased_camera_parameters, training_camera_parameters
from export_road_context import RoadContext
from learned_camera_lift import high_resolution_features
from reference_marking_attention import MarkingSamplingAttention, ground_references
from semantic_vectors import test_point_orders
from traffic_vector_targets import TrafficTargets
from traffic_vectors import MAX_OFFSET_M, SHAPES, RecordedTrafficVectors, targets_for, traffic_loss
from train_bev_vectors import metrics
from train_joint_bev import load_model
from train_traffic_vectors import SCORE_CUTS


KINDS = ('stop_line', 'crosswalk')
CUTS = (.005, .01, .02, *SCORE_CUTS)


class CaptureFineInputs(nn.Module):
    def forward(self, scene, semantic, texture, views):
        self.scene = scene
        self.fine = high_resolution_features(semantic, texture).unflatten(0, (-1, views))
        return scene.new_zeros((len(scene), 48, *scene.shape[-2:]))

    def capture_alignment(self, _module, _inputs, output):
        self.delta, _, self.history_weights = output[1]


def cache_storage(batches):
    return TensorDataset(*[torch.cat(parts) for parts in zip(*batches, strict=True)])


@torch.no_grad()
def prepare(root, sites, mode, stride, model, target, head, capture, checkpoint, device, batch_size,
            seed, map_sha256, expected=None):
    tensors, refs, site_frames = [], [], {}
    rng = torch.Generator(device=device).manual_seed(seed)
    centers = head.centers.cpu().numpy()
    for site in sites:
        split, name = site['split'], site['id']
        path = root / split / name
        data = VectorRecordings([path], True, camera_size(checkpoint))
        if data.routes[0]['site'] != site or data.routes[0]['map_sha256'] != map_sha256:
            raise ValueError(f'Unexpected site or map for {name}')
        if not matches_sensor_rig(data.calibration, checkpoint):
            raise ValueError(f'Mismatched sensor rig for {name}')
        episode, = data.episodes
        rows = episode['rows']
        chosen = np.arange(0, len(rows), stride)
        frames = [rows[index]['frame'] for index in chosen]
        if expected is not None and expected[name]['frames'] != frames:
            raise ValueError(f'Frame IDs changed for {name}')
        site_frames[name] = frames
        nominal_camera = model.camera_parameters(data.calibration).to(device)
        for start in range(0, len(chosen), batch_size):
            part = chosen[start:start+batch_size]
            rgb, lidar, motion = (value.to(device) for value in temporal_inputs(episode, part))
            camera = nominal_camera.expand(len(part), -1, -1)
            if mode == 'train':
                camera = training_camera_parameters(camera, rng)
            elif mode == 'biased':
                camera = biased_camera_parameters(camera)
            bev, base_detail = model.encode_bev(rgb, lidar, motion, return_detail=True, camera_calibration=camera)
            features = [target.road.features(rows, index) for index in part]
            selected = [[entry for entry in frame if entry[0] in KINDS] for frame in features]
            labels = [targets_for([(kind, points) for kind, _, points in frame], centers) for frame in selected]
            refs.extend(feature_records(frame) for frame in selected)
            storage = (capture.scene.unflatten(0, (-1, 2)), capture.fine.unflatten(0, (-1, 2)),
                       bev, base_detail, capture.delta, capture.history_weights)
            tensors.append(tuple(value.cpu().half() for value in storage) + (camera.cpu(),) +
                           tuple(torch.from_numpy(np.stack(group)) for group in zip(*labels, strict=True)))
        print(json.dumps({'cache': mode, 'site': name, 'frames': len(frames)}), flush=True)
    return cache_storage(tensors), refs, site_frames


def predict(sampler, head, model, batch, device):
    scene, fine, bev, detail, delta, weights = (value.to(device, dtype=torch.float32) for value in batch[:6])
    camera = batch[6].to(device)
    camera = camera[:, None].expand(-1, 2, -1, -1).flatten(0, 1)
    logits = sampler(scene.flatten(0, 1), fine.flatten(0, 1), camera)
    old, current = F.pixel_shuffle(logits, 2).unflatten(0, (-1, 2)).unbind(1)
    identity = model.motion_grid(bev.new_zeros((1, 3)), (model.detail_x, model.detail_y))
    previous = model.history_match.detail(old, identity, None, (delta, None, weights), None)
    return head(detail + torch.cat((current, previous), 1), bev)


@torch.no_grad()
def collect_predictions(sampler, head, model, dataset, device, batch_size):
    sampler.eval()
    predictions = []
    oracle = {kind: {'points': [], 'centers': []} for kind in KINDS}
    for batch in DataLoader(dataset, batch_size=batch_size):
        raw = predict(sampler, head, model, batch, device)
        predictions.extend(head.decode(raw, dict.fromkeys(KINDS, min(CUTS))))
        assignment, truth = (value.to(device) for value in batch[-2:])
        for kind in KINDS:
            key = tuple(SHAPES).index(kind)
            count = SHAPES[kind]
            valid = assignment[:, key] >= 0
            rows, _ = torch.where(valid)
            cells = assignment[:, key][valid].long()
            estimates = raw[kind][:, 1:].flatten(2)[rows, :, cells].reshape(-1, count, 2)
            labels = truth[:, key][valid][:, :count].float()
            errors = [(estimates - candidate).norm(dim=-1).mean(-1)
                      for candidate in test_point_orders(labels, count > 2)]
            oracle[kind]['points'].extend((torch.stack(errors).amin(0) * MAX_OFFSET_M).tolist())
            center_error = (estimates.mean(1) - labels.mean(1)).norm(dim=-1) * MAX_OFFSET_M
            oracle[kind]['centers'].extend(center_error.tolist())
    return predictions, oracle


def summarize(predictions, references, oracle, thresholds):
    scores = {str(distance):metrics(predictions, references, thresholds, kinds=KINDS,
                                    match_m=distance)[0] for distance in (.5, 1., 1.5)}
    shapes = {}
    for kind, errors in oracle.items():
        points, centers = np.asarray(errors['points']), np.asarray(errors['centers'])
        shapes[kind] = {'targets': len(points),
                        'median_point_error_m': float(np.median(points)),
                        'median_center_error_m': float(np.median(centers)),
                        'point_error_within_0_5_m': int((points <= .5).sum())}
    return {'matches': scores, 'oracle_target_cell': shapes}


def assess(sampler, head, model, caches, device, batch_size, thresholds=None):
    outputs, references = [], []
    for name, (dataset, refs, _) in caches.items():
        candidates, oracle = collect_predictions(sampler, head, model, dataset, device, batch_size)
        outputs.append((name, candidates, refs, oracle))
        references.extend(refs)
    if thresholds is None:
        predictions = [frame for _, values, _, _ in outputs for frame in values]
        _, thresholds = metrics(predictions, references, kinds=KINDS, score_cuts=CUTS, match_m=.5)
    return {'thresholds': thresholds, 'conditions': {
        name: summarize(candidates, refs, oracle, thresholds) for name, candidates, refs, oracle in outputs}}


def ranking(result):
    conditions = list(result['conditions'].values())
    return (sum(c['matches']['0.5'][k]['f1'] for c in conditions for k in KINDS),
            sum(c['matches']['1.5'][k]['f1'] for c in conditions for k in KINDS),
            -sum(c['oracle_target_cell'][k]['median_point_error_m'] for c in conditions for k in KINDS))


def fit(name, sampler, head, model, train, validation, args, device):
    optimizer = torch.optim.AdamW(sampler.parameters(), lr=args.lr, weight_decay=.0002)
    shuffle = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=shuffle)
    history, best = [], None
    for epoch in range(args.epochs + 1):
        average_loss = None
        if epoch:
            sampler.train()
            cumulative = 0.
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                raw = predict(sampler, head, model, batch, device)
                targets = (value.to(device) for value in batch[-3:])
                loss = traffic_loss(raw, *targets, KINDS, geometry_aware=True)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss in {name}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sampler.parameters(), 5.)
                optimizer.step()
                cumulative += loss.detach().item()
            average_loss = cumulative / len(loader)
        report = assess(sampler, head, model, validation, device, args.batch_size)
        history.append({'epoch': epoch, 'train_loss': average_loss, **report})
        candidate = ranking(report)
        if best is None or candidate > best[0]:
            best = (candidate, epoch, deepcopy(sampler.state_dict()), report['thresholds'])
        print(json.dumps({'variant': name, 'epoch': epoch, 'loss': average_loss,
                          'validation_ranking': candidate, 'best_epoch': best[1]}), flush=True)
    _, epoch, weights, thresholds = best
    sampler.load_state_dict(weights)
    weights = {key:value.cpu() for key, value in weights.items()}
    torch.save({'source': str(args.checkpoint), 'mode': name, 'weights': weights,
                'epoch': epoch, 'thresholds': thresholds}, args.output / f'{name}.pt')
    return {'best_epoch': epoch, 'validation': history, 'thresholds': thresholds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--test-frames', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=6715)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.stride, args.threads) < 1 or args.lr <= 0:
        parser.error('Use positive training settings')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = load_model(checkpoint).requires_grad_(False).eval().to(device)
    if not (model.high_res_detail_config and model.calibration_hint_config and model.history_match):
        raise ValueError('Expected a high-resolution V8 checkpoint with camera metadata and temporal fusion')
    model.image.cpu_bf16 = device.type == 'cpu'
    view_count = model.camera_lift.high_res_detail.view_embedding.shape[0]
    base = model.camera_lift.high_res_detail.state_dict()
    points = torch.stack((model.plane_x, model.plane_y, torch.zeros_like(model.plane_x)), -1).flatten(0, 1)
    samplers = {'global': MarkingSamplingAttention(view_count),
                'reference': MarkingSamplingAttention(view_count, points)}
    for name, sampler in samplers.items():
        missing, unexpected = sampler.load_state_dict(base, strict=False)
        if unexpected or set(missing) != ({'offsets.weight', 'offsets.bias'} if name == 'reference' else set()):
            raise ValueError(f'Mismatched warm start for {name}')
        sampler.to(device)
    traffic = RecordedTrafficVectors(checkpoint['traffic_vectors'], checkpoint['calibration'])
    ((head, _, temporal),) = traffic.heads
    if not (traffic.learned_detail and temporal):
        raise ValueError('Expected one temporal traffic-detail head')
    head.requires_grad_(False).to(device)
    capture = CaptureFineInputs()
    model.camera_lift.high_res_detail = capture
    hook = model.history_match.register_forward_hook(capture.capture_alignment)
    catalog = json.loads((args.collection / 'sites.json').read_text())
    context = RoadContext(args.map.read_text())
    target = TrafficTargets(context)
    if context.map_sha256 != catalog['map_sha256']:
        raise ValueError('Town15 map differs from the frozen site catalog')
    source_train = set(checkpoint['trained_routes'])
    tr = [s for s in catalog['sites'] if s['split'] == 'train' and s['id'] in source_train]
    va = [s for s in catalog['sites'] if s['split'] == 'validation']
    te = [s for s in catalog['sites'] if s['split'] == 'test']
    if not (tr and va and te) or source_train.intersection(s['id'] for s in va + te):
        raise ValueError('Unexpected training and evaluation splits')
    nominal = model.camera_parameters(checkpoint['calibration'])
    projected, valid = ground_references(points, nominal)
    for view in range(view_count):
        if not (valid[view] & (projected[view].abs() < 1).all(-1)).any():
            raise ValueError(f'No projected BEV references for camera {view}')
    expected = json.loads(args.test_frames.read_text())['site_frames']

    def make(sites, mode, stride, expected_frames=None):
        return prepare(args.collection, sites, mode, stride, model, target, head, capture, checkpoint,
                       device, args.batch_size, args.seed, context.map_sha256, expected=expected_frames)

    training, labels, train_frames = make(tr, 'train', args.stride)
    validation = {name: make(va, name, args.stride) for name in ('nominal', 'biased')}
    report = {'train_site_frames': train_frames, 'validation_site_frames': validation['nominal'][2],
              'train_objects': dict(Counter(feature['kind'] for frame in labels for feature in frame)),
              'train_frames': len(training), 'epoch_limit': args.epochs, 'batch_size': args.batch_size,
              'seed': args.seed, 'device': args.device, 'learning_rate': args.lr,
              'checkpoint': str(args.checkpoint), 'map_sha256': catalog['map_sha256'],
              'frozen_components': ['DINOv3', 'texture', 'coarse_camera_lift', 'temporal_fusion', 'traffic_vector_head'],
              'selected_by': 'Mean 0.5 m validation F1 over both calibration conditions and classes',
              'results': {}}
    with args.checkpoint.open('rb') as source:
        report['checkpoint_sha256'] = file_digest(source, 'sha256').hexdigest()
    for name, sampler in samplers.items():
        report['results'][name] = fit(name, sampler, head, model, training, validation, args, device)
    del training, validation
    test = {name: make(te, name, 3, expected) for name in ('nominal', 'biased')}
    hook.remove()
    report['test_site_frames'] = test['nominal'][2]
    report['test_frames'] = len(test['nominal'][0])
    if set(report['test_site_frames']) != set(expected) or report['test_frames'] != 209:
        raise ValueError('The test must include all of the frozen 209 frames')
    for name, sampler in samplers.items():
        result = report['results'][name]
        result['test'] = assess(sampler, head, model, test, device, args.batch_size, result['thresholds'])
    with (args.output / 'report.json').open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
