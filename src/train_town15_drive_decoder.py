"""Fit the actual TemporalBEV driving decoder to the recorded Town15 training split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from town15_fit_cache import atomic_json
from train_bev import loss_fn
from train_joint_bev import load_model
from train_town15_full_fit import CachedFrames, warm_start


@torch.inference_mode()
def cache_features(model, dataset, args, prior, source_id):
    path = args.output / 'decoder-features.pt'
    existing = args.features_from or path
    if existing.is_file():
        payload = torch.load(existing, map_location='cpu', weights_only=True)
        if payload['input_checksum'] != source_id or len(payload['scene']) != dataset.frames:
            raise ValueError('The cached decoder features belong to a different checkpoint or split')
        return payload['scene'], payload['speed']
    begin = time.monotonic()
    model.eval()
    scene = torch.empty((dataset.frames, model.head[0].in_features - model.condition[-2].out_features))
    speed = torch.empty((dataset.frames, model.speed_head[0].in_features)) if model.structured else None
    for start in range(0, dataset.frames, args.encode_batch_size):
        end = min(start + args.encode_batch_size, dataset.frames)
        ids = np.arange(start, end)
        pair = np.stack((dataset.arrays['previous'][ids], ids), axis=1)
        bev = dataset.tensor('bev', pair, 'cpu').float()
        motion = dataset.tensor('motion', ids, 'cpu').float()
        shared, _ = model.align_bev_history(bev, None, motion, use_odometry_prior=prior)
        lidar = dataset.tensor('lidar', pair, 'cpu').float() if model.structured else None
        state = dataset.tensor('state', ids, 'cpu').float()
        features, corridor = model.drive_features(shared, lidar, state)
        scene[start:end] = features
        if speed is not None:
            speed[start:end] = corridor
        if end // 8192 > start // 8192 or end == dataset.frames:
            print(json.dumps({'encoded_frames': end, 'frames': dataset.frames,
                              'frames_per_second': round(end / (time.monotonic() - begin), 1)}), flush=True)
    temporary = path.with_suffix('.partial')
    torch.save({'input_checksum': source_id, 'scene': scene, 'speed': speed}, temporary)
    temporary.replace(path)
    return scene, speed


@torch.inference_mode()
def measure(model, decoder_inputs, targets, indices):
    model.eval()
    scene, speed, state = decoder_inputs
    action, expert, valid, weight = targets
    sums = torch.zeros(9, dtype=torch.float64)
    for ids in indices.split(2048):
        control, path = model.decode_drive_features(scene[ids], None if speed is None else speed[ids], state[ids])
        source = expert[ids]
        keep = valid[ids]
        stopping = keep[:, 1] & (source[:, 1, 2] <= .25)
        predicted_stop = keep[:, 1] & (path[:, 1, 2] <= .25)
        select = keep[:, 1] & (source[:, 1, 1].abs() >= .65)
        error = path - source
        values = (loss_fn(control, path, action[ids], source, keep, weight[ids]) * len(ids),
                  (torch.linalg.vector_norm(error[..., :2], dim=-1) * keep).sum(), keep.sum(),
                  ((control[:, 0] - action[ids, 0]).abs()).sum(), (stopping & predicted_stop).sum(),
                  stopping.sum(), predicted_stop.sum(), error[select, 1, 1].abs().sum(), select.sum())
        sums += torch.stack(values).double()
    total, distance, points, steering, stop_hit, stop_true, stop_guess, turn_error, turns = sums.tolist()
    return {'frames': len(indices), 'loss': total / len(indices), 'mean_trajectory_error_m': distance / max(1, points),
            'steering_mae': steering / len(indices), 'stop_recall': stop_hit / max(1, stop_true),
            'stop_precision': stop_hit / max(1, stop_guess), 'stop_f1': 2 * stop_hit / max(1, stop_true + stop_guess),
            'stop_reference_frames': int(stop_true), 'turn_error_at_1s_m': turn_error / max(1, turns),
            'turn_reference_frames': int(turns)}


def save_policy(checkpoint, model, output, epoch, report):
    temporary = output.with_suffix('.partial')
    policies = ('condition.', 'head.', 'speed_head.')
    state = {**checkpoint['state_dict'],
             **{key: value.detach().cpu() for key, value in model.state_dict().items() if key.startswith(policies)}}
    torch.save({**checkpoint, 'state_dict': state, 'decoder_overfit_epoch': epoch,
                'scene_conditioned_speed': model.scene_conditioned_speed,
                'decoder_overfit_metrics': report}, temporary)
    temporary.replace(output)


def train(args):
    if args.epochs < 1 or args.prior_epochs < 0 or args.epochs + args.prior_epochs > 1000:
        raise ValueError('Town15 decoder training may run for up to 1,000 epochs')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(8357)
    source_id = sha256(args.checkpoint.read_bytes()).hexdigest()
    dataset = CachedFrames(args.cache)
    if source_id != dataset.manifest['checkpoint_sha256']:
        raise ValueError('The spatial checkpoint differs from the recorded Town15 features')
    source = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    checkpoint = source
    chosen = args.checkpoint
    for candidate in args.warm_start:
        try:
            checkpoint = warm_start(candidate, source)
            chosen = candidate
            break
        except ValueError as error:
            print(json.dumps({'incompatible_cache': str(candidate), 'reason': str(error)}), flush=True)
    model = load_model(checkpoint).eval().requires_grad_(False)
    args.output.mkdir(exist_ok=True)
    prior = checkpoint.get('use_odometry_prior', False)
    scene, speed = cache_features(model, dataset, args, prior, sha256(chosen.read_bytes()).hexdigest())
    if args.initial_decoder is not None:
        adapted = torch.load(args.initial_decoder, map_location='cpu', weights_only=True)
        mutable = ('condition.', 'head.', 'speed_head.')
        if any(not torch.equal(value, adapted['state_dict'][key])
               for key, value in checkpoint['state_dict'].items() if not key.startswith(mutable)):
            raise ValueError('The initial decoder changed features outside the driving head')
        checkpoint = adapted
        model.load_state_dict(adapted['state_dict'], strict=False)
        model.scene_conditioned_speed = adapted.get('scene_conditioned_speed', False)
    state, action, path, valid, weight = (torch.from_numpy(np.array(dataset.arrays[k])).float()
                                         for k in ('state', 'action', 'path', 'valid', 'weight'))
    valid = valid.bool()
    decoder_inputs = (scene, speed, state)
    targets = (action, path, valid, weight)
    stops = valid[:, 1] & (path[:, 1, 2] <= .25)
    turns = valid[:, 1] & (path[:, 1, 1].abs() >= .65)
    train_weight = weight * (1 + .85 * stops + .55 * turns)
    generator = torch.Generator().manual_seed(8358)
    equally_spaced = torch.linspace(0, len(scene) - 1, min(len(scene), 12_000)).long()
    slices = [values[::max(1, len(values) // 2500)] for values in (stops.nonzero().flatten(), turns.nonzero().flatten())]
    monitor = torch.unique(torch.cat([equally_spaced, *slices]))
    modules = [model.condition, model.head] + ([model.speed_head] if model.structured else [])
    parameters = [parameter for module in modules for parameter in module.requires_grad_(True).parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=.00065, weight_decay=.0001, foreach=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.000045)
    report = {'initial_checkpoint': str(chosen), 'initial_policy_epoch': checkpoint['epoch'],
              'town15_training_frames': dataset.frames, 'training_recordings': len(dataset.manifest['routes']),
              'epoch_limit': args.epochs + args.prior_epochs, 'preceding_epochs': args.prior_epochs,
              'baseline': measure(model, decoder_inputs, targets, monitor), 'history': []}
    report['selected'] = {'epoch': args.prior_epochs, **report['baseline']}
    if args.condition_speed and not model.scene_conditioned_speed:
        if not model.structured:
            raise ValueError('Scene-conditioned speed requires the structured driving decoder')
        with torch.no_grad():
            rows = 5 + 3 * torch.arange(len(model.horizon))
            model.head[-1].weight.index_fill_(0, rows, 0)
            model.head[-1].bias.index_fill_(0, rows, 0)
        model.scene_conditioned_speed = True
    atomic_json(args.output / 'progress.json', report)
    print(json.dumps({'initial_checkpoint': str(chosen), 'town15_training_frames': dataset.frames,
                      'training_recordings': len(dataset.manifest['routes']), 'baseline': report['baseline']}), flush=True)
    start_epoch = 1
    state_path = args.output / 'resume.pt'
    if state_path.is_file():
        resume = torch.load(state_path, map_location='cpu', weights_only=True)
        if (resume['source_id'] != sha256(chosen.read_bytes()).hexdigest()
                or resume.get('condition_speed', False) != args.condition_speed):
            raise ValueError('The resumable decoder fit starts from a different checkpoint')
        model.load_state_dict(resume['trained_weights'], strict=False)
        optimizer.load_state_dict(resume['optimizer'])
        scheduler.load_state_dict(resume['scheduler'])
        generator.set_state(resume['rng_state'])
        report, start_epoch = resume['report'], resume['epoch'] + 1
    for epoch in range(start_epoch, args.epochs + 1):
        began = time.monotonic()
        for module in modules:
            module.train()
        for indices in torch.randperm(len(scene), generator=generator).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                predicted_action, predicted_path = model.decode_drive_features(
                    scene[indices], None if speed is None else speed[indices], state[indices])
            loss = loss_fn(predicted_action.float(), predicted_path.float(), action[indices], path[indices],
                           valid[indices], train_weight[indices])
            if args.condition_speed:
                future_valid = valid[indices]
                stop_target = (path[indices, :, 2] <= .25).float()
                stop_logits = (.35 - predicted_path[..., 2].float()) / .15
                stop_term = F.binary_cross_entropy_with_logits(stop_logits, stop_target, reduction='none')
                loss = loss + .18 * (stop_term * future_valid).sum() / future_valid.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 3., error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        if epoch < 6 or epoch == args.epochs or epoch % args.evaluate_every == 0:
            current = {'epoch': epoch + args.prior_epochs, 'training_seconds': time.monotonic() - began,
                       **measure(model, decoder_inputs, targets, monitor)}
            report['history'].append(current)
            if current['loss'] < report['selected']['loss']:
                report['selected'] = current
                save_policy(checkpoint, model, args.output / 'policy.pt', current['epoch'], current)
            partial = state_path.with_suffix('.partial')
            torch.save({'source_id': sha256(chosen.read_bytes()).hexdigest(), 'epoch': epoch, 'report': report,
                        'condition_speed': args.condition_speed,
                        'trained_weights': {key: value for key, value in model.state_dict().items()
                                            if key.startswith(('condition.', 'head.', 'speed_head.'))},
                        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                        'rng_state': generator.get_state()}, partial)
            partial.replace(state_path)
            atomic_json(args.output / 'progress.json', report)
            print(json.dumps({**current, 'selected_epoch': report['selected']['epoch']}), flush=True)
    baseline = load_model(checkpoint).eval()
    all_ids = torch.arange(len(scene))
    report['full_fit_before'] = measure(baseline, decoder_inputs, targets, all_ids)
    saved = args.output / 'policy.pt'
    final = torch.load(saved, map_location='cpu', weights_only=True) if saved.is_file() else checkpoint
    report['full_fit_after'] = measure(load_model(final).eval(), decoder_inputs, targets, all_ids)
    atomic_json(args.output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'cache', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--warm-start', type=Path, nargs='*', default=[])
    parser.add_argument('--features-from', type=Path)
    parser.add_argument('--initial-decoder', type=Path)
    parser.add_argument('--prior-epochs', type=int, default=0)
    parser.add_argument('--condition-speed', action='store_true')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--threads', type=int, default=14)
    parser.add_argument('--encode-batch-size', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--evaluate-every', type=int, default=10)
    train(parser.parse_args())
