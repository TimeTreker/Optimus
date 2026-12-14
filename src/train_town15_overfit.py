"""Fit a fixed set of annotated Town15 training frames and replay those exact frames."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from bev_policy import camera_size, matches_sensor_rig
from export_road_context import RoadContext
from lane_graph import DirectedLaneHead, graph_loss
from lane_graph_metrics import LaneGraphMetrics
from lane_graph_targets import LaneGraphTargets
from town15_element_targets import GEOMETRIES, SHAPES, STYLED, Town15ElementTargets
from traffic_vectors import TrafficVectorHead, traffic_loss
from train_bev import Demonstrations, loss_fn
from train_bev_vectors import metrics
from train_joint_bev import load_model
from train_town15_delivery import JointObservations, graph_collate, save
from train_town15_elements import style_loss


def training_frames(dataset, elements):
    def get(index):
        episode, offset = dataset.indices[index]
        return dataset.episodes[episode]['rows'][offset]

    uniform = np.linspace(0, len(dataset) - 1, 64, dtype=int).tolist()
    chosen = set(uniform)
    counts = Counter(kind for index in uniform for kind in {label['kind'] for label in elements.frame(get(index))})
    for index in np.linspace(0, len(dataset) - 1, 2600, dtype=int).tolist():
        if index in chosen:
            continue
        kinds = {label['kind'] for label in elements.frame(get(index))}
        if any(counts[kind] < 15 for kind in kinds):
            chosen.add(index)
            counts.update(kinds)
        if len(chosen) >= 144:
            break
    indices = sorted(chosen)
    return indices, [get(index) for index in indices]


def preload(observations, indices, args):
    loader = DataLoader(Subset(observations, indices), batch_size=args.batch_size,
                        num_workers=args.workers, collate_fn=graph_collate)
    columns = []
    graphs = []
    for batch, targets in loader:
        columns.append(batch)
        graphs.extend(targets)
    tensors = [torch.cat(parts).to(args.device) for parts in zip(*columns, strict=True)]
    device_graphs = [{key: value.to(args.device) for key, value in graph.items()} for graph in graphs]
    return tensors, graphs, device_graphs


def accumulate_scores(predictions, references, thresholds, kinds):
    scores, _ = metrics(predictions, references, thresholds, kinds=kinds, match_m=.5, style_kinds=STYLED)
    return {'macro_f1': float(np.mean([item['f1'] for item in scores.values()])), 'classes': scores}


@torch.inference_mode()
def evaluate(model, head, graph_head, tensors, targets, references, calibration, use_prior,
             kinds, thresholds, batch_size, keep_vectors=False):
    model.eval()
    head.eval()
    graph_head.eval()
    minimum = dict.fromkeys(kinds, .02)
    predictions, frames = [], []
    graph_metrics = LaneGraphMetrics()
    trajectory_sum = trajectory_points = 0
    for first in range(0, len(targets), batch_size):
        limit = min(first + batch_size, len(targets))
        rgb, lidar, motion, state, _, path, valid = (tensor[first:limit] for tensor in tensors[:7])
        shared, detail = model.encode_bev(rgb, lidar, motion, return_detail=True, camera_calibration=calibration,
                                          use_odometry_prior=use_prior)
        _, trajectory = model.decode_drive(shared, lidar, state)
        trajectory_sum += float((torch.linalg.vector_norm(trajectory[..., :2] - path[..., :2], dim=-1) * valid).sum())
        trajectory_points += int(valid.sum())
        decoded_elements = head.decode(head(detail, shared), minimum)
        predictions.extend(decoded_elements)
        lane_prediction = graph_head(shared, detail)
        for index, target in enumerate(targets[first:limit]):
            graph = graph_head.decode(lane_prediction, index)
            graph_metrics.update(graph, target)
            if keep_vectors:
                frames.append({'graph': graph, 'trajectory': trajectory[index].cpu().tolist()})
    cuts = (.02, .10, .20, .30, .40, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .98, .99)
    _, fitted_thresholds = metrics(predictions, references, kinds=kinds, score_cuts=cuts, match_m=.5,
                                   style_kinds=STYLED)
    result = {'checkpoint_thresholds': accumulate_scores(predictions, references, thresholds, kinds),
              'fitted_thresholds': accumulate_scores(predictions, references, fitted_thresholds, kinds),
              'fixed_half_threshold': accumulate_scores(predictions, references, dict.fromkeys(kinds, .5), kinds),
              'thresholds': fitted_thresholds, 'graph': graph_metrics.report(),
              'trajectory_mean_error_m': trajectory_sum / max(1, trajectory_points)}
    if keep_vectors:
        for frame, elements in zip(frames, predictions, strict=True):
            frame['elements'] = [item for item in elements if item['score'] >= thresholds[item['kind']]]
    return result, frames


def checkpoint_score(result):
    fitted = result['fitted_thresholds']
    worst = min(item['f1'] for item in fitted['classes'].values())
    edges = result['graph']['successor_f1'] or 0.
    return .65 * fitted['macro_f1'] + .25 * worst + .10 * edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'map', 'coverage', 'expert', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--evaluate-every', type=int, default=10)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.evaluate_every) < 1 or args.workers < 0:
        parser.error('Expected positive epochs, batch size and evaluation interval')
    torch.manual_seed(4201)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    base = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    coverage = json.loads(args.coverage.read_text())
    context = RoadContext(args.map.read_text())
    if context.map_sha256 != coverage['map_sha256']:
        raise ValueError('Capture and annotations refer to different Town15 maps')
    manifests = sorted(args.expert.glob('expert-*/manifest.json'))
    train_ids = set(base['trained_routes'])
    directories = []
    for path in manifests:
        manifest = json.loads(path.read_text())
        route = manifest['route']
        if (route['id'] in train_ids and route.get('coverage_split') == 'train'
                and manifest.get('map_sha256') == context.map_sha256):
            directories.append(path.parent)
    driving = Demonstrations(directories, True, camera_size(base), lazy=True)
    if not matches_sensor_rig(driving.calibration, base):
        raise ValueError('Training recordings differ from the checkpoint camera rig')
    elements = Town15ElementTargets(context, coverage=coverage)
    graph_targets = LaneGraphTargets(context, coverage=coverage)
    indices, rows = training_frames(driving, elements)
    references = [elements.frame(row) for row in rows]
    counts = Counter(label['kind'] for frame in references for label in frame)
    kinds = tuple(kind for kind in SHAPES if counts[kind])
    frozen = [{'frame': row['frame'], 'route_id': driving.routes[driving.indices[index][0]]['route'],
               'label_pose': row['label_pose']}
              for index, row in zip(indices, rows, strict=True)]
    (args.output/'frames.json').write_text(json.dumps(frozen, indent=2, allow_nan=False))
    print(json.dumps({'training_only': True, 'frames': len(rows), 'counts': counts}), flush=True)

    traffic = base['traffic_vectors']
    head_checkpoint = traffic['heads'][0]
    model = load_model(base).to(args.device)
    model.image.cpu_bf16 = args.device == 'cpu'
    model.image.backbone.requires_grad_(False)
    model.image.backbone.blocks[-1].requires_grad_(True)
    model.vector_head.requires_grad_(False)
    if model.topology_head is not None:
        model.topology_head.requires_grad_(False)
    head = TrafficVectorHead.from_checkpoint(head_checkpoint).to(args.device)
    graph_head = DirectedLaneHead.from_checkpoint(base['directed_lane_graph']).to(args.device)
    observations = JointObservations(driving, elements, head.centers.detach().cpu().numpy(), graph_targets)
    tensors, targets, device_graphs = preload(observations, indices, args)
    calibration = model.camera_parameters(driving.calibration)
    use_prior = base.get('use_odometry_prior', False)
    thresholds = traffic['thresholds']
    arguments = (model, head, graph_head, tensors, targets, references, calibration, use_prior, kinds)
    before, baseline_frames = evaluate(*arguments, thresholds, args.batch_size, keep_vectors=True)
    print(json.dumps({'before_f1': before['checkpoint_thresholds']['macro_f1'],
                      'before_best_threshold_f1': before['fitted_thresholds']['macro_f1']}), flush=True)

    optimizer = torch.optim.AdamW([
        {'params': (p for name,p in model.named_parameters()
                    if p.requires_grad and not name.startswith('image.backbone.')), 'lr': .00045},
        {'params': model.image.backbone.blocks[-1].parameters(), 'lr': .000035},
        {'params': head.parameters(), 'lr': .0015},
        {'params': graph_head.parameters(), 'lr': .0007},
    ], weight_decay=.0001)
    trainable = [parameter for group in optimizer.param_groups for parameter in group['params']]
    generator = torch.Generator().manual_seed(4202)
    best, best_epoch, history = -1., None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        graph_head.train()
        losses = []
        for batch in torch.randperm(len(rows), generator=generator).split(args.batch_size):
            ix = batch.to(args.device)
            rgb, lidar, motion, state, action, path, valid, weight, _, _, heat, cells, points, styles = (
                tensor.index_select(0, ix) for tensor in tensors)
            optimizer.zero_grad(set_to_none=True)
            shared, detail = model.encode_bev(rgb, lidar, motion, return_detail=True, camera_calibration=calibration,
                                              use_odometry_prior=use_prior)
            predicted = head(detail, shared)
            vector = traffic_loss(predicted, heat, cells, points, kinds, balance_confidence=True, shapes=SHAPES,
                                  geometries=GEOMETRIES, strict_centers=True, geometry_weight=12.)
            style = style_loss(predicted, cells, styles, kinds)
            lane, geometry, successor = graph_loss(graph_head(shared, detail), [device_graphs[index] for index in batch]).unbind()
            driving_loss = loss_fn(*model.decode_drive(shared, lidar, state), action, path, valid, weight)
            loss = vector + .3 * style + .20 * (lane + geometry + 2. * successor) + .08 * driving_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training-only loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch != 1 and epoch != args.epochs and epoch % args.evaluate_every:
            continue
        result, _ = evaluate(*arguments, thresholds, args.batch_size)
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), **result})
        ranking = checkpoint_score(result)
        if ranking > best:
            best, best_epoch = ranking, epoch
            save(args.output/'policy.pt', model, head, head_checkpoint, base, epoch, driving, SimpleNamespace(routes=[]),
                 graph_head, use_odometry_prior=use_prior, element_thresholds={**thresholds, **result['thresholds']})
        fitted = result['fitted_thresholds']
        class_f1 = {kind: round(item['f1'], 4) for kind,item in fitted['classes'].items()}
        print(json.dumps({'epoch': epoch, 'best': best_epoch, 'loss': history[-1]['loss'],
                          'macro_f1': fitted['macro_f1'], 'classes': class_f1,
                          'successor_f1': result['graph']['successor_f1']}), flush=True)
        (args.output/'progress.json').write_text(json.dumps({'best_epoch': best_epoch, 'epochs': history}, allow_nan=False))
        if min(item['f1'] for item in fitted['classes'].values()) >= .90 and (result['graph']['successor_f1'] or 0.) >= .65:
            break

    fitted = torch.load(args.output/'policy.pt', map_location='cpu', weights_only=True)
    model = load_model(fitted).to(args.device)
    model.image.cpu_bf16 = args.device == 'cpu'
    head = TrafficVectorHead.from_checkpoint(fitted['traffic_vectors']['heads'][0]).to(args.device)
    graph_head = DirectedLaneHead.from_checkpoint(fitted['directed_lane_graph']).to(args.device)
    selected_thresholds = fitted['traffic_vectors']['thresholds']
    after, after_frames = evaluate(model, head, graph_head, tensors, targets, references, calibration, use_prior,
                                   kinds, selected_thresholds, args.batch_size, keep_vectors=True)
    report = {'training_only': True, 'source_epoch': base['epoch'], 'frames': len(rows), 'counts': counts,
              'epochs_completed': history[-1]['epoch'], 'selected_epoch': best_epoch, 'match_m': .5,
              'before': before, 'after': after, 'history': history}
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (args.output/'comparison.jsonl').open('x') as stream:
        for info, reference, graph, baseline, optimized in zip(frozen, references, targets, baseline_frames, after_frames, strict=True):
            record = {**info, 'reference': reference, 'reference_graph': {key: tensor.tolist() for key,tensor in graph.items()},
                      'before': baseline, 'after': optimized}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({'selected_epoch': best_epoch, 'macro_f1': after['checkpoint_thresholds']['macro_f1']}), flush=True)


if __name__ == '__main__':
    main()
