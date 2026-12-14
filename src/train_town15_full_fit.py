"""Fit all cached Town15 training frames and score the resulting model on those frames."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset

from lane_graph import DirectedLaneHead, batched_graph_loss, decode_lane_graph
from lane_graph_metrics import LaneGraphMetrics
from town15_element_targets import GEOMETRIES, SHAPES, STYLED
from town15_fit_cache import GRAPH_PATHS, atomic_json, cache_arrays, training_recordings
from traffic_vectors import MARKING_SEMANTICS, SIZE, TrafficVectorHead, marking_region_loss, traffic_loss
from train_bev import loss_fn, read_camera_images
from train_bev_vectors import metrics
from train_joint_bev import load_model
from train_town15_delivery import save
from train_town15_elements import style_loss


CUTS = (.02, .10, .20, .30, .40, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .98, .99)
RARE = ('traffic_control_signal', 'stop_line', 'crosswalk', 'direction_arrow', 'stop_slow_marking')
FOCUS_ELEMENTS = MARKING_SEMANTICS


class CachedFrames:
    def __init__(self, directory):
        self.manifest = json.loads((directory/'manifest.json').read_text())
        self.frames = self.manifest['frames']
        self.kinds = tuple(self.manifest['classes'])
        self.arrays = cache_arrays(directory, self.frames, self.kinds, self.manifest['queries'], self.manifest['points'], 'r')
        self.reference_path = directory/'reference.jsonl'
        self.shapes = {kind: SHAPES[kind] for kind in self.kinds}
        self.annotated_frames = np.flatnonzero(self.arrays['annotated'])
        if len(self.annotated_frames) != self.manifest['map_labeled_frames']:
            raise ValueError('Cached annotation count differs from the manifest')
        self.rare = [np.flatnonzero(self.arrays['class_counts'][:, self.kinds.index(kind)]) for kind in RARE
                     if kind in self.kinds]

    def tensor(self, key, indices, device):
        return torch.from_numpy(self.arrays[key][indices]).to(device, non_blocking=True)

    def batch(self, indices, device, *, spatial=True):
        previous = self.arrays['previous'][indices]
        pair = np.stack((previous, indices), axis=1)
        features = ('bev', 'detail', 'lidar') if spatial else ('lidar',)
        batch = {name: self.tensor(name, pair, device).float() for name in features}
        batch.update({name: self.tensor(name, indices, device) for name in ('motion','state','action','path','valid','weight',
                     'annotated','cells','styles','points','lane_count','lane_geometry','lane_links')})
        return batch

    def references(self, indices, stream):
        rows = []
        for index in indices:
            stream.seek(self.arrays['reference_offset'][index])
            rows.append(json.loads(stream.readline()))
        return rows

    def monitor_indices(self):
        uniform = np.linspace(0, self.frames - 1, min(self.frames, 2048), dtype=int)
        extra = [indices[np.linspace(0, len(indices)-1, min(len(indices),256), dtype=int)]
                 for indices in self.rare if len(indices)]
        return np.unique(np.concatenate([uniform, *extra]))

    def topology_focus_frames(self):
        markings = [np.flatnonzero(self.arrays['class_counts'][:, self.kinds.index(kind)]) for kind in FOCUS_ELEMENTS]
        junctions = np.flatnonzero(self.arrays['junction'].any(axis=1))
        return (*markings, junctions)

    def shuffled_epoch(self, epoch, repeats, frame_limit=None, exclusive_focus=()):
        rng = np.random.default_rng(20261207 + epoch)
        extras = [rng.choice(indices, size=repeats, replace=len(indices)<repeats)
                  for indices in (*self.rare, *exclusive_focus) if len(indices) and repeats]
        frames = np.arange(self.frames)
        if frame_limit is not None and frame_limit < self.frames:
            # Rotate through one fixed permutation before starting another pass through the split.
            frames = np.random.default_rng(20261208).permutation(self.frames)
            start = ((epoch-1)*frame_limit) % self.frames
            frames = np.take(frames, np.arange(start, start + frame_limit), mode='wrap')
        return rng.permutation(np.concatenate([frames, *extras]))

    def graph_at(self, index):
        count = self.arrays['lane_count'][index]
        geometry = self.arrays['lane_geometry'][index, :count].astype(np.float32)
        links = self.arrays['lane_links'][index, :, :count, :count].copy()
        junction = self.arrays['junction'][index, :count].copy()
        return {**{side: torch.from_numpy(geometry[:, i]) for i,side in enumerate(GRAPH_PATHS)},
                'known':torch.from_numpy(links[0]), 'edges':torch.from_numpy(links[1]),
                'junction':torch.from_numpy(junction)}


class RecordedImages(Dataset):
    def __init__(self, cached, source, args):
        report = json.loads(args.training_report.read_text())
        self.recordings = training_recordings(source, args.recordings, args.legacy_recordings,
                                              cached.manifest['map_sha256'], report)
        if self.recordings.routes != cached.manifest['routes'] or len(self.recordings) != cached.frames:
            raise ValueError('Raw recording order differs from the cached training split')
        self.previous = cached.arrays['previous']
        for index, (episode, current) in enumerate(self.recordings.indices):
            sample = self.recordings.episodes[episode]['rows'][current]
            if (episode, sample['frame']) != (cached.arrays['route'][index], cached.arrays['frame'][index]):
                raise ValueError(f'Raw recording identity differs from cached frame {index}')

    def __getitem__(self, frame_ids):
        frame_ids = np.asarray(frame_ids)
        pairs = np.stack((self.previous[frame_ids], frame_ids), axis=1)
        unique, inverse = np.unique(pairs.reshape(-1), return_inverse=True)
        rgb = []
        for index in unique:
            episode_id, current = self.recordings.indices[index]
            episode = self.recordings.episodes[episode_id]
            rgb.append(read_camera_images(episode['directory'], episode['rows'][current], self.recordings.image_size))
        return frame_ids, unique, inverse.reshape(pairs.shape), np.stack(rgb)

    def __len__(self):
        return len(self.recordings)


def batches(dataset, indices, args, model, recorded=None):
    if recorded is None:
        for start in range(0, len(indices), args.batch_size):
            batch_ids = indices[start:start+args.batch_size]
            yield batch_ids, dataset.batch(batch_ids, args.device)
        return
    hints = model.camera_parameters(recorded.recordings.calibration)
    groups = BatchSampler(indices.tolist(), args.batch_size, drop_last=False)
    loader = DataLoader(recorded, sampler=groups, batch_size=None,
                        num_workers=args.workers, pin_memory=args.device == 'cuda')
    for frame_ids, unique, pairs, rgb in loader:
        batch_ids = frame_ids.numpy()
        batch = dataset.batch(batch_ids, args.device, spatial=False)
        batch['rgb'] = rgb.to(args.device, non_blocking=True)
        batch['spatial_lidar'] = dataset.tensor('lidar', unique.numpy(), args.device).float()
        batch['spatial_pairs'] = pairs.to(args.device, non_blocking=True)
        batch['camera_parameters'] = None if hints is None else hints.expand(len(rgb), -1, -1)
        yield batch_ids, batch


def configure_model(checkpoint, device, *, add_scene_context=False, add_scene_pyramid=False, refine_spatial=False,
                    focus_topology=False, marking_semantics=False):
    model = load_model(checkpoint).to(device).requires_grad_(False)
    for module in (model.history_match, model.temporal, model.condition, model.head, getattr(model, 'speed_head', None)):
        if module is not None:
            module.requires_grad_(True)
    if refine_spatial:
        for module in (model.image.backbone.blocks[-1], model.image.detail, model.image.context,
                       model.image.normalize, model.camera_lift, model.fuse):
            module.requires_grad_(True)
    vector = TrafficVectorHead.from_checkpoint(checkpoint['traffic_vectors']['heads'][0],
                                               add_scene_context=add_scene_context,
                                               add_scene_pyramid=add_scene_pyramid,
                                               add_marking_semantics=marking_semantics).to(device)
    graph = DirectedLaneHead.from_checkpoint(checkpoint['directed_lane_graph'], add_endpoint_features=focus_topology).to(device)
    return model, vector, graph


def fused_batch(model, batch, odometry_prior):
    if 'rgb' in batch:
        bev, detail, _ = model.encode_spatial_bev(batch['rgb'], batch['spatial_lidar'], return_detail=True,
                                                 camera_calibration=batch['camera_parameters'])
        pairs = batch['spatial_pairs']
        return model.align_bev_history(bev[pairs], detail[pairs], batch['motion'], use_odometry_prior=odometry_prior)
    return model.align_bev_history(batch['bev'], batch['detail'], batch['motion'], use_odometry_prior=odometry_prior)


def center_targets(cells):
    target = torch.zeros((*cells.shape[:2], SIZE[0]*SIZE[1]), device=cells.device)
    target.scatter_add_(-1, cells.long().clamp_min(0), (cells >= 0).float())
    return target.unflatten(-1, SIZE)


def train_batch(batch, model, vector_head, graph_head, dataset, prior, *, rank_centers=False, neighboring_anchors=False,
                focus_topology=False, marking_semantics=False, features=None):
    shared, detail = fused_batch(model, batch, prior) if features is None else features
    valid = batch['annotated']
    road = shared.new_zeros(())
    if valid.any():
        road_output, marking_logits = vector_head(detail[valid], shared[valid], return_markings=True)
        road_output = {kind: road_output[kind].float() for kind in dataset.kinds}
        cells, offsets = batch['cells'][valid], batch['points'][valid]
        road = traffic_loss(road_output, center_targets(cells), cells, offsets, dataset.kinds,
                            balance_confidence=True, shapes=dataset.shapes, geometries=GEOMETRIES,
                            strict_centers=True, geometry_weight=12., rank_centers=rank_centers,
                            neighboring_anchors=RARE[1:] if neighboring_anchors else (),
                            class_weights=dict.fromkeys(FOCUS_ELEMENTS, 2.) if focus_topology else None,
                            fine_geometry=FOCUS_ELEMENTS if focus_topology else ())
        road = road + .3*style_loss(road_output, cells, batch['styles'][valid], dataset.kinds, shapes=dataset.shapes)
        if marking_semantics:
            road = road + .25 * marking_region_loss(marking_logits, cells, offsets, dataset.kinds,
                                                    dataset.shapes, vector_head.centers)
    links = batch['lane_links']
    lane, geometry, successor = batched_graph_loss(graph_head(shared, detail), batch['lane_geometry'].float(), links[:,0],
                                                   links[:,1], batch['lane_count'], valid,
                                                   focus_connections=focus_topology).unbind()
    driving = loss_fn(*model.decode_drive(shared, batch['lidar'], batch['state']), batch['action'], batch['path'],
                      batch['valid'], batch['weight'])
    graph = .35*(lane + 1.25*geometry + 2.5*successor) if focus_topology else .20*(lane + geometry + 2.*successor)
    return road + graph + .08*driving


def summarize_classes(classes):
    return {'classes': classes, 'macro_f1': float(np.mean([value['f1'] for value in classes.values() if value['targets']]))}


class VectorTotals:
    def __init__(self, kinds, thresholds):
        self.kinds, self.thresholds = kinds, thresholds
        self.counts = {kind: Counter() for kind in kinds}

    def update(self, predictions, references):
        scores, _ = metrics(predictions, references, self.thresholds, kinds=self.kinds, match_m=.5, style_kinds=STYLED)
        for kind, result in scores.items():
            count = self.counts[kind]
            count.update({key: result[key] for key in ('targets', 'predicted', 'matched')})
            count['error_m'] += (result['mean_point_error_m'] or 0.) * result['matched']
            count['correct_style'] += sum(style['matched_with_correct_style'] for style in result.get('styles', {}).values())

    def report(self):
        output = {}
        for kind, count in self.counts.items():
            targets, predicted, matched = (count[key] for key in ('targets', 'predicted', 'matched'))
            output[kind] = {'targets': targets, 'predicted': predicted, 'matched': matched,
                            'f1': 2.*matched/max(1, targets + predicted), 'precision': matched/max(1,predicted),
                            'recall': matched/max(1,targets), 'mean_point_error_m': count['error_m']/matched if matched else None}
            if kind in STYLED:
                output[kind]['style_accuracy_on_matches'] = count['correct_style']/matched if matched else None
        return summarize_classes(output)


@torch.inference_mode()
def evaluate(dataset, models, indices, thresholds, args, prior, *, calibrate, export=None, recorded=None,
             compare_default_graph=False):
    model, vector_head, graph_head = models
    for module in models:
        module.eval()
    graph_metrics = LaneGraphMetrics()
    default_graph = LaneGraphMetrics() if compare_default_graph and graph_head.decode_thresholds != {
        'lane_threshold':.5, 'edge_threshold':.5} else None
    predictions, references = [], []
    thresholds = dict(thresholds)
    evaluation_cuts = dict.fromkeys(dataset.kinds, min(CUTS)) if calibrate else thresholds
    totals = None if calibrate else VectorTotals(dataset.kinds, thresholds)
    trajectory_error = trajectory_points = annotated = 0
    with dataset.reference_path.open('rb') as stream:
        for step, (batch_ids, batch) in enumerate(batches(dataset, indices, args, model, recorded)):
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device=='cuda'):
                shared, detail = fused_batch(model, batch, prior)
                outputs = vector_head(detail, shared)
                lane_output = graph_head(shared, detail)
                _, trajectory = model.decode_drive(shared, batch['lidar'], batch['state'])
            trajectory_error += float((torch.linalg.vector_norm(trajectory.float()[..., :2] - batch['path'][..., :2], dim=-1)
                                      * batch['valid']).sum())
            trajectory_points += int(batch['valid'].sum())
            eligible = dataset.arrays['annotated'][batch_ids]
            if eligible.any():
                mask = torch.from_numpy(eligible).to(args.device)
                predicted = vector_head.decode({kind: outputs[kind][mask].float() for kind in dataset.kinds}, evaluation_cuts)
                graph = {key: value[mask].float().cpu() for key,value in lane_output.items() if key != 'tokens'}
                paths = trajectory[mask].float().cpu().tolist() if export is not None else None
                physical_ids = batch_ids[eligible]
                labels = dataset.references(physical_ids, stream)
                annotated += len(physical_ids)
                if totals is None:
                    predictions.extend(predicted)
                    references.extend(labels)
                else:
                    totals.update(predicted, labels)
                for i, frame in enumerate(physical_ids):
                    target_graph = dataset.graph_at(frame)
                    decoded = graph_head.decode(graph, i)
                    graph_metrics.update(decoded, target_graph)
                    if default_graph is not None:
                        default_graph.update(decode_lane_graph(graph, i), target_graph)
                    if export is not None:
                        row = {'frame': int(dataset.arrays['frame'][frame]), 'route': int(dataset.arrays['route'][frame]),
                               'index': int(frame), 'reference': labels[i], 'model': predicted[i],
                               'reference_graph': {name: tensor.tolist() for name,tensor in target_graph.items()},
                               'graph': decoded, 'trajectory': paths[i]}
                        export.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
            if totals is not None and step and step % 128 == 0:
                print(json.dumps({'full_scoring_frames': step*args.batch_size, 'total': len(indices)}), flush=True)
    if totals is None:
        unchanged, _ = metrics(predictions, references, thresholds, kinds=dataset.kinds, match_m=.5, style_kinds=STYLED)
        classes, thresholds = metrics(predictions, references, kinds=dataset.kinds, score_cuts=CUTS, match_m=.5,
                                      style_kinds=STYLED)
        elements = summarize_classes(classes)
        original = summarize_classes(unchanged)
    else:
        elements, original = totals.report(), None
    report = {'frames': len(indices), 'map_labeled_frames': annotated, 'thresholds': thresholds, 'map': elements,
              'at_original_thresholds': original, 'directed_lane_graph': graph_metrics.report(),
              'trajectory_mean_error_m': trajectory_error/max(1,trajectory_points)}
    if compare_default_graph:
        report['graph_at_default_thresholds'] = (default_graph or graph_metrics).report()
    return report


def ranking(summary):
    classes = summary['map']['classes']
    rare = [classes[kind]['f1'] for kind in RARE if classes.get(kind, {}).get('targets')]
    worst = min(row['f1'] for row in classes.values() if row['targets'])
    return (.60 * summary['map']['macro_f1'] + .15 * float(np.mean(rare)) + .15 * worst
            + .10 * (summary['directed_lane_graph']['successor_f1'] or 0.))


def topology_gains(summary, baseline):
    results = [summary['map']['classes'][kind]['f1'] - baseline['map']['classes'][kind]['f1'] for kind in FOCUS_ELEMENTS]
    results.append(summary['directed_lane_graph']['successor_f1'] - baseline['directed_lane_graph']['successor_f1'])
    return dict(zip((*FOCUS_ELEMENTS, 'successor_f1'), results, strict=True))


def focused_ranking(summary, baseline):
    gains = tuple(topology_gains(summary, baseline).values())
    return min(gains) + .5 * float(np.mean(gains))


def meets_target(result):
    return (min(row['f1'] for row in result['map']['classes'].values()) >= .90
            and (result['directed_lane_graph']['successor_f1'] or 0.) >= .85)


def warm_start(path, source):
    if path is None:
        return source
    candidate = torch.load(path, map_location='cpu', weights_only=True)
    spatial = ('image.', 'camera_lift.', 'fuse.')
    original = {key:value for key,value in source['state_dict'].items() if key.startswith(spatial)}
    resumed = {key:value for key,value in candidate['state_dict'].items() if key.startswith(spatial)}
    if original.keys() != resumed.keys() or any(not torch.equal(value, resumed[key]) for key,value in original.items()):
        raise ValueError('Warm start changed the spatial encoder used to make the cache')
    return candidate


def replay_indices(dataset, path):
    indices = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            index = row['index']
            if (not 0 <= index < dataset.frames or not dataset.arrays['annotated'][index]
                    or (row['route'], row['frame']) != (dataset.arrays['route'][index], dataset.arrays['frame'][index])):
                raise ValueError('The comparison replay does not match the training cache')
            indices.append(index)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError('Expected a nonempty comparison replay with unique training frame IDs')
    return np.asarray(indices, dtype=int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'cache', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--batch-size', default=64, type=int)
    parser.add_argument('--epochs', default=24, type=int)
    parser.add_argument('--rare-repeats', default=2048, type=int)
    parser.add_argument('--patience', default=6, type=int)
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--scene-context', action='store_true')
    parser.add_argument('--scene-pyramid', action='store_true')
    parser.add_argument('--rank-centers', action='store_true')
    parser.add_argument('--neighboring-anchors', action='store_true')
    parser.add_argument('--focus-topology', action='store_true', help='Prioritize crossings, arrows and directed connections')
    parser.add_argument('--marking-semantics', action='store_true', help='Use dense crosswalk and arrow supervision in the map head')
    parser.add_argument('--viewer-frames', type=Path, help='An existing replay JSONL specifying the same frames to export')
    parser.add_argument('--recordings', type=Path, help='Fine-tune the spatial model on the original sensor recordings')
    parser.add_argument('--training-report', type=Path)
    parser.add_argument('--legacy-recordings', nargs='*', type=Path, default=[])
    parser.add_argument('--raw-frames-per-epoch', type=int)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) <= 0 or min(args.rare_repeats,args.workers) < 0:
        parser.error('Expected positive epoch, batch and patience counts')
    if (args.recordings is not None) != (args.training_report is not None):
        parser.error('Raw fine-tuning requires recordings and their audited training report')
    if args.raw_frames_per_epoch is not None and (args.recordings is None or args.raw_frames_per_epoch < 1):
        parser.error('A positive raw frame limit requires the original recordings')
    if args.focus_topology and (args.warm_start is None or args.recordings is not None):
        parser.error('Focused topology fitting requires a starting checkpoint matching the frozen feature cache')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(4618)
    args.output.mkdir(parents=True, exist_ok=True)
    source = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    dataset = CachedFrames(args.cache)
    if sha256(args.checkpoint.read_bytes()).hexdigest() != dataset.manifest['checkpoint_sha256']:
        raise ValueError('Input checkpoint does not match the frozen spatial features')
    replay = replay_indices(dataset, args.viewer_frames) if args.viewer_frames is not None else None
    recorded = RecordedImages(dataset, source, args) if args.recordings is not None else None
    comparison = warm_start(args.warm_start, source) if args.focus_topology else source
    initial_thresholds = {kind:comparison['traffic_vectors']['thresholds'][kind] for kind in dataset.kinds}
    prior = source.get('use_odometry_prior', False)
    run_state = args.output/'last.pt'
    fit_config = {'scene_context':args.scene_context, 'rank_centers':args.rank_centers}
    if args.scene_pyramid:
        fit_config['scene_pyramid'] = True
    if args.neighboring_anchors:
        fit_config['neighboring_anchors'] = list(RARE[1:])
    focus_frames = ()
    if args.focus_topology:
        fit_config.update(focus_topology=True, comparison_sha256=sha256(args.warm_start.read_bytes()).hexdigest())
        focus_frames = dataset.topology_focus_frames()
    if args.marking_semantics:
        fit_config['marking_semantics'] = list(MARKING_SEMANTICS)
    if recorded is not None:
        fit_config.update(raw_sensor_finetuning=True, raw_frames_per_epoch=args.raw_frames_per_epoch)
    first_epoch = comparison['epoch'] + 1 if args.focus_topology else 1
    resumed = None
    if run_state.is_file():
        resumed = torch.load(run_state, map_location='cpu', weights_only=True)
        if resumed['cache_sha'] != dataset.manifest['checkpoint_sha256'] or resumed.get('fit_config',fit_config) != fit_config:
            raise ValueError('Training state has a different input cache or objective')
        checkpoint = resumed['model']
        first_epoch = resumed['epoch'] + 1
        history, best, best_epoch, baseline = (resumed[key] for key in ('history','best','best_epoch','baseline'))
    else:
        if args.epochs < first_epoch:
            parser.error('Requested last epoch precedes the starting point')
        checkpoint = comparison if args.focus_topology else warm_start(args.warm_start, source)
    models = configure_model(checkpoint, args.device, add_scene_context=args.scene_context,
                             add_scene_pyramid=args.scene_pyramid, refine_spatial=recorded is not None,
                             focus_topology=args.focus_topology, marking_semantics=args.marking_semantics)
    model, vector_head, graph_head = models
    head_metadata = {**source['traffic_vectors']['heads'][0], 'scene_context': vector_head.scene_context is not None,
                     'scene_pyramid': vector_head.scene_pyramid is not None, 'supervised_classes': dataset.kinds}
    if vector_head.marking_semantics is not None:
        head_metadata['marking_semantics'] = True
    parameters = [parameter for module in models for parameter in module.parameters() if parameter.requires_grad]
    spatial_groups = {prefix:[] for prefix in ('image.backbone.', 'image.', 'camera_lift.', 'fuse.')}
    temporal = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = next((group for prefix, group in spatial_groups.items() if name.startswith(prefix)), temporal)
            group.append(parameter)
    optimizer_groups = [
        {'params': temporal, 'lr': .00024},
        {'params': vector_head.parameters(), 'lr': .00055}, {'params': graph_head.parameters(), 'lr': .00028},
    ]
    if recorded is not None:
        optimizer_groups.extend({'params': group, 'lr': .000035 if prefix=='image.backbone.' else .00015}
                                for prefix, group in spatial_groups.items() if group)
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=.0001)
    monitor = dataset.monitor_indices()
    if resumed is not None:
        optimizer.load_state_dict(resumed['optimizer'])
    else:
        history = []
        best, best_epoch = (0., comparison['epoch']) if args.focus_topology else (-1., None)
        baseline_models = (models if args.warm_start is None else configure_model(comparison, args.device))
        baseline = evaluate(dataset, baseline_models, monitor, initial_thresholds, args, prior,
                            calibrate=not args.focus_topology)
        del baseline_models
        atomic_json(args.output/'baseline-monitor.json', baseline)
        if args.focus_topology:
            copyfile(args.warm_start, args.output/'policy.pt')
    metadata = SimpleNamespace(routes=dataset.manifest['routes'])
    blank = SimpleNamespace(routes=[])
    full_check = None
    print(json.dumps({'eligible_frames': dataset.frames, 'map_labeled_frames': len(dataset.annotated_frames),
                      'monitor_frames': len(monitor), 'first_epoch': first_epoch,
                      'baseline_monitor_f1': baseline['map']['macro_f1'], **fit_config}), flush=True)
    for epoch in range(first_epoch, args.epochs + 1):
        torch.manual_seed(4618 + epoch)
        for module in models:
            module.train()
        order = dataset.shuffled_epoch(epoch, args.rare_repeats, args.raw_frames_per_epoch, focus_frames)
        total_loss = samples = 0
        started = time.monotonic()
        for step, (batch_indices, batch) in enumerate(batches(dataset, order, args, model, recorded)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device=='cuda'):
                loss = train_batch(batch, *models, dataset, prior, rank_centers=args.rank_centers,
                                   neighboring_anchors=args.neighboring_anchors, focus_topology=args.focus_topology,
                                   marking_semantics=args.marking_semantics)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite full Town15 fitting loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.)
            optimizer.step()
            samples += len(batch_indices)
            total_loss += float(loss.detach()) * len(batch_indices)
            if step % 128 == 0:
                print(json.dumps({'epoch': epoch, 'examples': samples, 'total': len(order), 'loss': total_loss/samples,
                                  'fps': round(samples/(time.monotonic()-started), 1)}), flush=True)
        score = evaluate(dataset, models, monitor, initial_thresholds, args, prior, calibrate=True, recorded=recorded)
        history.append({'epoch': epoch, 'trained_unique_frames': len(np.unique(order)), 'examples': samples,
                        'mean_loss': total_loss/samples, 'training_monitor': score})
        tuned = {**source['traffic_vectors']['thresholds'], **score['thresholds']}
        # Save a resumable version of every full pass and choose the best weights using training frames.
        save(args.output/'latest-policy.pt', model, vector_head, head_metadata, source, epoch,
             metadata, blank, graph_head, use_odometry_prior=prior, element_thresholds=tuned)
        selection_score = focused_ranking(score, baseline) if args.focus_topology else ranking(score)
        if selection_score > best:
            best, best_epoch = selection_score, epoch
            save(args.output/'policy.pt', model, vector_head, head_metadata, source, epoch,
                 metadata, blank, graph_head, use_odometry_prior=prior, element_thresholds=tuned)
        resume = {'cache_sha': dataset.manifest['checkpoint_sha256'], 'fit_config': fit_config,
                  'epoch': epoch, 'best': best, 'best_epoch': best_epoch,
                  'baseline': baseline, 'history': history, 'optimizer': optimizer.state_dict(),
                  'model': torch.load(args.output/'latest-policy.pt', map_location='cpu', weights_only=True)}
        temporary = run_state.with_suffix('.tmp')
        torch.save(resume, temporary)
        temporary.replace(run_state)
        atomic_json(args.output/'progress.json', {'best_epoch': best_epoch, 'history': history})
        print(json.dumps({'completed_epoch': epoch, 'best_epoch': best_epoch, 'map_f1': score['map']['macro_f1'],
                          'classes': {kind: row['f1'] for kind,row in score['map']['classes'].items()},
                          **({'focused_f1_changes': topology_gains(score, baseline)} if args.focus_topology else {}),
                          'successor_f1': score['directed_lane_graph']['successor_f1']}), flush=True)
        if best_epoch == epoch and meets_target(score) and (full_check is None or epoch - full_check[0] >= 3):
            verified = evaluate(dataset, models, np.arange(dataset.frames), score['thresholds'], args, prior,
                                calibrate=False, recorded=recorded)
            full_check = epoch, verified
            atomic_json(args.output/'full-training-check.json', {'epoch': epoch, **verified})
            if meets_target(verified):
                break
        if epoch - best_epoch >= args.patience:
            break

    best_checkpoint = torch.load(args.output/'policy.pt', map_location='cpu', weights_only=True)
    models = configure_model(best_checkpoint, args.device)
    final_thresholds = {kind:best_checkpoint['traffic_vectors']['thresholds'][kind] for kind in dataset.kinds}
    full = (full_check[1] if full_check is not None and full_check[0] == best_epoch else
            evaluate(dataset, models, np.arange(dataset.frames), final_thresholds, args, prior,
                     calibrate=False, recorded=recorded))
    seen_at_selection = np.zeros(dataset.frames, dtype=bool)
    for epoch in range(1, best_epoch + 1):
        seen_at_selection[dataset.shuffled_epoch(epoch, args.rare_repeats, args.raw_frames_per_epoch, focus_frames)] = True
    report = {'training_only': True, 'frames': dataset.frames, 'map_labeled_frames': len(dataset.annotated_frames),
              'routes': dataset.manifest['routes'], 'source_epoch': comparison['epoch'], 'selected_epoch': best_epoch,
              'epochs_completed': history[-1]['epoch'], 'baseline_monitor': baseline, 'all_training_frames': full,
              'training_stage_frames_through_selected_epoch': int(seen_at_selection.sum()),
              'overfit_target': {'minimum_class_f1': .90, 'minimum_successor_f1': .85, 'passed': meets_target(full)},
              'fit_config': fit_config, 'history': history}
    atomic_json(args.output/'report.json', report)
    selected = monitor[np.linspace(0, len(monitor)-1, min(len(monitor),128), dtype=int)]
    extra = [indices[np.linspace(0, len(indices)-1, min(len(indices),12), dtype=int)]
             for indices in dataset.rare if len(indices)]
    selected = np.unique(np.concatenate([selected, *extra]))
    if replay is not None:
        selected = replay
    with (args.output/'viewer-frames.jsonl').open('w') as out:
        evaluate(dataset, models, selected, final_thresholds, args, prior, calibrate=False, export=out, recorded=recorded)
    with (args.output/'viewer-baseline.jsonl').open('w') as out:
        evaluate(dataset, configure_model(comparison, args.device), selected, initial_thresholds, args, prior,
                 calibrate=False, export=out)
    print(json.dumps({'run_complete': True, 'frames': dataset.frames, 'full_train_map_f1': full['map']['macro_f1'],
                      'full_train_connectivity_f1': full['directed_lane_graph']['successor_f1']}), flush=True)


if __name__ == '__main__':
    main()
