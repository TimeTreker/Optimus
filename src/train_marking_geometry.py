"""Fit two marking-head objectives on audited Town15 frames with frozen sensor features."""

import argparse
from collections import defaultdict
from copy import deepcopy
from itertools import count
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from bev_policy import X_RANGE, Y_RANGE, camera_size, matches_sensor_rig
from bev_vector_recordings import VectorRecordings, temporal_inputs, temporal_pairs
from bev_vector_targets import OpenDriveVectors, feature_records
from export_road_context import RoadContext
from image_marking_targets import KINDS
from semantic_vectors import test_point_orders
from traffic_vectors import MAX_OFFSET_M, SHAPES, SIZE, RecordedTrafficVectors, targets_for, traffic_loss, vector_record
from train_bev_vectors import metrics, point_cost
from train_joint_bev import SCREEN_MIN_PRECISION, SCREEN_MIN_RECALL, load_model
from train_traffic_vectors import SCORE_CUTS


CUTS = (.02, *SCORE_CUTS)
QUALIFICATION_CUTS = (.005, .01, .015, *tuple(round(i / 100, 2) for i in range(2, 100, 2)), .99)
MARKING_SCREEN = (SCREEN_MIN_PRECISION, SCREEN_MIN_RECALL)
CLASSES = tuple(SHAPES)
HOST_BATCH = 8


def vector_points(record):
    points = np.asarray(record['points'])
    return points[:-1] if record['kind'] == 'crosswalk' else points


def encode(references, uncertain, centers):
    targets = targets_for([(ref['kind'], vector_points(ref)) for ref in references], centers)
    known = np.ones((len(CLASSES), *SIZE), dtype=np.bool_)
    for region in uncertain:
        index = CLASSES.index(region['kind'])
        distance = np.linalg.norm(centers - vector_points(region).mean(0), axis=-1)
        known[index] &= distance > 2.0
    return (*targets, known)


def cached_spatial(model, episode, indices, camera):
    """Compute frozen spatial features once per observation shared by overlapping temporal pairs."""
    pairs, motion = temporal_pairs(episode, indices)
    unique, inverse = np.unique(pairs, return_inverse=True)
    spatial, details = [], []
    for start in range(0, len(unique), HOST_BATCH):
        part = unique[start:start+HOST_BATCH]
        rgb = torch.from_numpy(episode['rgb'][part])
        lidar = torch.from_numpy(episode['lidar'][part])
        calibration = camera.expand(len(part), -1, -1) if camera is not None else None
        with torch.autocast('cpu', dtype=torch.bfloat16):
            bev, detail, _ = model.encode_spatial_bev(rgb, lidar, return_detail=True,
                                                      camera_calibration=calibration)
        spatial.append(bev.float())
        details.append(detail.float())
    return torch.cat(spatial), torch.cat(details), inverse.reshape(pairs.shape), torch.from_numpy(motion)


@torch.no_grad()
def cache(root, entries, split, model, checkpoint, map_hash, road, traffic_head, device, frozen=None,
          extra_captures=None, feature_cache=None):
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry['site']].append(entry)
    tensors, meta = [], []
    mapped = None
    for site, selected in sorted(grouped.items()):
        provenance = {(entry.get('map_name', 'Town15'), entry.get('map_sha256', map_hash)) for entry in selected}
        if len(provenance) != 1:
            raise ValueError(f'Conflicting audited map provenance at {site}')
        (site_map, site_hash), = provenance
        if split != 'train' and (site_map, site_hash) != ('Town15', map_hash):
            raise ValueError(f'Independent evaluation must use the frozen Town15 sites: {site}')
        directory = root / split / site
        if extra_captures is not None and split == 'train' and not directory.is_dir():
            directory = extra_captures / split / site
        data = VectorRecordings([directory], True, camera_size(checkpoint), site_map=site_map)
        if data.routes[0]['map_sha256'] != site_hash or not matches_sensor_rig(data.calibration, checkpoint):
            raise ValueError(f'Incompatible {site_map} recording at {site}')
        episode, = data.episodes
        rows = episode['rows']
        if frozen is None:
            requested = {entry['frame']:entry for entry in selected}
            indices = [i for i, row in enumerate(rows) if row['frame'] in requested]
            if len(indices) != len(requested):
                raise ValueError(f'Audited frame IDs changed at {site}')
        else:
            indices = list(range(0, len(rows), 3))
            if [rows[index]['frame'] for index in indices] != frozen[site]['frames']:
                raise ValueError(f'Held-out frame IDs changed at {site}')
        camera = model.camera_parameters(data.calibration)
        centers = traffic_head.centers.cpu().numpy()
        spatial = cached_spatial(model, episode, indices, camera) if device.type == 'cpu' else None
        for start in range(0, len(indices), HOST_BATCH):
            part = indices[start:start+HOST_BATCH]
            if spatial is None:
                rgb, lidar, motion = [x.to(device) for x in temporal_inputs(episode, part)]
                bev, detail = model.encode_bev(rgb, lidar, motion, return_detail=True, camera_calibration=camera)
            else:
                per_frame, detail_per_frame, packed_indices, all_motion = spatial
                batch_indices = packed_indices[start:start+len(part)]
                bev, detail = model.align_bev_history(per_frame[batch_indices], detail_per_frame[batch_indices],
                                                       all_motion[start:start+len(part)])
            encoded = []
            for index in part:
                frame = rows[index]['frame']
                if frozen is None:
                    entry = requested[frame]
                    expected = [mark['reference'] for mark in entry['supported']]
                    uncertain = entry['unverified']
                    view = entry['supported'][0]['camera'] if entry['supported'] else 'front'
                else:
                    entry = {}
                    expected = feature_records([item for item in road.features(rows, index) if item[0] in KINDS])
                    uncertain, view = [], 'front'
                meta.append({'split':split, 'site':site, 'frame':frame, 'expected':expected, 'uncertain':uncertain,
                             'camera':view, 'supported':entry.get('supported', []), 'row':rows[index]})
                encoded.append(encode(expected, uncertain, centers))
            labels = [torch.from_numpy(np.stack(group)) for group in zip(*encoded, strict=True)]
            batch = (bev.cpu().half(), detail.cpu().half(), *labels)
            if feature_cache is None:
                tensors.append(batch)
            else:
                arrays = [value.numpy() for value in batch]
                if mapped is None:
                    feature_cache.mkdir(parents=True, exist_ok=False)
                    mapped = [np.lib.format.open_memmap(feature_cache / f'{i}.npy', mode='w+', dtype=value.dtype,
                                                        shape=(len(entries), *value.shape[1:]))
                              for i, value in enumerate(arrays)]
                for destination, source in zip(mapped, arrays, strict=True):
                    destination[len(meta) - len(part):len(meta)] = source
        print(json.dumps({'cache':split, 'site':site, 'frames':len(indices)}), flush=True)
    if mapped is not None:
        if len(meta) != len(entries):
            raise ValueError('The feature cache and audited training frames differ')
        for destination in mapped:
            destination.flush()
        return TensorDataset(*(torch.from_numpy(column) for column in mapped)), meta
    return TensorDataset(*(torch.cat(parts) for parts in zip(*tensors, strict=True))), meta


def raw_predictions(head, batch, device):
    bev, detail = (x.to(device, dtype=torch.float32) for x in batch[:2])
    return head(detail, bev)


def points_from_cells(outputs, cells, truth, kind):
    category = CLASSES.index(kind)
    count = SHAPES[kind]
    valid = cells[:, category] >= 0
    rows, _ = torch.where(valid)
    index = cells[:, category][valid].long()
    raw = outputs[kind][:, 1:].flatten(2)[rows, :, index].reshape(-1, count, 2)
    expected = truth[:, category][valid][:, :count].float()
    return raw * MAX_OFFSET_M, expected * MAX_OFFSET_M, rows, index


def sampled_contour(points):
    next_points = points.roll(-1, dims=1)
    fractions = points.new_tensor([0., .25, .5, .75]).view(1, 1, 4, 1)
    return (points.unsqueeze(2) + (next_points - points).unsqueeze(2) * fractions).flatten(1, 2)


def contour_gap(points, polygon):
    start = polygon[:, None]
    edge = polygon.roll(-1, dims=1)[:, None] - start
    delta = points[:, :, None] - start
    segment = (delta * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-5)
    nearest = delta - segment.clamp(0., 1.).unsqueeze(-1) * edge
    return nearest.square().sum(-1).amin(dim=-1).clamp_min(1e-8).sqrt()


def shape_loss(outputs, cells, truth):
    losses = []
    for kind in KINDS:
        raw, expected, _, _ = points_from_cells(outputs, cells, truth, kind)
        if not len(raw):
            continue
        center = F.smooth_l1_loss(raw.mean(1), expected.mean(1), beta=.5)
        if kind == 'stop_line':
            segment = raw[:, 1] - raw[:, 0]
            target = expected[:, 1] - expected[:, 0]
            directional = 1 - F.cosine_similarity(segment, target).abs().clamp(max=1)
            length = F.smooth_l1_loss(segment.norm(dim=-1), target.norm(dim=-1), beta=.5)
            losses.append(center + .9 * directional.mean() + .5 * length)
        else:
            forward = contour_gap(sampled_contour(raw), expected)
            backward = contour_gap(sampled_contour(expected), raw)
            boundary = (forward.mean() + backward.mean()) / 2
            losses.append(center + boundary)
    return sum(losses) / max(1, len(losses))


def cell_ranking_loss(outputs, heatmap, known):
    """Teach target grids to outscore nearby peaks and confident background grids."""
    losses = []
    for kind in KINDS:
        index = CLASSES.index(kind)
        logits = outputs[kind][:, 0]
        positive = heatmap[:, index] == 1
        negative = known[:, index] & ~positive
        background = logits.masked_fill(~negative, -torch.inf)
        nearby = F.max_pool2d(background[:, None], 3, stride=1, padding=1)[:, 0]
        labels = positive & nearby.isfinite()
        if labels.any():
            losses.append(F.softplus(.75 + nearby[labels] - logits[labels]).mean())
        batches, _, _ = positive.nonzero(as_tuple=True)
        if batches.numel():
            hard = background.flatten(1).topk(8, dim=1).values[batches]
            losses.append(F.softplus(1.5 + hard - logits[positive][:, None]).mean())
    return torch.stack(losses).mean() if losses else heatmap.new_zeros((), dtype=torch.float32)


def nearby_geometry_loss(outputs, heatmap, cells, truth, known, centers):
    """Decode the same geometry at adjacent grids that can win peak selection."""
    losses = []
    directions = cells.new_tensor(((-1, 0), (0, -1), (0, 1), (1, 0)))
    for kind in KINDS:
        category, size = CLASSES.index(kind), SHAPES[kind]
        valid = cells[:, category] >= 0
        labels, _ = torch.where(valid)
        ids = cells[:, category][valid].long()
        row, col = ids // SIZE[1], ids % SIZE[1]
        adjacent = torch.stack((row, col), dim=1)[:, None] + directions
        u, v = adjacent.unbind(-1)
        inside = (u >= 0) & (u < SIZE[0]) & (v >= 0) & (v < SIZE[1])
        target, which = torch.where(inside)
        row, col, batch = u[target, which], v[target, which], labels[target]
        eligible = known[batch, category, row, col] & (heatmap[batch, category, row, col] < 1)
        row, col, batch, target = (value[eligible] for value in (row, col, batch, target))
        _, inverse, counts = torch.unique((batch * SIZE[0] + row) * SIZE[1] + col,
                                          return_inverse=True, return_counts=True)
        unambiguous = counts[inverse] == 1
        row, col, batch, target = (value[unambiguous] for value in (row, col, batch, target))
        if not batch.numel():
            continue
        expected = truth[:, category][valid][:, :size].float() * MAX_OFFSET_M
        expected = expected[target] + centers.flatten(0, 1)[ids[target], None]
        vertices = outputs[kind][batch, 1:, row, col].reshape(-1, size, 2) * MAX_OFFSET_M
        vertices = vertices + centers[row, col, None]
        orders = torch.stack(test_point_orders(expected, size > 2))
        discrepancy = F.smooth_l1_loss(vertices.expand_as(orders), orders, beta=.25, reduction='none')
        losses.append(discrepancy.mean((-1, -2)).amin(0).mean())
    return sum(losses) / max(1, len(losses))


def passes_marking_screen(values):
    return all(row['targets'] and row['precision'] >= SCREEN_MIN_PRECISION and row['recall'] >= SCREEN_MIN_RECALL
               for row in values['matches']['0.5'].values())


class MarkingBatches:
    """Distribute scarce positive frames over batches while visiting every frame once."""

    def __init__(self, cells, batch_size, seed):
        stop, crossing = (cells[:, CLASSES.index(kind)].ge(0).any(1) for kind in KINDS)
        category = stop.int() + 2 * crossing.int()
        self.groups = [(category == group).nonzero().flatten() for group in (3, 1, 2, 0)]
        self.count = (len(cells) + batch_size - 1) // batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.count

    def __iter__(self):
        buckets = [[] for _ in range(self.count)]
        cursor = 0
        for group in self.groups:
            order = torch.randperm(len(group), generator=self.generator)
            for index in group[order].tolist():
                buckets[cursor % self.count].append(index)
                cursor += 1
        batch_order = torch.randperm(self.count, generator=self.generator).tolist()
        yield from (buckets[index] for index in batch_order)


@torch.no_grad()
def score(head, data, records, device, thresholds=None, retain=False, prefer_loose_tiebreak=False,
          qualification=False):
    head.eval()
    cuts = QUALIFICATION_CUTS if qualification else CUTS
    predicted, oracle_frames = [], []
    oracle = {kind:{'points':[], 'centers':[]} for kind in KINDS}
    for batch in DataLoader(data, batch_size=HOST_BATCH):
        raw = raw_predictions(head, batch, device)
        valid_heatmap, cells, truth = [value.to(device) for value in (batch[-1], batch[-3], batch[-2])]
        for kind in KINDS:
            valid = valid_heatmap[:, CLASSES.index(kind)]
            raw[kind][:, 0].masked_fill_(~valid, -torch.inf)
        predicted.extend(head.decode(raw, dict.fromkeys(KINDS, min(cuts))))
        available = [[] for _ in range(len(batch[0]))]
        for kind in KINDS:
            estimate, target, rows, index = points_from_cells(raw, cells, truth, kind)
            error = torch.stack([(estimate - coords).norm(dim=-1).mean(-1)
                                 for coords in test_point_orders(target, kind == 'crosswalk')]).amin(0)
            oracle[kind]['points'].extend(error.tolist())
            oracle[kind]['centers'].extend((estimate.mean(1) - target.mean(1)).norm(dim=-1).tolist())
            if retain:
                vertices = estimate + head.centers.flatten(0, 1)[index, None]
                for row, points in zip(rows.tolist(), vertices.tolist(), strict=True):
                    available[row].append(vector_record(kind, points))
        if retain:
            oracle_frames.extend(available)
    references = [item['expected'] for item in records]
    strict, thresholds = metrics(predicted, references, thresholds, kinds=KINDS, score_cuts=cuts, match_m=.5,
                                 screen=MARKING_SCREEN if qualification else None)
    if prefer_loose_tiebreak:
        empty = tuple(kind for kind in KINDS if strict[kind]['matched'] == 0)
        if empty:
            _, fallback = metrics(predicted, references, kinds=empty, score_cuts=cuts, match_m=1.5)
            thresholds.update(fallback)
            strict, _ = metrics(predicted, references, thresholds, kinds=KINDS, match_m=.5)
    values = {'thresholds':thresholds, 'matches':{'0.5':strict}, 'oracle_target_cell':{}}
    values['matches']['1.5'] = metrics(predicted, references, thresholds, kinds=KINDS, match_m=1.5)[0]
    for kind, errors in oracle.items():
        geometry = np.array(errors['points'])
        values['oracle_target_cell'][kind] = {
            'targets':len(geometry), 'median_point_error_m':float(np.median(geometry)),
            'median_center_error_m':float(np.median(errors['centers'])),
            'within_0_5_m':int((geometry <= .5).sum())}
    if not retain:
        return values
    coverage = dict.fromkeys(KINDS, 0)
    for estimates, labels in zip(predicted, references, strict=True):
        for kind in KINDS:
            proposals = [item for item in estimates if item['kind'] == kind]
            expected = [item for item in labels if item['kind'] == kind]
            if proposals and expected:
                coverage[kind] += int((point_cost(proposals, expected).min(axis=0) <= .5).sum())
    values['low_score_candidate_coverage_at_0_5_m'] = {'minimum_score':min(cuts), 'labels_with_candidate':coverage}
    filtered = [[item for item in frame if item['score'] >= thresholds[item['kind']]] for frame in predicted]
    return values, filtered, oracle_frames


def train(name, base_head, data, training_report, device, args, validation=None, warm_start=None):
    head = deepcopy(base_head)
    initial_epoch = 0
    if warm_start is not None:
        head.load_state_dict(warm_start['weights'])
        initial_epoch = warm_start['epoch']
    head.requires_grad_(True)
    for kind, layer in head.outputs.items():
        if kind not in KINDS:
            layer.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in head.parameters() if p.requires_grad), lr=args.lr, weight_decay=.0002)
    scheduler = None
    if args.qualification:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=2,
                                                               threshold=.002, threshold_mode='abs', min_lr=args.lr / 16)
    shuffle_seed = args.seed + int(warm_start is not None)
    if name == 'balanced':
        loader = DataLoader(data, batch_sampler=MarkingBatches(data.tensors[3], args.fit_batch_size, shuffle_seed))
    else:
        loader = DataLoader(data, batch_size=args.fit_batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(shuffle_seed))
    history, best = [], None
    best_progress, stagnant = 0., 0
    exit_reason = 'epoch_budget'
    checkpoint_path = args.output / f'{name}.pt'

    def save_head(weights, thresholds, epoch):
        staging = checkpoint_path.with_suffix('.tmp')
        torch.save({'weights':{key:value.cpu() for key, value in weights.items()}, 'thresholds':thresholds,
                    'epoch':epoch, 'starting_checkpoint':str(args.checkpoint)}, staging)
        staging.replace(checkpoint_path)

    first_epoch = 0 if warm_start else 1
    epochs = count(first_epoch) if args.qualification else range(first_epoch, args.epochs + 1)
    for additional in epochs:
        epoch = initial_epoch + additional
        average_loss = None
        if additional:
            head.train()
            running = 0.
            for step, batch in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                if device.type == 'cpu':
                    with torch.autocast('cpu',dtype=torch.bfloat16):
                        raw = raw_predictions(head, batch, device)
                    raw = {kind:output.float() for kind,output in raw.items()}
                else:
                    raw = raw_predictions(head, batch, device)
                heatmap, cells, truth, known = (x.to(device) for x in batch[2:])
                loss = traffic_loss(raw, heatmap, cells, truth, KINDS, geometry_aware=True, known=known,
                                    balance_confidence=name == 'balanced')
                if name in {'geometry', 'ranked', 'balanced'}:
                    loss = loss + args.geometry_weight * shape_loss(raw, cells, truth)
                if name == 'ranked':
                    loss = loss + args.rank_weight * cell_ranking_loss(raw, heatmap, known)
                if name == 'balanced':
                    loss = loss + .3 * nearby_geometry_loss(raw, heatmap, cells, truth, known, head.centers)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss for {name}')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
                optimizer.step()
                running += loss.item()
                if args.qualification and step % 500 == 0:
                    print(json.dumps({'head':name, 'epoch':epoch, 'batches':step, 'total_batches':len(loader),
                                      'loss':running/step}), flush=True)
            average_loss = running / len(loader)
        if additional in (0, 1, args.epochs) or additional % args.evaluate_every == 0:
            row = {'epoch':epoch, 'additional_epochs':additional, 'loss':average_loss}
            if not validation or not args.skip_interim_train_scores or additional == args.epochs:
                row['train'] = score(head, *training_report, device)
            if validation is not None:
                val_data, val_rows = validation
                selection = score(head, val_data, val_rows, device, prefer_loose_tiebreak=True,
                                  qualification=args.qualification)
                row['validation'] = selection
            else:
                selection = row['train']
            qualified = bool(args.qualification and passes_marking_screen(selection))
            ranking = (qualified, np.mean([selection['matches']['0.5'][kind]['f1'] for kind in KINDS]),
                       np.mean([selection['matches']['1.5'][kind]['f1'] for kind in KINDS]) if validation else 0.,
                       -sum(selection['oracle_target_cell'][kind]['median_point_error_m'] for kind in KINDS))
            if best is None or ranking > best[0]:
                best = (ranking, epoch, deepcopy(head.state_dict()), selection['thresholds'])
                if args.qualification:
                    save_head(best[2], best[3], epoch)
            history.append(row)
            print(json.dumps({'head':name, 'epoch':epoch, 'loss':row['loss'], 'selection_f1':ranking[1],
                              'validation_passed':qualified, 'learning_rate':optimizer.param_groups[0]['lr'],
                              'split':'validation' if validation else 'train', 'best_epoch':best[1]}), flush=True)
            if args.qualification:
                if qualified and additional:
                    exit_reason = 'validation_passed'
                    break
                scheduler.step(float(ranking[1]))
                if ranking[1] > best_progress + .002:
                    best_progress, stagnant = ranking[1], 0
                else:
                    stagnant += 1
                if stagnant >= args.validation_patience and additional >= 8:
                    exit_reason = 'validation_plateau'
                    break
    ranking, epoch, weights, thresholds = best
    head.load_state_dict(weights)
    if not args.qualification:
        save_head(weights, thresholds, epoch)
    return head, thresholds, {'start_epoch':initial_epoch, 'best_epoch':epoch, 'history':history,
                              'validation_passed':ranking[0], 'exit_reason':exit_reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--extra-captures', type=Path, help='Additional Town15 training recordings')
    parser.add_argument('--feature-cache', type=Path, help='Place the training tensor cache on a storage volume')
    parser.add_argument('--train-score-frames', type=int, help='Limit reported training metrics to a systematic sample')
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--frozen-test', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=100,
                        help='Epoch count, or an interim reporting point when training for qualification')
    parser.add_argument('--evaluate-every', type=int, default=10)
    parser.add_argument('--fit-batch-size', type=int, default=HOST_BATCH)
    parser.add_argument('--threads', type=int, default=10)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--geometry-weight', type=float, default=1.)
    parser.add_argument('--rank-weight', type=float, default=.25)
    parser.add_argument('--seed', type=int, default=9130)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--select-on-validation', action='store_true',
                        help='Choose thresholds and retrained checkpoints on the separate audited validation sites')
    parser.add_argument('--skip-interim-train-scores', action='store_true',
                        help='Score intermediate checkpoints on validation only')
    parser.add_argument('--qualification', action='store_true',
                        help='Advance through recipes until a validation-selected candidate passes on the fixed test')
    parser.add_argument('--validation-patience', type=int, default=10)
    parser.add_argument('--resume-heads', type=Path,
                        help='Start from the two selected head weights and restart the optimizer')
    parser.add_argument('--heads', nargs='+', choices=('original_loss','geometry','ranked','balanced'),
                        default=('original_loss','geometry'))
    parser.add_argument('--town15-only', action='store_true')
    args = parser.parse_args()
    if (min(args.epochs, args.evaluate_every, args.fit_batch_size, args.threads) < 1
            or min(args.lr, args.geometry_weight, args.rank_weight) <= 0):
        parser.error('Use positive fitting settings')
    if args.train_score_frames is not None and (args.train_score_frames < 1 or not args.select_on_validation):
        parser.error('A sampled training report requires a positive frame limit and validation selection')
    if args.qualification and (not args.select_on_validation or args.validation_patience < 3):
        parser.error('Qualification requires validation selection and patience of at least three evaluations')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    audit = json.loads(args.audit.read_text())
    if args.town15_only and any(entry.get('map_name', 'Town15') != 'Town15'
                                for entries in audit['frames'].values() for entry in entries):
        raise ValueError('This run accepts Town15 captures only')
    frozen = json.loads(args.frozen_test.read_text())['site_frames']
    context = RoadContext(args.map.read_text())
    if audit['map_sha256'] != context.map_sha256:
        raise ValueError('Audited labels must match Town15')
    road = OpenDriveVectors(context, (X_RANGE, Y_RANGE))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if args.resume_heads is not None:
        prior = json.loads((args.resume_heads / 'report.json').read_text())
        if (prior['starting_checkpoint'] != str(args.checkpoint) or prior['map_sha256'] != context.map_sha256
                or prior['geometry_weight'] != args.geometry_weight):
            raise ValueError('Continuation requires the same starting architecture, map, and geometry weight')
        if prior['audit'] != str(args.audit):
            previous = json.loads(Path(prior['audit']).read_text())['frames']
            current = audit['frames']
            for split in ('train', 'validation'):
                by_id = {(row['site'], row['frame']):row for row in current[split]}
                if any(by_id.get((row['site'], row['frame'])) != row for row in previous[split]):
                    raise ValueError(f'Continuation requires prior {split} labels and split to be preserved')
    model = load_model(checkpoint).to(device).requires_grad_(False).eval()
    model.image.cpu_bf16 = device.type == 'cpu'
    traffic = RecordedTrafficVectors(checkpoint['traffic_vectors'], checkpoint['calibration'])
    ((head, _, temporal),) = traffic.heads
    if not (traffic.learned_detail and temporal and model.high_res_detail_config):
        raise ValueError('Expected the V8 traffic-detail head')
    head.to(device).requires_grad_(False).eval()
    splits = {split:{entry['site'] for entry in entries} for split, entries in audit['frames'].items()}
    if splits['train'] & splits['validation'] or set(frozen) & (splits['train'] | splits['validation']):
        raise ValueError('Training, validation, and test routes must be separate')

    def make(split, entries, expected=None):
        return cache(args.collection, entries, split, model, checkpoint, context.map_sha256,
                     road, head, device, frozen=expected, extra_captures=args.extra_captures,
                     feature_cache=args.feature_cache if split == 'train' else None)

    training, train_rows = make('train', audit['frames']['train'])
    validation, val_rows = make('validation', audit['frames']['validation'])
    if args.train_score_frames is not None and args.train_score_frames < len(train_rows):
        selected = np.linspace(0, len(train_rows), args.train_score_frames, endpoint=False, dtype=int).tolist()
        training_report = Subset(training, selected), [train_rows[index] for index in selected]
    else:
        training_report = training, train_rows
    start = (score(head, validation, val_rows, device, prefer_loose_tiebreak=True, qualification=args.qualification)
             if args.select_on_validation else score(head, training, train_rows, device))
    selection = 'mean validation F1 at 0.5 m, then F1 at 1.5 m' if args.select_on_validation else 'mean training F1 at 0.5 m'
    report = {'epochs':args.epochs, 'starting_checkpoint':str(args.checkpoint), 'audit':str(args.audit),
              'map_sha256':context.map_sha256, 'seed':args.seed, 'fit_selection':selection,
              'geometry_weight':args.geometry_weight, 'rank_weight':args.rank_weight,
              'marking_screen':{'match_m':.5, 'precision':SCREEN_MIN_PRECISION, 'recall':SCREEN_MIN_RECALL},
              'learning_rate':args.lr, 'fitting_frames':len(train_rows),
              'fit_batch_size':args.fit_batch_size,
              'device':args.device, 'cpu_spatial_bf16':device.type=='cpu',
              'resume_heads':str(args.resume_heads) if args.resume_heads else None, 'results':{}}
    if args.qualification:
        report['qualified_head'] = None
    models = {'starting':(head, start['thresholds'])}
    test_set = None
    for name in dict.fromkeys(args.heads):
        holdout = (validation, val_rows) if args.select_on_validation else None
        warm = None
        if args.resume_heads is not None:
            path = args.resume_heads / f'{name}.pt'
            if name in {'ranked', 'balanced'} and not path.is_file():
                path = args.resume_heads / 'geometry.pt'
            warm = torch.load(path, map_location='cpu', weights_only=True)
        updated, thresholds, stats = train(name, head, training, training_report, device, args,
                                           validation=holdout, warm_start=warm)
        models[name] = (updated, thresholds)
        report['results'][name] = stats
        if args.qualification and stats['validation_passed']:
            if test_set is None:
                test_set = make('test', [{'site':site} for site in frozen], frozen)
            check = score(updated, *test_set, device, thresholds=thresholds, qualification=True)
            passed = passes_marking_screen(check)
            print(json.dumps({'head':name, 'held_out_passed':passed, 'markings':check['matches']['0.5']}), flush=True)
            if passed:
                report['qualified_head'] = name
                break
    if test_set is None:
        test_set = make('test', [{'site':site} for site in frozen], frozen)
    test, test_rows = test_set
    if len(test_rows) != 209:
        raise ValueError('Expected the same 209 Town15 test frames')
    report['evaluated_frames'] = {'train':len(training_report[1]), 'validation':len(val_rows), 'test':len(test_rows)}
    report['test_site_frames'] = {site:config['frames'] for site, config in frozen.items()}
    replay = {}
    for split, data, rows in [('train', *training_report), ('validation', validation, val_rows),
                              ('test', test, test_rows)]:
        for name, (candidate, thresholds) in models.items():
            results, free, oracle = score(candidate, data, rows, device, thresholds, retain=True,
                                          qualification=args.qualification)
            if split == 'test' and args.qualification:
                routes = defaultdict(list)
                for row, predictions in zip(rows, free, strict=True):
                    routes[row['site']].append((predictions, row['expected']))
                results['routes_at_0_5_m'] = {
                    site:metrics(*zip(*frames), thresholds, kinds=KINDS, match_m=.5)[0]
                    for site, frames in routes.items()}
            report['results'].setdefault(name, {})[split] = results
            replay.setdefault(split, rows)
            for row, detected, forced in zip(rows, free, oracle, strict=True):
                row.setdefault('model', {})[name] = {'free':detected, 'oracle':forced}
    for result in report['results'].values():
        result['marking_screen_passed'] = all(passes_marking_screen(result[split]) for split in ('validation', 'test'))
    with (args.output / 'report.json').open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
    with (args.output / 'replay.json').open('x') as output:
        json.dump(replay, output, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main()
