"""Refine and score traffic vector proposals without changing the driving model."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from town15_element_targets import GEOMETRIES, STYLED
from town15_fit_cache import atomic_json
from traffic_vectors import TrafficVectorHead, traffic_loss
from train_bev_vectors import metrics
from train_joint_bev import load_model
from train_town15_elements import style_loss
from train_town15_full_fit import CUTS, CachedFrames, center_targets, fused_batch, replay_indices, summarize_classes


FOCUS = ('center_line', 'lane_divider', 'edge_line', 'direction_arrow', 'crosswalk')


def cache_batches(dataset, indices, device, batch_size, *, train=False):
    for start in range(0, len(indices), batch_size):
        rows = np.sort(indices[start:start + batch_size])
        paired = np.stack((dataset.arrays['previous'][rows], rows), axis=1)
        batch = {name:dataset.tensor(name, paired, device).float() for name in ('bev', 'detail')}
        batch['motion'] = dataset.tensor('motion', rows, device)
        if train:
            batch.update({key:dataset.tensor(key, rows, device) for key in ('cells', 'points', 'styles')})
        yield rows, batch


@torch.inference_mode()
def predict(dataset, indices, model, head, thresholds, args, prior):
    predictions, references, frames = [], [], []
    with dataset.reference_path.open('rb') as stream:
        for rows, batch in cache_batches(dataset, indices, args.device, args.batch_size):
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                shared, detail = fused_batch(model, batch, prior)
                output = head(detail, shared)
            predictions.extend(head.decode({kind:output[kind].float() for kind in thresholds}, thresholds))
            references.extend(dataset.references(rows, stream))
            frames.extend(rows.tolist())
    return predictions, references, frames


def score(predictions, references, kinds, thresholds=None):
    result, cuts = metrics(predictions, references, thresholds, kinds=kinds, score_cuts=CUTS,
                           match_m=.5, style_kinds=STYLED)
    return summarize_classes(result), cuts


def rank(row):
    return .8 * row['f1'] + .2 * row['recall']


def run(args):
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    torch.manual_seed(152415)
    dataset = CachedFrames(args.cache)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    source_report = json.loads(args.checkpoint.with_name('report.json').read_text())
    if source_report['routes'] != dataset.manifest['routes']:
        raise ValueError('The training split differs from the checkpoint report')
    traffic = checkpoint['traffic_vectors']
    source_head = traffic['heads'][0]
    base_epoch = source_report.get('map_epoch', source_report['selected_epoch'])
    original_thresholds = {kind:traffic['thresholds'][kind] for kind in dataset.kinds}
    base_model = load_model(checkpoint).to(args.device).eval().requires_grad_(False)
    prior = checkpoint.get('use_odometry_prior', False)
    head = TrafficVectorHead.from_checkpoint(source_head, add_refinement_kinds=FOCUS).to(args.device).eval().requires_grad_(False)
    head.refiners.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.refiners.parameters(), lr=.0012, weight_decay=.0001)

    replay_path = args.checkpoint.with_name('viewer-frames.jsonl')
    fixed = replay_indices(dataset, replay_path)
    monitor = np.setdiff1d(np.intersect1d(dataset.monitor_indices(), dataset.annotated_frames), fixed)
    training = np.setdiff1d(dataset.annotated_frames, np.union1d(fixed, monitor))
    rng = np.random.default_rng(152415)
    order = rng.permutation(training)
    focus_rows = [training[dataset.arrays['class_counts'][training, dataset.kinds.index(kind)] > 0] for kind in FOCUS]
    args.output.mkdir(exist_ok=True)
    baseline, references, _ = predict(dataset, monitor, base_model, head, dict.fromkeys(dataset.kinds, min(CUTS)), args, prior)
    initial, _ = score(baseline, references, dataset.kinds, original_thresholds)
    recalibrated, monitor_cuts = score(baseline, references, dataset.kinds)
    # Keep an unchanged baseline option, including its current operating threshold, per class.
    selected = {kind:(base_epoch, original_thresholds[kind], initial['classes'][kind]) for kind in dataset.kinds}
    for kind in FOCUS:
        row = recalibrated['classes'][kind]
        if row['f1'] >= selected[kind][2]['f1'] and rank(row) > rank(selected[kind][2]):
            selected[kind] = base_epoch, monitor_cuts[kind], row
    selected_weights = {}
    seen = set()
    history = []
    print(json.dumps({'map_epoch':base_epoch, 'monitor_frames':len(monitor), 'replay_frames':len(fixed),
                      'baseline':initial, 'focus':FOCUS}), flush=True)
    focus_positions = [dataset.kinds.index(kind) for kind in FOCUS]
    focus_shapes = {kind:dataset.shapes[kind] for kind in FOCUS}
    for stage in range(args.rounds):
        epoch = base_epoch + stage + 1
        start = stage * args.frames_per_round
        uniform = np.take(order, np.arange(start, start + args.frames_per_round), mode='wrap')
        enriched = [rng.choice(rows, min(len(rows), args.focus_per_class), replace=False) for rows in focus_rows]
        fitting = rng.permutation(np.unique(np.concatenate((uniform, *enriched))))
        seen.update(fitting.tolist())
        started = time.monotonic()
        total = n = 0
        edges = ('crosswalk',) if stage > 0 else ()
        for step, (_, batch) in enumerate(cache_batches(dataset, fitting, args.device, args.batch_size, train=True)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
                with torch.no_grad():
                    shared, detail = fused_batch(base_model, batch, prior)
                raw = head(detail, shared)
            output = {kind:raw[kind].float() for kind in FOCUS}
            cells, points, styles = (batch[key][:, focus_positions] for key in ('cells', 'points', 'styles'))
            loss = traffic_loss(output, center_targets(cells), cells, points, FOCUS, balance_confidence=True,
                                strict_centers=True, shapes=focus_shapes, geometries=GEOMETRIES, geometry_weight=12.,
                                rank_centers=True, geometry_ranked_anchors=FOCUS, fine_geometry=('crosswalk', 'direction_arrow'),
                                polygon_edges=edges, class_weights={'center_line':1.5, 'crosswalk':1.5})
            loss = loss + .3 * style_loss(output, cells, styles, FOCUS, shapes=focus_shapes)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite perception refinement loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.refiners.parameters(), 5.)
            optimizer.step()
            n += len(cells)
            total += float(loss.detach()) * len(cells)
            if step % 64 == 0:
                print(json.dumps({'round':epoch, 'frames':n, 'total':len(fitting), 'loss':total/n,
                                  'frames_per_second':round(n/(time.monotonic()-started))}), flush=True)
        proposals, references, _ = predict(dataset, monitor, base_model, head, dict.fromkeys(FOCUS, min(CUTS)), args, prior)
        trained, cuts = score(proposals, references, FOCUS)
        for kind, row in trained['classes'].items():
            previous = selected[kind][2]
            if row['f1'] >= previous['f1'] and rank(row) > rank(previous) and row['precision'] >= initial['classes'][kind]['precision'] - .07:
                selected[kind] = epoch, cuts[kind], row
                selected_weights[kind] = {key:value.detach().cpu().clone() for key,value in head.refiners[kind].state_dict().items()}
        history.append({'round':epoch, 'frames':n, 'loss':total/n, 'polygon_edges':list(edges), 'map':trained})
        atomic_json(args.output/'progress.json', {'history':history, 'selected':{kind:value[0] for kind,value in selected.items()}})
        print(json.dumps(history[-1]), flush=True)

    updated = TrafficVectorHead.from_checkpoint(source_head, add_refinement_kinds=tuple(selected_weights)).to(args.device).eval()
    for kind, weights in selected_weights.items():
        updated.refiners[kind].load_state_dict(weights)
    cuts = {kind:value[1] for kind,value in selected.items()}
    old, labels, ids = predict(dataset, fixed, base_model, TrafficVectorHead.from_checkpoint(source_head).to(args.device).eval(),
                               original_thresholds, args, prior)
    new, _, _ = predict(dataset, fixed, base_model, updated, cuts, args, prior)
    old_scores, _ = score(old, labels, dataset.kinds, original_thresholds)
    new_scores, _ = score(new, labels, dataset.kinds, cuts)
    chosen_epoch = max(value[0] for value in selected.values())
    candidate_source = {**source_head, 'state_dict':{key:value.detach().cpu() for key,value in updated.state_dict().items()},
                        'refinement_kinds':list(updated.refiners), 'supervised_classes':dataset.kinds,
                        'thresholds':{**traffic['thresholds'], **cuts}}
    policy = {**checkpoint, 'traffic_vectors':{**traffic, 'heads':[candidate_source], 'thresholds':candidate_source['thresholds']}}
    torch.save(policy, args.output/'policy.pt')
    old_rows = {row['index']:row for row in map(json.loads, replay_path.read_text().splitlines())}
    with (args.output/'viewer-frames.jsonl').open('x') as stream:
        for index, result in zip(ids, new, strict=True):
            stream.write(json.dumps({**old_rows[index], 'model':result}, separators=(',', ':')) + '\n')
    result = {'training_only':True, 'routes':dataset.manifest['routes'], 'map_epoch':chosen_epoch,
              'selected_epoch':checkpoint['epoch'], 'source_map_epoch':base_epoch, 'training_stage_unique_frames':len(seen),
              'monitor_frames':len(monitor), 'thresholds':cuts, 'refiner_epochs':{kind:value[0] for kind,value in selected.items()},
              'monitor_before':initial, 'monitor_after':summarize_classes({kind:value[2] for kind,value in selected.items()}),
              'same_186_frames':{'before':old_scores, 'after':new_scores}, 'match_m':.5, 'history':history}
    atomic_json(args.output/'report.json', result)
    print(json.dumps({'completed':True, 'training_stage_unique_frames':len(seen), 'map_epoch':chosen_epoch,
                      'replay_before':old_scores['macro_f1'], 'replay_after':new_scores['macro_f1']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'cache', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--frames-per-round', type=int, default=11000)
    parser.add_argument('--focus-per-class', type=int, default=1300)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    if min(args.rounds, args.frames_per_round, args.focus_per_class, args.batch_size) < 1:
        parser.error('Use positive training and batch sizes')
    run(args)
