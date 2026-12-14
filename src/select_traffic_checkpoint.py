"""Freeze a combined Town15 vector checkpoint using validation recordings only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from bev_policy import camera_size
from bev_vector_recordings import VectorRecordings
from evaluate_bev_vectors import evaluate, references
from export_road_context import RoadContext
from traffic_vectors import HEIGHTS, SHAPES, TrafficProjection, TrafficVectorHead
from train_bev_vectors import metrics
from train_traffic_vectors import SCORE_CUTS


EXTENDED_KINDS = ('traffic_light', 'speed_marking', 'stop_marking')


@torch.inference_mode()
def score_traffic(candidates, main, additional, context):
    projection = TrafficProjection(main.calibration)
    models, predictions = [], []
    extra_routes = {route['route'] for route in additional.routes} if additional else set()
    for candidate in candidates:
        trained = set(candidate['trained_routes'])
        if trained & {route['route'] for route in main.routes}:
            raise ValueError('Traffic checkpoint saw a frozen validation site during training')
        kinds = tuple(kind for kind in candidate['validation']
                      if kind not in EXTENDED_KINDS or additional and not trained & extra_routes)
        temporal = candidate.get('temporal', False)
        head = TrafficVectorHead(temporal)
        head.load_state_dict(candidate['state_dict'])
        models.append((head.eval(), temporal, kinds))
        predictions.append(([], []))
    truth = []
    datasets = (main, additional) if additional else (main,)
    for split, dataset in enumerate(datasets):
        selections = [np.arange(len(episode['rows'])) for episode in dataset.episodes]
        truth.append([row for episode in references(dataset, selections, context, True) for row in episode])
        for route, episode, indices in zip(dataset.routes, dataset.episodes, selections):
            for first in range(0, len(indices), 16):
                batch = indices[first:first+16]
                active = [(i, head, temporal, dict.fromkeys((k for k in kinds if not split or k in EXTENDED_KINDS),
                           min(SCORE_CUTS))) for i, (head, temporal, kinds) in enumerate(models)]
                if any(cuts for _, _, _, cuts in active):
                    temporal_required = any(temporal and cuts for _, _, temporal, cuts in active)
                    feature = projection.recorded_features(Path(route['path']), episode['rows'], batch,
                                                           temporal_required).half().float()
                    for i, head, temporal, cuts in active:
                        if cuts:
                            view = feature if temporal else feature[:, :4*len(HEIGHTS)]
                            predictions[i][split].extend(head.decode(head(view), cuts))
    results = []
    for (_, _, kinds), (main_pred, extra_pred) in zip(models, predictions):
        scores, cuts = metrics(main_pred, truth[0], kinds=[k for k in kinds if k not in EXTENDED_KINDS],
                               score_cuts=SCORE_CUTS)
        extra_kinds = [k for k in kinds if k in EXTENDED_KINDS]
        if extra_kinds:
            supplemental, thresholds = metrics(main_pred+extra_pred, truth[0]+truth[1], kinds=extra_kinds,
                                               score_cuts=SCORE_CUTS)
            scores.update(supplemental)
            cuts.update(thresholds)
        results.append((scores, {k: cuts[k] for k, stat in scores.items() if stat['targets'] and stat['matched']}))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--base', type=Path, nargs='+', required=True)
    parser.add_argument('--traffic', type=Path, nargs='+', required=True)
    parser.add_argument('--validation', type=Path, nargs='+', required=True)
    parser.add_argument('--extra-validation', type=Path, nargs='+', default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.threads < 1:
        parser.error('Choose positive threads and a new output directory')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    context = RoadContext(args.map.read_text())
    dataset = VectorRecordings(args.validation, True)
    if any(route['site']['split'] != 'validation' or route['map_sha256'] != context.map_sha256
           for route in dataset.routes):
        raise ValueError('Core checkpoint selection requires the frozen validation split')
    extra = VectorRecordings(args.extra_validation, True) if args.extra_validation else None
    if extra and (extra.calibration != dataset.calibration or any(
            route['site']['split'] != 'train' or route['map_sha256'] != context.map_sha256 for route in extra.routes)):
        raise ValueError('Supplemental validation requires separate recordings from the original training split')
    indices = [np.arange(len(episode['rows'])) for episode in dataset.episodes]
    truth = references(dataset, indices, context, False)
    core = []
    for candidate in args.base:
        size = camera_size(torch.load(candidate, weights_only=True, map_location='cpu'))
        observations = dataset if dataset.image_size == size else VectorRecordings(args.validation, True, size)
        core.append(evaluate(candidate, observations, indices, truth, 'validation'))
    chosen = max(range(len(core)), key=lambda i: sum(core[i]['overall'][kind]['f1']
                                                    for kind in ('road_boundary', 'lane_marking')))
    base = torch.load(args.base[chosen], weights_only=True, map_location='cpu')
    candidates = []
    for path in args.traffic:
        candidate = torch.load(path, weights_only=True, map_location='cpu')
        if (candidate['calibration'] != base['calibration'] or candidate['map_sha256'] != context.map_sha256
                or set(candidate['trained_routes']) & set(candidate['validation_routes'])):
            raise ValueError(f'Mismatched or leaky traffic checkpoint {path}')
        candidates.append(candidate)
    rescored = score_traffic(candidates, dataset, extra, context)
    decisions = {}
    for kind in SHAPES:
        supported = [i for i, (_, thresholds) in enumerate(rescored) if kind in thresholds]
        if not supported:
            continue
        winner = max(supported, key=lambda i: rescored[i][0][kind]['f1'])
        baseline = core[chosen]['overall'].get(kind)
        if baseline and baseline['f1'] >= rescored[winner][0][kind]['f1']:
            continue
        decisions[kind] = winner
    heads, source_rows = [], []
    for index, (path, candidate) in enumerate(zip(args.traffic, candidates)):
        scores, thresholds = rescored[index]
        thresholds = {kind: thresholds[kind] for kind, winner in decisions.items() if winner == index}
        if thresholds:
            heads.append({'state_dict': candidate['state_dict'], 'thresholds': thresholds,
                          'epoch': candidate['epoch'], 'temporal': candidate.get('temporal', False)})
        source_rows.append({'checkpoint': str(path), 'epoch': candidate['epoch'],
                            'included_kinds': list(thresholds), 'validation': scores,
                            'trained_routes': candidate['trained_routes'],
                            'validation_routes': candidate['validation_routes']})
    thresholds = {kind: rescored[i][1][kind] for kind, i in decisions.items()}
    base['traffic_vectors'] = {
        'schema': 'town15-combined-traffic-vectors/v1',
        'epoch': max(head['epoch'] for head in heads) if heads else 0,
        'heads': heads, 'thresholds': thresholds, 'calibration': base['calibration'],
        'trained_routes': sorted({route for source in source_rows if source['included_kinds']
                                  for route in source['trained_routes']}),
        'validation_routes': sorted({route for source in source_rows if source['included_kinds']
                                      for route in source['validation_routes']}),
    }
    args.output.mkdir(parents=True)
    weights = args.output / 'policy.pt'
    torch.save(base, weights)
    report = {'schema': 'town15-combined-vector-selection/v1',
              'selected_core': core[chosen]['checkpoint'], 'core_candidates': core, 'traffic_candidates': source_rows,
              'selected_traffic': {kind: str(args.traffic[i]) for kind, i in decisions.items()},
              'active_kinds': list(dict.fromkeys((*base['semantic_vectors']['thresholds'], *thresholds))),
              'checkpoint_sha256': sha256(weights.read_bytes()).hexdigest()}
    (args.output / 'selection.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'core': report['selected_core'], 'traffic': report['selected_traffic']}), flush=True)


if __name__ == '__main__':
    main()
