"""Choose a successor operating point on the frozen Town15 training monitor."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from train_town15_full_fit import CachedFrames, atomic_json, batches, configure_model, evaluate, fused_batch, replay_indices


LANE_CUTS = np.array((.25, .35, .40, .45, .50, .55, .60, .65, .70, .80))
EDGE_CUTS = np.array((.01, .02, .04, .06, .08, .10, .12, .15, .18, .20, .25, .30, .35, .40, .45, .50, .60, .70))


class GraphThresholdSweep:
    def __init__(self):
        self.lanes = np.zeros((len(LANE_CUTS), 2), dtype=np.int64)
        self.edges = np.zeros((len(LANE_CUTS), len(EDGE_CUTS), 2), dtype=np.int64)
        self.target_lanes = self.target_edges = 0

    def update(self, presence, center, edge_scores, truth, known, positive):
        self.target_lanes += len(truth)
        self.target_edges += int(positive.sum())
        distance = np.linalg.norm(center[:, None] - truth[None], axis=-1).mean(-1)
        for i, cut in enumerate(LANE_CUTS):
            selected = np.flatnonzero(presence >= np.float32(cut))
            indices, target = linear_sum_assignment(distance[selected])
            query = selected[indices]
            close = distance[query, target] <= 1.
            query, target = query[close], target[close]
            self.lanes[i] += [len(selected), len(query)]
            trusted = known[np.ix_(target, target)]
            confidence = edge_scores[np.ix_(query, query)][trusted]
            positives = positive[np.ix_(target, target)][trusted]
            cuts = np.searchsorted(EDGE_CUTS.astype(confidence.dtype), confidence, side='right')
            for j, selected_cuts in enumerate((cuts, cuts[positives])):
                counts = np.bincount(selected_cuts, minlength=1 + len(EDGE_CUTS))
                self.edges[i, :, j] += counts[:0:-1].cumsum()[::-1]

    def results(self):
        for i, lane_cut in enumerate(LANE_CUTS):
            predicted_lanes, close_lanes = self.lanes[i]
            for j, edge_cut in enumerate(EDGE_CUTS):
                predicted, true = self.edges[i, j]
                yield {'thresholds': {'lane_threshold':float(lane_cut), 'edge_threshold':float(edge_cut)},
                       'lane_precision':float(close_lanes / max(1, predicted_lanes)),
                       'lane_recall':float(close_lanes / max(1, self.target_lanes)),
                       'successor_precision':float(true / max(1, predicted)),
                       'successor_recall':float(true / max(1, self.target_edges)),
                       'successor_f1':float(2*true / max(1, predicted + self.target_edges))}


@torch.inference_mode()
def score_candidates(checkpoint, dataset, args):
    model, _, graph = configure_model(checkpoint,args.device)
    return sweep_graph(model, graph, dataset, args, checkpoint['use_odometry_prior'])


@torch.inference_mode()
def sweep_graph(model, graph, dataset, args, prior):
    model.eval()
    graph.eval()
    sweep = GraphThresholdSweep()
    for indices, batch in batches(dataset, dataset.monitor_indices(), args, model):
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == 'cuda'):
            shared, detail = fused_batch(model,batch,prior)
            raw = graph(shared, detail)
        centers = raw['center'].float().cpu().numpy()
        presence = raw['presence'].float().sigmoid().cpu().numpy()
        scores = raw['edges'].float().sigmoid().cpu().numpy()
        for i,index in enumerate(indices):
            if not dataset.arrays['annotated'][index]:
                continue
            count = dataset.arrays['lane_count'][index]
            geometry = dataset.arrays['lane_geometry'][index, :count, 0].astype(np.float32)
            known, positive = dataset.arrays['lane_links'][index, :, :count, :count]
            sweep.update(presence[i], centers[i], scores[i], geometry, known, positive & known)
    return list(sweep.results())


def select(results, baseline, *, lane_precision_tolerance=0.):
    eligible = [item for item in results if item['lane_precision'] >= baseline['lane_precision'] - lane_precision_tolerance
                and item['successor_precision'] >= baseline['successor_precision']]
    return max(eligible, key=lambda item: (item['successor_f1'], item['lane_precision']), default=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'before', 'candidate', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--finalize', action='store_true', help='Save the calibrated policy and rescore all training frames')
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    dataset = CachedFrames(args.cache)
    before, checkpoint = (torch.load(path, map_location='cpu', weights_only=True) for path in (args.before,args.candidate))
    default = {'lane_threshold':.5, 'edge_threshold':.5}
    before_sweep = score_candidates(before,dataset,args)
    baseline = next(row for row in before_sweep if row['thresholds'] == default)
    candidate_sweep = score_candidates(checkpoint,dataset,args)
    initial = next(row for row in candidate_sweep if row['thresholds'] == default)
    chosen = select(candidate_sweep, baseline) or initial
    comparison = {'source_epoch':before['epoch'], 'epoch':checkpoint['epoch'], 'source_default':baseline,
                  'source_calibrated':select(before_sweep,baseline), 'trained_default':initial, 'trained_calibrated':chosen}
    if not args.finalize:
        atomic_json(args.output, comparison)
        print(json.dumps(comparison), flush=True)
        return
    fit = json.loads((args.candidate.parent/'report.json').read_text())
    if fit['selected_epoch'] != checkpoint['epoch'] or not fit['training_only'] or fit['routes'] != dataset.manifest['routes']:
        raise ValueError('Expected the scored Town15 training checkpoint for final calibration')
    replay = replay_indices(dataset,args.before.parent/'viewer-frames.jsonl')
    args.output.mkdir(exist_ok=False)
    checkpoint['directed_lane_graph']['thresholds'] = chosen['thresholds']
    models = configure_model(checkpoint,args.device)
    target_thresholds = {kind:checkpoint['traffic_vectors']['thresholds'][kind] for kind in dataset.kinds}
    prior = checkpoint['use_odometry_prior']
    full = evaluate(dataset,models,np.arange(dataset.frames),target_thresholds,args,prior,calibrate=False)
    if full['directed_lane_graph']['successor_f1'] < fit['all_training_frames']['directed_lane_graph']['successor_f1']:
        raise ValueError('Calibrated graph underperforms the ordinary checkpoint on the full training split')
    torch.save(checkpoint,args.output/'policy.pt')
    atomic_json(args.output/'report.json', {**fit,'all_training_frames':full, 'lane_threshold_comparison':comparison,
                                          'uncalibrated_full_graph':fit['all_training_frames']['directed_lane_graph']})
    with (args.output/'viewer-frames.jsonl').open('x') as stream:
        evaluate(dataset,models,replay,target_thresholds,args,prior,calibrate=False,export=stream)
    copyfile(args.before.parent/'viewer-frames.jsonl',args.output/'viewer-baseline.jsonl')
    print(json.dumps({'lane_threshold_comparison':comparison, 'training_frames':dataset.frames,
                      'successor_f1':full['directed_lane_graph']['successor_f1']}),flush=True)


if __name__ == '__main__':
    main()
