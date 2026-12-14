"""Evaluate ordered lane geometry and directed connectivity on Town15."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment


class LaneGraphMetrics:
    def __init__(self, match_m=1.):
        self.match_m = match_m
        self.count = Counter()

    def update(self, graph, target):
        self.count['frames'] += 1
        truth = target['center'].numpy()
        ids = {lane['id']: index for index,lane in enumerate(graph['lanes'])}
        prediction = np.asarray([lane['center'] for lane in graph['lanes']], dtype=np.float32).reshape((-1, *truth.shape[1:]))
        distance = np.linalg.norm(prediction[:, None] - truth[None, :], axis=-1).mean(axis=-1)
        rows, columns = linear_sum_assignment(distance)
        close = distance[rows, columns] <= self.match_m
        rows, columns = rows[close], columns[close]
        self.count.update({'predicted_lanes':len(prediction), 'target_lanes':len(truth), 'matched_lanes':len(rows)})
        for name, wanted in (('intersection', target['junction'].numpy()), ('far', np.all(truth[:, :, 0] >= 15., axis=1))):
            self.count[name + '_lanes'] += int(wanted.sum())
            self.count[name + '_matched'] += int(wanted[columns].sum())
        if len(rows):
            tangent = np.gradient(truth[columns], axis=1)
            normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
            normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1.e-5)
            error = np.abs(((prediction[rows] - truth[columns]) * normal).sum(axis=-1))
            self.count['lateral_error_m'] += float(error.sum())
            self.count['lateral_points'] += error.size
        mapping = dict(zip(rows, columns, strict=True))
        known = target['known'].numpy()
        positives = target['edges'].numpy().astype(bool) & known
        predicted = set()
        for edge in graph['successors']:
            start, end = mapping.get(ids[edge['from']]), mapping.get(ids[edge['to']])
            if start is not None and end is not None and known[start, end]:
                predicted.add((start, end))
        true = {pair for pair in predicted if positives[pair]}
        self.count.update({'true_edges':len(true), 'predicted_edges_at_matched_lanes':len(predicted),
                           'target_edges':int(positives.sum())})
        for name, wanted in (('split', positives.sum(axis=1)[:, None] > 1),
                             ('merge', positives.sum(axis=0)[None, :] > 1),
                             ('intersection', target['junction'].numpy()[:, None] | target['junction'].numpy()[None, :])):
            group = wanted & positives
            self.count[name + '_edges'] += int(group.sum())
            self.count[name + '_matched_edges'] += sum(bool(group[pair]) for pair in true)

    def report(self):
        def ratio(top, bottom):
            return self.count[top] / self.count[bottom] if self.count[bottom] else None

        precision = ratio('true_edges', 'predicted_edges_at_matched_lanes')
        recall = ratio('true_edges', 'target_edges')
        return {'frames':self.count['frames'], 'match_m':self.match_m,
                'lane_precision':ratio('matched_lanes', 'predicted_lanes'), 'lane_recall':ratio('matched_lanes', 'target_lanes'),
                'far_lane_recall':ratio('far_matched', 'far_lanes'),
                'junction_lane_recall':ratio('intersection_matched', 'intersection_lanes'),
                'lateral_mae_m':ratio('lateral_error_m', 'lateral_points'),
                'successor_precision_on_matched_lanes':precision, 'successor_recall':recall,
                'successor_f1':(2 * precision * recall / (precision + recall) if precision and recall else 0.)
                if self.count['target_edges'] else None,
                **{name + '_successor_recall':ratio(name + '_matched_edges', name + '_edges')
                   for name in ('split', 'merge', 'intersection')},
                'target_lanes':self.count['target_lanes'], 'target_edges':self.count['target_edges']}
