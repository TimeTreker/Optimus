"""Separate localization, scoring and topology errors on the fixed new-route training sample."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from semantic_vectors import test_point_orders
from train_temporal_scene import build, read, weights
from traffic_vectors import peak_candidates, MAX_OFFSET_M


def audit_links(pred, count, geometry, links, thresholds, result):
    center = pred['center'].numpy()
    keep = (pred['presence'].sigmoid() >= thresholds['lane_threshold']).numpy()
    edges = (pred['edges'].sigmoid() >= thresholds['edge_threshold']).numpy()
    for i, n in enumerate(count):
        truth = geometry[i, :n, 0].astype('float32')
        known, target = links[i, :, :n, :n]
        start, end = np.nonzero(known & target)
        result['lanes'] += int(n)
        result['edges'] += len(start)
        if not n:
            continue
        distance = np.linalg.norm(center[i, :, None] - truth[None, :], axis=-1).mean(-1)
        for name, selected in [('normal', np.flatnonzero(keep[i])), ('all_queries', np.arange(len(distance)))]:
            row, col = linear_sum_assignment(distance[selected])
            row = selected[row]
            ok = distance[row, col] <= 1.
            match = np.full(n, -1, dtype=int)
            match[col[ok]] = row[ok]
            src, dst = match[start], match[end]
            both = (src >= 0) & (dst >= 0)
            result[name + '_matched_lanes'] += int(ok.sum())
            result[name + '_both'] += int(both.sum())
            result[name + '_correct'] += int(edges[i, src[both], dst[both]].sum())
        # Independent threshold-free geometric upper bound, ignoring competition for the same query.
        possible = distance.min(0) <= 1.
        result['both_possible'] += int((possible[start] & possible[end]).sum())


def audit_anchors(raw, cells, points, count, threshold, stats):
    batch, item = torch.where(cells >= 0)
    if len(batch) == 0:
        return
    keys = cells[batch, item].long()
    prediction = raw.flatten(2)[batch, :, keys]
    offset = prediction[:, 1:1+2*count].reshape(-1, count, 2)
    target = points[batch, item, :count].float()
    errors = torch.stack([(offset - order).norm(dim=-1).mean(-1) * MAX_OFFSET_M
                          for order in test_point_orders(target, count > 2)])
    accurate = errors.amin(0) <= .5
    confident = prediction[:, 0].sigmoid() >= threshold
    _, scores, indices = peak_candidates(raw[:, 0].sigmoid())
    retained = ((indices[batch] == keys[:, None]) & (scores[batch] >= threshold)).any(1)
    stats.update(dict(targets=len(batch), good_geometry=int(accurate.sum()),
                      good_but_low=int((accurate & ~confident).sum()),
                      good_peak=int((accurate & retained).sum()),
                      good_but_suppressed=int((accurate & confident & ~retained).sum())))


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    root = Path('/out')
    prior = Path('/prior/full-town15-fit-rmDauu/joint-freespace-iyTt8L/fit')
    args = SimpleNamespace(checkpoint=Path('/prior/town15-driving-overfit-EJ2ZUo/scene-speed/policy.pt'),
                           prior_policy=prior/'policy.pt', head=prior/'freespace.pt')
    model, _ = build(args)
    model.eval()
    cuts = model.restore_scene(weights(root/'balance-6/best.pt'))
    arrays = {p.stem: np.load(p, mmap_mode='r') for p in (root/'extra').glob('*.npy')}
    inventory = read(root/'inventory.json')
    kinds = read(Path('/cache/manifest.json'))['classes']
    eligible = [j for j, x in enumerate(inventory['routes']) if x['masks']]
    new = np.flatnonzero(np.isin(arrays['route'], eligible) & arrays['supported'])
    rng = np.random.default_rng(12711)
    rng.choice(np.arange(inventory['expert_train']), 2048, replace=False)
    ids = np.sort(rng.choice(new, 2048, replace=False))
    graph = Counter()
    vectors = {kind: Counter() for kind in ('traffic_control_signal', 'crosswalk', 'direction_arrow', 'stop_line')}
    thresholds = model.traffic.graph.decode_thresholds
    for start in range(0, len(ids), 32):
        batch = ids[start:start+32]
        pair = np.stack((arrays['previous'][batch], batch), axis=1)
        bev, detail = (torch.from_numpy(arrays[key][pair]).float() for key in ('bev', 'detail'))
        motion = torch.from_numpy(arrays['motion'][batch])
        shared, fine = model.encoder.align_bev_history(bev, detail, motion, use_odometry_prior=model.prior)
        prediction = model.traffic(shared, fine)
        audit_links(prediction['lanes'], arrays['lane_count'][batch], arrays['lane_geometry'][batch],
                    arrays['lane_links'][batch], thresholds, graph)
        cells, points = (torch.from_numpy(arrays[key][batch]) for key in ('cells', 'points'))
        for kind, stats in vectors.items():
            k = kinds.index(kind)
            if kind == 'stop_line':
                c, p = (torch.from_numpy(arrays[key][batch]) for key in ('paint_cells', 'paint_points'))
            else:
                c, p = cells[:, k], points[:, k]
            audit_anchors(prediction['vectors'][kind], c, p, model.traffic.vector.shapes[kind], cuts[kind], stats)
        if start % 512 == 0:
            print(start, graph, flush=True)
    report = dict(frames=len(ids), seed=12711, split='additional_train', lane_thresholds=thresholds,
                  lane_match_m=1., graph=graph, vector_match_m=.5, thresholds=cuts, true_cell_only=vectors)
    print(report)
    Path('/results/geometry.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
