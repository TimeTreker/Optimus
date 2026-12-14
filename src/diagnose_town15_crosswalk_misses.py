"""Locate score, peak-selection and geometry failures in the locked Town15 evaluation."""

import argparse
from base64 import b64encode
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from shapely import area, is_valid, polygons
from shapely.geometry import Polygon, box
import torch

from audit_town15_crosswalk_predictions import project_frame
from bev_policy import CAMERAS, X_RANGE, Y_RANGE, plane
from export_road_context import RoadContext
from export_town15_training_camera_viewer import CameraOverlay
from semantic_vectors import test_point_orders
from town15_element_targets import Town15ElementTargets
from town15_fit_cache import atomic_json
from traffic_vectors import MAX_OFFSET_M, SIZE, peak_candidates, vector_record
from train_bev_vectors import point_cost


KIND = 'crosswalk'
MATCH = .5
SCORE_CUTS = (.95, .80, .50, .20, .05)
DISTANCE_CUTS = (.5, 1., 2.)


def proposals(raw):
    confidence = torch.from_numpy(raw[0].copy()).sigmoid()
    peak, values, indices = peak_candidates(confidence[None])
    centers = torch.stack(plane(SIZE), dim=-1).numpy().reshape(-1, 2)
    vertices = raw[1:].reshape(8, 2, -1).transpose(2, 0, 1) * MAX_OFFSET_M + centers[:, None]
    shapes = polygons(vertices)
    valid = is_valid(shapes) & (area(shapes) >= .25)
    top = indices[0].numpy()
    selected = top[valid[top] & (values[0].numpy() > 0.)]
    return confidence.numpy().ravel(), peak.numpy().ravel(), vertices, valid, selected, centers


def distances(vertices, reference):
    actual = np.asarray([item['points'][:-1] for item in reference], dtype=np.float32)
    return np.minimum.reduce([np.linalg.norm(vertices[:, None] - order[None], axis=-1).mean(-1)
                              for order in test_point_orders(actual, closed=True)])


def geometry_counts(value, labels):
    summary, nearest = Counter(), []
    if not labels:
        return summary, nearest
    score, _, vertices, valid, top, centers = proposals(value)
    errors = distances(vertices, labels)
    for column, label in enumerate(labels):
        target = np.asarray(label['points'][:-1]).mean(0)
        nearby = np.linalg.norm(centers - target, axis=1) <= 1.65
        result = errors[:, column]
        local = result[nearby & valid]
        summary['targets'] += 1
        summary['all_grid_matches'] += bool(np.any(result[valid] <= .5))
        summary['nearby_grid_matches'] += bool(np.any(local <= .5))
        summary['top64_matches'] += bool(np.any(result[top] <= .5))
        summary['at_0_95_candidates'] += bool(np.any((result[top] <= .5) & (score[top] >= .95)))
        if len(local):
            nearest.append(float(local.min()))
    return summary, nearest


def greedy(cost, limit):
    cost = cost.copy()
    count = 0
    if cost.shape[1]:
        for row in cost:
            nearest = row.argmin()
            if row[nearest] <= limit:
                count += 1
                cost[:, nearest] = np.inf
    return count


def geometry(vector, target):
    ref = np.asarray(target['points'][:-1], dtype=np.float32)
    a, b = vector.mean(axis=0), ref.mean(axis=0)
    translated = vector - a + b
    shape_error = min(np.linalg.norm(translated - order, axis=1).mean() for order in test_point_orders(ref, True))
    return {'center_error_m': float(np.linalg.norm(a - b)), 'shape_error_after_center_alignment_m': float(shape_error)}


def best_of(indices, confidence):
    return int(indices[confidence[indices].argmax()]) if len(indices) else None


def analyse_frame(raw, targets, deployed, cut):
    confidence, peak, vertices, valid, selected, centers = proposals(raw)
    top = selected[confidence[selected] >= cut]
    before = np.array([item['score'] for item in deployed])
    if np.any(before < cut):
        raise ValueError('The deployed replay contains a filtered polygon')
    if not targets:
        return [], {'cpu_at_deployed_cut': len(top), 'published_detections': len(deployed),
                    'threshold': {str(threshold): {'matches': 0, 'detections': int((confidence[selected] >= threshold).sum())}
                                  for threshold in SCORE_CUTS}, 'published_distance': {str(d): 0 for d in DISTANCE_CUTS}}
    cost = distances(vertices, targets)
    cost[~valid] = np.inf
    official_cost = point_cost(deployed, targets)
    statistics = {
        'cpu_at_deployed_cut': len(top), 'published_detections': len(deployed),
        'threshold': {str(threshold): {
            'matches': greedy(cost[selected[confidence[selected] >= threshold]], MATCH),
            'detections': int((confidence[selected] >= threshold).sum())} for threshold in SCORE_CUTS},
        'published_distance': {str(d): greedy(official_cost, d) for d in DISTANCE_CUTS},
    }
    audits = []
    for index, ref in enumerate(targets):
        errors = cost[:, index]
        correct = np.flatnonzero(errors <= MATCH)
        selected_correct = selected[errors[selected] <= MATCH]
        correct_selected = best_of(selected_correct, confidence)
        correct_raw = best_of(correct, confidence)
        nearest_raw = int(np.argmin(errors))
        if correct_selected is not None:
            reason = 'cpu_match' if confidence[correct_selected] >= cut else 'below_threshold'
            preferred = correct_selected
        elif correct_raw is not None:
            reason = 'not_in_top64' if np.any(peak[correct]) else 'not_a_local_peak'
            preferred = best_of(correct[peak[correct]], confidence) if reason == 'not_in_top64' else correct_raw
        else:
            reason, preferred = 'geometry', nearest_raw
        closest_selected = int(selected[errors[selected].argmin()]) if len(selected) else None
        use = preferred if valid[preferred] else None
        obj = vector_record(KIND, vertices[use].tolist(), float(confidence[use]), shape_type='Polygon') if use is not None else None
        nearest_published = int(official_cost[:, index].argmin()) if deployed else None
        polygon = ref['points'][:-1]
        midpoint = np.asarray(polygon).mean(axis=0)
        neighborhood = np.linalg.norm(centers - midpoint, axis=1) <= 1.25
        points = np.asarray(polygon)
        edge = np.any((points[:, 0] <= X_RANGE[0] + .015) | (points[:, 0] >= X_RANGE[1] - .015)
                      | (points[:, 1] <= Y_RANGE[0] + .015) | (points[:, 1] >= Y_RANGE[1] - .015))
        audits.append({
            'reason': reason, 'map_id': ref['id'], 'touches_bev_boundary': bool(edge),
            'candidate': obj,
            'candidate_error_m': float(errors[use]) if use is not None else None,
            'best_score_with_geometry_in_top64': float(confidence[correct_selected]) if correct_selected is not None else None,
            'best_raw_error_m': float(errors[nearest_raw]) if valid[nearest_raw] else None,
            'best_top64_error_m': float(errors[closest_selected]) if closest_selected is not None else None,
            'best_score_near_label_center': float(confidence[neighborhood].max()) if neighborhood.any() else None,
            'nearest_published_error_m': float(official_cost[nearest_published, index]) if nearest_published is not None else None,
            'nearest_published_index': nearest_published,
            **(geometry(vertices[use], ref) if use is not None else {}),
        })
    return audits, statistics


def projection_size(item):
    size = {}
    for camera, traces in item['views'].items():
        size[camera] = sum(Polygon(path).buffer(0).intersection(box(0, 0, 480, 270)).area
                           for path in traces if len(path) >= 3)
    return size


def stats_for(rows):
    evidence = [audit for frame in rows for audit in frame['misses']]
    front = [audit for audit in evidence if audit['projected_area_px2']['front'] >= 60.]
    clear = [audit for audit in evidence if max(audit['projected_area_px2'].values()) >= 60.]
    geometry_failed = [audit for audit in evidence if audit['reason'] == 'geometry']
    def median(key, items):
        values = [item[key] for item in items if item.get(key) is not None]
        return round(float(np.median(values)), 4) if values else None
    return {
        'frames': len(rows), 'targets': len(evidence), 'map_instances': len({item['map_id'] for item in evidence}),
        'reasons': dict(Counter(item['reason'] for item in evidence)),
        'touching_bev_boundary': sum(item['touches_bev_boundary'] for item in evidence),
        'projection_in_any_camera': len(clear), 'projection_in_front_camera': len(front),
        'reasons_for_projectable_targets': dict(Counter(item['reason'] for item in clear)),
        'reasons_without_boundary_contacts': dict(Counter(item['reason'] for item in evidence
                                                          if not item['touches_bev_boundary'])),
        'published_detections': sum(row['stats']['published_detections'] for row in rows),
        'cpu_at_deployed_cut': sum(row['stats']['cpu_at_deployed_cut'] for row in rows),
        'threshold_sweep': {str(cut): {metric: sum(row['stats']['threshold'][str(cut)][metric] for row in rows)
                                         for metric in ('matches', 'detections')} for cut in SCORE_CUTS},
        'published_geometry_tolerance_sweep': {str(d): sum(row['stats']['published_distance'][str(d)] for row in rows)
                                               for d in DISTANCE_CUTS},
        'best_score_among_correct_top64_median': median('best_score_with_geometry_in_top64', evidence),
        'median_best_top64_error_m': median('best_top64_error_m', evidence),
        'geometry_failure_median_best_raw_error_m': median('best_raw_error_m', geometry_failed),
        'geometry_failure_median_center_error_m': median('center_error_m', geometry_failed),
        'geometry_failure_median_shape_error_after_center_alignment_m': median(
            'shape_error_after_center_alignment_m', geometry_failed),
        'median_nearest_published_error_m': median('nearest_published_error_m', evidence),
    }


def analyse(args):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    context = RoadContext(args.map.read_text())
    target = Town15ElementTargets(context)
    probe = json.loads((args.raw / 'manifest.json').read_text())
    archived = {(frame['route'], frame['frame']): frame
                for frame in json.loads(args.replay.read_text())['frames']}
    frames, grouped = [], defaultdict(list)
    expected = json.loads(args.published.read_text())
    for entry in probe['sites']:
        site = entry['site']
        folder = args.test / site
        manifest = json.loads((folder / 'manifest.json').read_text())
        rig = manifest['calibration']
        rows = list(map(json.loads, (folder / 'samples.jsonl').read_text().splitlines()))
        if entry['frames'] != [row['frame'] for row in rows]:
            raise ValueError(f'Recording changed for {site}')
        raw = np.load(args.raw / f'{site}.npy', allow_pickle=False, mmap_mode='r')
        for row, values in zip(rows, raw, strict=True):
            original = archived[site, row['frame']]
            deployed = [item for item in original['road_elements'] if item['kind'] == KIND]
            referenced = [item for item in original['reference'] if item['kind'] == KIND]
            verify = [item for item in target.frame(row) if item['kind'] == KIND]
            if [x['points'] for x in referenced] != [x['points'] for x in verify]:
                raise ValueError(f'Crosswalk references differ from the published evaluation in {site}/{row["frame"]}')
            misses, stats = analyse_frame(values, verify, deployed, probe['threshold'])
            camera = CameraOverlay.from_recording(row, rig, folder)
            reference = project_frame(verify, camera, rig)
            for miss, label in zip(misses, reference, strict=True):
                miss['projected_area_px2'] = projection_size(label)
                miss['preferred_camera'] = max(miss['projected_area_px2'], key=miss['projected_area_px2'].get)
                if miss['candidate'] is not None:
                    miss['candidate'] = project_frame([miss['candidate']], camera, rig)[0]
            record = {'route': site, 'frame': row['frame'], 'sim_time_s': row['sim_time_s'], 'reference': reference,
                      'road_elements': project_frame(deployed, camera, rig), 'misses': misses, 'stats': stats}
            grouped[site].append(record)
            frames.append(record)
        stats = stats_for(grouped[site])
        prior = expected['per_site'][site]['after']['classes'][KIND]
        if (stats['targets'] != prior['targets'] or stats['published_detections'] != prior['predicted']
                or stats['published_geometry_tolerance_sweep']['0.5'] != prior['matched']):
            raise ValueError(f'The diagnosis does not match the published {site} totals')
        print(json.dumps({'site': site, **stats}), flush=True)
    report = {'cpu_precision': probe['precision'], 'deployed_threshold': probe['threshold'], 'match_tolerance_m': MATCH,
              'reference': 'Unchanged OpenDRIVE evaluation polygons. Camera projection does not guarantee visibility.',
              'oracle': 'Exhaustive valid grid regressed polygons after the production validity and area filters.',
              'full_previous_result': expected['after']['classes'][KIND],
              'all': stats_for(frames), 'sites': {key: stats_for(value) for key, value in grouped.items()}}
    atomic_json(args.output / 'report.json', report)
    atomic_json(args.output / 'frames.json', frames)
    print(json.dumps(report['all']), flush=True)


def export(args):
    report = json.loads((args.output / 'report.json').read_text())
    frames = json.loads((args.output / 'frames.json').read_text())
    images = {}
    for frame in frames:
        site = frame['route']
        if site not in images:
            images[site] = {row['frame']: row['files']
                            for row in map(json.loads, (args.test / site / 'samples.jsonl').read_text().splitlines())}
        source = images[site][frame['frame']]
        root = args.test / site
        frame['images'] = {name: 'data:image/jpeg;base64,' + b64encode((root / source[name]).read_bytes()).decode('ascii')
                           for name in CAMERAS}
        frame['size'] = [480, 270]
    def example_priority(frame):
        clear = [miss for miss in frame['misses'] if not miss['touches_bev_boundary']
                 and miss['projected_area_px2']['front'] >= 120.]
        first_site_example = frame['route'] == 'test-01' and any(
            .5 < miss['nearest_published_error_m'] <= 1. for miss in clear if miss['nearest_published_error_m'] is not None)
        return (bool(clear), first_site_example, bool(frame['road_elements']),
                max((miss['projected_area_px2']['front'] for miss in clear), default=0.))
    examples = {site: max((i for i, row in enumerate(frames) if row['route'] == site),
                          key=lambda i: example_priority(frames[i])) for site in report['sites']}
    initial = examples['test-01']
    payload = {'diagnostic': report, 'model': 'TemporalBEV', 'map_epoch': 13, 'initial': initial,
               'site_examples': examples,
               'split_label': 'Town15 留出集', 'classes': {KIND: '人行横道'}, 'front_examples': {KIND: initial},
               'bev_bounds': [X_RANGE[0] - 1, X_RANGE[1] + 1, Y_RANGE[0] - 1, Y_RANGE[1] + 1], 'frames': frames}
    document = Path(__file__).with_name('town15_perception_viewer.html').read_text()
    embedded = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    args.viewer.write_text(document.replace('<script>\n',
                           f'<script id="embedded-replay" type="application/json">{embedded}</script>\n<script>\n', 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map', 'test', 'raw', 'replay', 'published', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--viewer', type=Path)
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    if not args.export_only:
        args.output.mkdir(exist_ok=False)
        analyse(args)
    if args.viewer:
        export(args)
