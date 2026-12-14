"""Release reviewed traffic observations and keep stop-paint and control geometry separate."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

from audit_town15_element_collection import read_frozen_test
from town15_fit_cache import atomic_json


def export(run, bundle, heldout):
    audit = json.loads((run/'capture-audit.json').read_text())
    plan = json.loads((run/'plan.json').read_text())
    lock = json.loads((run/'heldout-lock.json').read_text())
    decisions = json.loads((run/'element-review-decisions.json').read_text())
    controls = json.loads((bundle/'control-lines.json').read_text())
    anchors = json.loads((bundle/'control-signal-anchors.json').read_text())
    prior_paint = json.loads((bundle/'painted-stop-lines.json').read_text())
    paint = json.loads((run/'observed-painted-stops.json').read_text())
    if len({item['map_sha256'] for item in (audit, plan, lock, controls, anchors, paint, prior_paint)}) != 1:
        raise ValueError('Collection and label maps differ')
    frozen = read_frozen_test(heldout, lock)
    captures = {site['expert_route_id'] for site in plan['sites'] if site['split'] == 'train'}
    verified_by_candidate = {mark['search_candidate']:mark for mark in paint['marks']}
    if any(mark['route'] not in captures for mark in paint['marks']):
        raise ValueError('Painted stop line refers to an unexpected recording')
    for mark in paint['marks']:
        line = np.asarray(mark['world'])
        nearest = []
        for other in prior_paint['marks']:
            geometry = np.asarray(other['world'])
            gap = min(np.linalg.norm(line - ordered, axis=1).mean() for ordered in (geometry, geometry[::-1]))
            nearest.append((float(gap), other['id']))
        if nearest:
            gap, identifier = min(nearest)
            if gap < .75:
                mark['previously_verified_paint_id'] = identifier
    positives = decisions['visible_matching_reference']
    alternates = decisions.get('shot_index', {})
    uncertain = set(decisions['reviewed_uncertain'])
    if len(positives) != len(set(positives)) or set(positives) & uncertain:
        raise ValueError('Inconsistent camera review decisions')
    candidates = {row['id']:row for row in audit['candidates']}
    if set(positives) - candidates.keys() or uncertain - candidates.keys() or alternates.keys() - set(positives):
        raise ValueError('Camera review mentions an object outside the collection')
    verified, unresolved = [], []
    for key, record in candidates.items():
        kind, route = record['candidate_kind'], record['route']
        if route not in captures:
            raise ValueError(f'{key} belongs to a non-training route')
        if key in verified_by_candidate:
            continue
        if key not in positives:
            status = ('no_clear_projection' if not record['shots'] else 'reviewed_uncertain'
                      if key in uncertain else 'review_pending')
            unresolved.append({'id':key, 'candidate_kind':kind, 'route':route, 'status':status,
                               'evidence_sheet':record.get('evidence_sheet'), 'evidence_row':record.get('evidence_row')})
            continue
        if not record['shots'] or kind.startswith(('find_paint_', 'verify_paint_')):
            raise ValueError(f'{key} has no direct category evidence')
        index = alternates.get(key, 0)
        shot = record['shots'][index]
        if kind == 'traffic_control_signal' and shot['projection_source'] != 'carla_light_housing':
            raise ValueError('Traffic light verification requires the observed lamp housing')
        verified.append({'id':key, 'kind':kind, 'route':route, 'camera':shot['camera'], 'frame':shot['frame'],
                         'image':shot['image'], 'projection_px':shot['pixels'], 'source':shot['projection_source'],
                         'status':'physical_identity_verified_in_this_view'})
    planned_new = {item['id'] for site in plan['sites'] for item in site['new_candidate_elements']}
    seen_new = planned_new & (set(positives) | verified_by_candidate.keys())
    atomic_json(run/'verified-elements.json', {
        'map_sha256':plan['map_sha256'], 'split':'train', 'physical_observations':verified,
        'painted_stop_lines':paint['marks'], 'unresolved':unresolved,
        'counts_by_kind':Counter(item['kind'] for item in [*verified, *paint['marks']]),
        'unresolved_by_status':Counter(item['status'] for item in unresolved),
        'verified_new_planned_candidates':sorted(seen_new), 'unverified_new_planned_candidates':sorted(planned_new - seen_new),
        'frozen_test_sites':sorted(lock['sites']), 'verified_routes':len(audit['verified_routes'])})
    spacing = plan['split_separation_m']
    control_records = [{key:item[key] for key in ('id', 'kind', 'road_id', 'geometry', 'world', 'source_name')}
                       for item in controls['lines'] if LineString([point[:2] for point in item['world']]).distance(
                           frozen) >= spacing]
    anchor_records = [item for item in anchors['anchors'] if Point(item['world'][:2]).distance(frozen) >= spacing]
    atomic_json(run/'opendrive-controls.json', {'map_sha256':plan['map_sha256'], 'source':'offline planning reference',
                'kind':'opendrive_stop_controls', 'lines':control_records, 'anchors':anchor_records})
    print(json.dumps({'verified':len(verified) + len(paint['marks']), 'unresolved':len(unresolved),
                      'painted_stop_lines':len(paint['marks']), 'new_paint':sum(
                          'previously_verified_paint_id' not in mark for mark in paint['marks']),
                      'opendrive_control_lines':len(control_records), 'control_anchors':len(anchor_records)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'bundle', 'heldout'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.bundle, args.heldout)
