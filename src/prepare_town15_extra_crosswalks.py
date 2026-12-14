"""Find original training images for additional physical crosswalks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from audit_town15_element_collection import opportunities, read_frozen_test, write_sheets
from export_road_context import RoadContext
from town15_fit_cache import atomic_json


def prepare(args):
    context = RoadContext(args.map.read_text())
    plan = json.loads((args.collection / 'plan.json').read_text())
    lock = json.loads((args.collection / 'heldout-lock.json').read_text())
    review = json.loads((args.collection / 'verified-elements.json').read_text())
    if {plan['map_sha256'], lock['map_sha256'], review['map_sha256']} != {context.map_sha256}:
        raise ValueError('The review, split and map fingerprints disagree')
    frozen = read_frozen_test(args.test, lock)
    known = {entry['id'] for entry in review['physical_observations'] if entry['kind'] == 'crosswalk'}
    items, shapes = [], []
    for item in context.objects:
        if item['kind'] != 'crosswalk' or item['world'] is None or item['id'] in known:
            continue
        shape = Polygon(item['world'][:, :2]).buffer(0)
        if not shape.is_empty and shape.distance(frozen) >= plan['split_separation_m']:
            items.append(item)
            shapes.append(shape)
    tree = STRtree(shapes)
    shots = defaultdict(list)
    captures = args.collection / 'captures/train'
    route_records = {}
    for folder in sorted(captures.iterdir()):
        info = json.loads((folder / 'manifest.json').read_text())
        if info['map_sha256'] != context.map_sha256 or info['route']['coverage_split'] != 'train':
            raise ValueError(f'Not a training route on this map: {folder}')
        rows = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines()]
        trace = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
        if trace.distance(frozen) < plan['split_separation_m']:
            raise ValueError(f'Training route intersects the reserved area: {folder}')
        candidates = {}
        for i in tree.query(trace.buffer(34.), predicate='intersects'):
            item = items[i]
            candidates[item['id']] = (item['world'], {'id': item['id'], 'geometry': 'Polygon',
                'candidate_kind': 'crosswalk', 'projection_source': 'opendrive_object'})
        for identifier, available in opportunities(rows, info, candidates, 3).items():
            shots[identifier].extend({**shot, 'route': folder.name} for shot in available)
        route_records[folder.name] = len(rows)
    records = []
    alternatives = []
    for identifier, views in sorted(shots.items()):
        candidates = []
        for shot in sorted(views, key=lambda item: -item['rank']):
            if any(np.linalg.norm(np.subtract(previous['ego_xyz_m'], shot['ego_xyz_m'])) < 2.5
                   for previous in candidates):
                continue
            candidates.append(shot)
            if len(candidates) == 3:
                break
        if not candidates:
            continue
        records.append({'id': identifier, 'route': candidates[0]['route'], 'candidate_kind': 'crosswalk',
                        'shots': candidates})
        if len(candidates) > 1:
            alternatives.append({'id': identifier, 'route': candidates[1]['route'], 'candidate_kind': 'crosswalk',
                                 'shots': candidates[1:]})
    args.output.mkdir(exist_ok=False)
    write_sheets(args.output, records, captures)
    alternate_output = args.output / 'alternates'
    alternate_output.mkdir()
    write_sheets(alternate_output, alternatives, captures)
    index = {'map_sha256': context.map_sha256, 'prior_instances': len(known), 'scanned_routes': route_records,
             'candidates': records}
    atomic_json(args.output / 'candidates.json', index)
    atomic_json(alternate_output / 'index.json', alternatives)
    print(json.dumps({'prior_instances': len(known), 'new_candidates': len(records), 'routes': len(route_records)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ('map', 'collection', 'test', 'output'):
        parser.add_argument('--' + parameter, type=Path, required=True)
    prepare(parser.parse_args())
