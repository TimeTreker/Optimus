"""Screen new marking captures and append them to the existing training split."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from audit_marking_geometry import choose, find_supported, montage
from bev_policy import X_RANGE, Y_RANGE
from bev_vector_targets import OpenDriveVectors, feature_records
from collect_marking_coverage import track
from collect_semantic_sites import trajectory
from export_road_context import RoadContext
from image_marking_targets import KINDS


def inspect_site(site, root, map_name, context, protected, road, objects, centers, stride,
                 retain_reviewed, archived, known_frames):
    split = site['split']
    folder = root / split / site['id']
    manifest = json.loads((folder / 'manifest.json').read_text())
    if (manifest['site'] != site or manifest['map_sha256'] != context.map_sha256
            or manifest['map'].rsplit('/', 1)[-1] != map_name or manifest['status'] != 'complete'
            or manifest['label_pose_source'] != 'same-frame simulator ego transform'):
        raise ValueError(f'Capture provenance disagrees for {folder}')
    rows = [json.loads(line) for line in (folder / 'samples.jsonl').read_text().splitlines()]
    if len(rows) != manifest['samples']:
        raise ValueError(f'Incomplete capture {folder}')
    if retain_reviewed and not archived and manifest.get('recording_motion') != 'physics-vehicle-pid':
        raise ValueError(f'Expected a physical-vehicle capture at {folder}')
    separation = None
    if protected is not None:
        actual = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
        separation = float(actual.distance(protected))
        if separation < 68.:
            raise ValueError(f'Capture within {separation:.2f} m of the frozen sites: {folder}')
    names = list(objects)
    scripted = trajectory(site)
    selections = []
    collisions = [event['frame'] for event in manifest.get('collision_events', ())]
    for index in range(0, len(rows), stride):
        row = rows[index]
        if row['frame'] in known_frames:
            continue
        if retain_reviewed and any(abs(row['frame'] - event) <= 20 for event in collisions):
            continue
        references = feature_records([item for item in road.features(rows, index) if item[0] in KINDS])
        distance = np.linalg.norm(centers - row['label_pose']['xyz_m'], axis=1)
        candidates = [names[i] for i in np.flatnonzero(distance < 36)] if references else []
        views = dict.fromkeys(('front','left','right','rear') if references else ('front',), candidates)
        accepted, images = find_supported(folder, row, manifest['calibration'], scripted, views, references, objects)
        if not (accepted or (not references and 'front' in images) or (retain_reviewed and images)):
            continue
        entry = {'site':site['id'], 'split':split, 'frame':row['frame'], 'supported':list(accepted.values()),
                 'unverified':[item for i,item in enumerate(references) if i not in accepted],
                 'views':images, 'all_reference':references}
        if map_name != 'Town15':
            entry.update(map_name=map_name, map_sha256=context.map_sha256)
            for mark in entry['supported']:
                mark['id'] = f"{map_name}/{mark['id']}"
        selections.append(entry)
    selected = selections if retain_reviewed else choose(selections, 16, 3)
    totals = Counter(mark['kind'] for entry in selected for mark in entry['supported'])
    print(site['id'], len(rows), len(selected), dict(totals), flush=True)
    return selected, {'recorded_frames':len(rows), 'audited_frames':len(selected),
                      'marks':dict(totals), 'distance_to_frozen_sites_m':separation,
                      'collision_events':len(collisions),
                      'frames_with_visible_labels':sum(bool(entry['supported']) for entry in selected),
                      'background_only_frames':sum(not entry['all_reference'] for entry in selected)}


def inspect_group(root, map_path, plan_path, protected, stride, retain_reviewed=False, supplemental_labels=None,
                  archived=False, known_frames=None, exclude_collision_routes=False, split='train'):
    map_name = map_path.stem
    context = RoadContext(map_path.read_text())
    plan = json.loads(plan_path.read_text())
    if context.map_sha256 != plan['map_sha256']:
        raise ValueError(f'Map differs from {plan_path}')
    if supplemental_labels:
        verified = json.loads(supplemental_labels.read_text())
        if verified['map_sha256'] != context.map_sha256:
            raise ValueError('Verified supplemental labels belong to another map')
        context.objects.extend({**mark, 'world':np.array(mark['world'])} for mark in verified['marks'])
    road = OpenDriveVectors(context, (X_RANGE, Y_RANGE))
    objects = {obj['id']:obj for obj in context.objects if obj['kind'] in KINDS and obj['world'] is not None}
    centers = np.stack([obj['world'].mean(0) for obj in objects.values()])
    ready = [site for site in plan['sites'] if site['split'] == split
             and (root / split / site['id'] / 'manifest.json').exists()]
    if exclude_collision_routes:
        ready = [site for site in ready if not json.loads(
            (root / split / site['id'] / 'manifest.json').read_text())['collision_events']]
    known_frames = known_frames or {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {site['id']:workers.submit(inspect_site, site, root, map_name, context, protected,
                                          road, objects, centers, stride, retain_reviewed, archived,
                                          known_frames.get(site['id'], ())) for site in ready}
        audited = {site:job.result() for site,job in jobs.items()}
    rows = [entry for examples, _ in audited.values() for entry in examples]
    return rows, {name:report for name, (_, report) in audited.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--new-captures', type=Path, help='Read the planned routes from a separate recording directory')
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--base-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--extra-map', type=Path)
    parser.add_argument('--extra-plan', type=Path)
    parser.add_argument('--extra-labels', type=Path)
    parser.add_argument('--labels', type=Path, help='Additional verified labels for the primary Town15 map')
    parser.add_argument('--retain-reviewed', action='store_true',
                        help='Keep every reviewed frame, including background outside uncertain labels')
    parser.add_argument('--archive', action='store_true',
                        help='Audit previously aligned Town15 survey footage and skip frames already in training')
    parser.add_argument('--exclude-collision-routes', action='store_true',
                        help='Exclude any new recording that contains a collision')
    parser.add_argument('--expand-validation', action='store_true',
                        help='Review all frames of the original geographically separate validation sites')
    args = parser.parse_args()
    if (args.stride < 1 or bool(args.extra_map) != bool(args.extra_plan) or (args.labels and not args.plan)
            or (args.extra_labels and not args.extra_map) or not (args.plan or args.extra_plan or args.expand_validation)):
        parser.error('Choose a positive stride and provide both extra map inputs together')
    if args.new_captures and (not args.plan or args.extra_plan):
        parser.error('A separate capture directory requires one Town15 route plan')
    recordings = args.new_captures or args.collection
    old = json.loads((args.collection / 'sites.json').read_text())
    base = json.loads(args.base_audit.read_text())
    if old['map_sha256'] != base['map_sha256']:
        raise ValueError('Prior split and base audit disagree')
    protected = unary_union([track(site['path']) for site in old['sites'] if site['split'] != 'train'])
    new, audits = [], {}
    known = {}
    for entry in base['frames']['train']:
        known.setdefault(entry['site'], set()).add(entry['frame'])
    if args.plan:
        new, audits = inspect_group(recordings, args.map, args.plan, protected, args.stride, args.retain_reviewed,
                                    supplemental_labels=args.labels, archived=args.archive, known_frames=known,
                                    exclude_collision_routes=args.exclude_collision_routes)
    if args.extra_map:
        extra, extra_audits = inspect_group(args.collection, args.extra_map, args.extra_plan, None, args.stride,
                                            args.retain_reviewed,
                                            supplemental_labels=args.extra_labels)
        new.extend(extra)
        audits.update(extra_audits)
    if (args.plan or args.extra_plan) and not any(entry['supported'] for entry in new):
        raise ValueError('New captures contained no supported marking observations')
    before = base['frames']['train']
    validation = base['frames']['validation']
    if args.expand_validation:
        known_validation = {}
        for entry in validation:
            known_validation.setdefault(entry['site'], set()).add(entry['frame'])
        extra_validation, _ = inspect_group(args.collection, args.map, args.collection / 'sites.json', None, 1,
                                            retain_reviewed=True, archived=True, known_frames=known_validation,
                                            split='validation')
        validation = validation + extra_validation
    frames = {'train':before + new, 'validation':validation}
    ids = {kind:{mark['id'] for entry in before for mark in entry['supported'] if mark['kind'] == kind}
           for kind in KINDS}
    added = {kind:sorted({mark['id'] for entry in new for mark in entry['supported'] if mark['kind'] == kind} - ids[kind])
             for kind in KINDS}
    counts = {split:dict(Counter(mark['kind'] for entry in entries for mark in entry['supported']))
              for split,entries in frames.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'audit.json').open('x') as stream:
        json.dump({'map_sha256':base['map_sha256'], 'frames':frames, 'matching_sites':audits,
                   'counts':counts, 'added_frames':len(new), 'added_distinct_ids':added},
                  stream, separators=(',', ':'), allow_nan=False)
    preview = {}
    for entry in new:
        if entry['supported']:
            preview.setdefault(entry['site'], entry)
        if len(preview) >= 48:
            break
    if preview:
        montage(args.output / 'new-site-audit.png', recordings, list(preview.values()))
    print(json.dumps({'new_frames':len(new), 'all_train_frames':len(frames['train']),
                      'validation_frames':len(validation),
                      'new_distinct':{kind:len(values) for kind,values in added.items()}, 'instances':counts}, indent=2))


if __name__ == '__main__':
    main()
