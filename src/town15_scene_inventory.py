"""Audit independent Town15 timestamps and plan physical recordings outside reserved sites."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shapely.geometry import LineString
from shapely.ops import unary_union
from collect_semantic_sites import SEPARATION_M
from collect_town15_scale import survey_plan
from export_road_context import RoadContext
from town15_fit_cache import atomic_json
from town15_scene_targets import arguments, read, sensor_motion, verify_sources, require_van
from train_town15_full_fit import CachedFrames


def fingerprint(site):
    return sha256(json.dumps([site['path'],site['weather']], separators=(',',':')).encode()).hexdigest()


def recordings(root, cache, protected, used, counts, *, new=False):
    items = []
    for path in sorted((root/'train').glob('t15-*/manifest.json')):
        meta = read(path)
        require_van(meta)
        site = meta['site']
        if (meta['status'] != 'complete' or meta['recording_motion'] != 'physics-vehicle-pid'
            or meta['carla_version'] != '1.0' or site['split'] != 'train' or site['id'] != path.parent.name
            or meta['map_sha256'] != cache.manifest['map_sha256'] or meta['calibration'] != cache.manifest['sensor_rig']
            or new != bool(site.get('pixel_labels'))):
            raise ValueError(f'Incompatible capture: {path}')
        if meta['collision_events']:
            counts['collision'] += meta['samples']
            continue
        identity = fingerprint(site)
        if identity in used:
            counts['repeat'] += meta['samples']
            continue
        raw = (path.parent/'samples.jsonl').read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != meta['samples']:
            raise ValueError(f'Incomplete data: {path}')
        sensor_motion(rows, masks=new)
        line = LineString([row['label_pose']['xyz_m'][:2] for row in rows])
        if line.distance(protected) < SEPARATION_M:
            counts['protected'] += meta['samples']
            continue
        used.add(identity)
        items.append(dict(directory=str(path.parent), route=site['id'], weather=site['weather'],
                          samples=len(rows), masks=new, samples_sha256=sha256(raw).hexdigest(),
                          path_id=site.get('drive_path'), min_distance_m=round(line.distance(protected),3)))
    return items


def main(args):
    base = CachedFrames(args.cache)
    locked = verify_sources(args, base)
    prior = read(args.sites.parent/'sites.json')
    if prior['map_sha256'] != base.manifest['map_sha256']:
        raise ValueError('Wrong geographic exclusions')
    protected = unary_union([locked] + [LineString([xy[:2] for xy in item['path']])
                            for item in prior['sites'] if item['split'] != 'train'])
    used, rejected = set(), Counter()
    old = recordings(args.archive, base, protected, used, rejected)
    new = recordings(args.output/'captures', base, protected, used, rejected, new=True)
    source = read(args.output/'labels-v2'/'split.json') if (args.output/'labels-v2'/'split.json').exists() else None
    val_routes = set(read(args.split)['validation_routes'])
    expected = sum(info['frames'] for i,info in enumerate(base.manifest['routes'])
                   if info['route'].startswith('expert-') and i not in val_routes)
    if source and (expected != source['training'] or source['map'] != base.manifest['map_sha256']):
        raise ValueError('Unexpected expert split')
    # Reserve complete new routes for validating full image labels. Never mix those frames into BEV fitting.
    hold = [item for item in new if item['route'].startswith('t15-pixelval-')]
    fit = old + [item for item in new if item not in hold]
    report = dict(map_sha256=base.manifest['map_sha256'], expert_train=expected, excluded=dict(rejected),
                  prior_frames=sum(x['samples'] for x in old), new_frames=sum(x['samples'] for x in new),
                  training=expected+sum(x['samples'] for x in fit), target=args.target,
                  validation_pixel_frames=sum(x['samples'] for x in hold), routes=fit, pixel_validation=hold)
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)}), flush=True)
    plan = args.output/'recordings.json'
    if not plan.exists():
        if new:
            raise ValueError('Missing source plan for current rerun')
        context = RoadContext(args.map.read_text())
        marks = read(args.paint/'painted-stop-lines.json')
        if marks['map_sha256'] != context.map_sha256 or context.map_sha256 != report['map_sha256']:
            raise ValueError('Town15 geometry mismatch')
        sites, distinct = survey_plan(context, prior['sites'], marks['marks'], 10000)
        hold_paths = set()
        candidates = []
        for site in sites:
            if fingerprint(site) in used or site['drive_path'] in hold_paths:
                continue
            if LineString([xy[:2] for xy in site['path']]).distance(protected) < SEPARATION_M + 2.:
                continue
            reserve = len(hold_paths) < 12 and len(candidates) % 17 == 8
            if reserve:
                hold_paths.add(site['drive_path'])
            prefix = 'pixelval' if reserve else 'scene'
            candidates.append(dict(site, id=f"t15-{prefix}-{len(candidates)+1:04d}", pixel_labels=True))
        if len(candidates)*180 < args.target-report['training']:
            raise ValueError('Too few distinct driving and weather combinations')
        atomic_json(plan, dict(map_sha256=report['map_sha256'], split_separation_m=SEPARATION_M,
                               distinct_paths=len({s['drive_path'] for s in candidates}), sites=candidates))
    plan_info = read(plan)
    report['capture_goal'] = max(0,args.target - expected - report['prior_frames'] + 6000)
    report['planned_traversals'] = len(plan_info['sites'])
    report['distinct_paths'] = plan_info['distinct_paths']
    print('prepared', report['planned_traversals'], 'planned drives on', report['distinct_paths'],
          'paths, capture budget', report['capture_goal'], flush=True)
    if (args.output/'extra'/'progress.json').exists() and read(args.output/'inventory.json') != report:
        raise ValueError('Source manifest is locked after encoding begins')
    atomic_json(args.output/'inventory.json', report)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--archive', type=Path, default=Path('/archive'))
    parser.add_argument('--target', type=int, default=500000)
    main(parser.parse_args())
