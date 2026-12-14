"""Select distinct synchronized Town15 archives with spatially separated rare-class validation."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString
from scipy.spatial.distance import cdist

from audit_town15_element_collection import read_frozen_test
from bev_policy import CAMERAS
from town15_fit_cache import atomic_json


def housings(path):
    info = json.loads(path.read_text())
    lights = []
    for key, item in info['signal_heads'].items():
        for center, extent in zip(item['centers_world_m'], item['extents_m'], strict=True):
            if .52 <= extent[2] <= .95 and all(0. < value <= .65 for value in extent[:2]):
                lights.append({'id':key, 'xyz':center, 'extent':extent})
    if not lights:
        raise ValueError('No documented traffic-light housings')
    return info['map_sha256'], lights


def intersections(points):
    neighbors = cdist(points[:,:2],points[:,:2]) < 66.
    remaining = set(range(len(points)))
    result = []
    while remaining:
        group = {min(remaining)}
        size = 0
        while size < len(group):
            size = len(group)
            group |= set(np.flatnonzero(neighbors[list(group)].any(0)))
        remaining -= group
        result.append(sorted(group))
    return result


def candidate_frames(args, frozen, map_hash, centers, keepout):
    seen = set()
    route_specs = {}
    frames = []
    pos = []
    for prefix in ('train','expert/survey','expert/train'):
        for manifest in sorted((args.archive/prefix).glob('*/manifest.json')):
            directory = manifest.parent
            if directory.name.startswith('.'):
                continue
            data = json.loads(manifest.read_text())
            if (data.get('map_sha256') != map_hash or data.get('status') != 'complete'
                    or data.get('collision_events') or not set(CAMERAS) <= data.get('calibration',{}).keys()):
                continue
            if data.get('site',{}).get('split') == 'test' or data['calibration']['front']['attributes'].get('image_size_x') != '480':
                continue
            source = directory/'samples.jsonl'
            rows = [json.loads(line) for line in source.read_text().splitlines()]
            if len(rows) < 3 or data.get('samples') != len(rows) or not all('label_pose' in row for row in rows):
                continue
            route = str(directory.relative_to(args.archive))
            xyz = np.asarray([row['label_pose']['xyz_m'] for row in rows])
            gap = LineString(xyz[:,:2]).distance(frozen)
            if gap < keepout:
                continue
            sensors=(*CAMERAS,'lidar') if 'lidar' in data['calibration'] else CAMERAS
            route_specs[route] = {'calibration':{sensor:data['calibration'][sensor] for sensor in sensors},
                                  'minimum_to_heldout_m':round(gap,3), 'weather':data.get('weather',data.get('site',{}).get('weather'))}
            last = None
            for row, point in zip(rows,xyz,strict=True):
                pose = row['label_pose']
                if row.get('sim_time_s') is None or not {'pitch_deg','roll_deg'} <= pose.keys():
                    continue
                key = (row['frame'], round(row['sim_time_s'],5), *np.round(point,3))
                stamps = row.get('capture_times_s',{})
                if (key in seen or not set(CAMERAS) <= row.get('files',{}).keys()
                        or not set(CAMERAS) <= stamps.keys()
                        or any(abs(stamps[view]-row['sim_time_s'])>.003 for view in CAMERAS)):
                    continue
                if last is not None and np.linalg.norm(point-last) < .33:
                    continue
                frames.append({'route':route,'frame':row['frame'],'sim_time_s':row['sim_time_s'],'pose':pose,
                               'files':{camera:row['files'][camera] for camera in CAMERAS}})
                pos.append(point)
                seen.add(key)
                last = point
    if not frames:
        raise ValueError('No suitable synchronized archive frames')
    xyz = np.stack(pos)
    distances = cdist(xyz[:,:2],centers[:,:2])
    return frames, xyz, route_specs, distances


def diverse(indices, xyz, rng, count):
    """Round-robin local cells so long straights cannot swallow rare approaches."""
    groups = defaultdict(deque)
    for index in rng.permutation(indices):
        groups[tuple(np.floor(xyz[index,:2]/18.).astype(int))].append(int(index))
    active = list(groups.values())
    result = []
    while active and len(result)<count:
        for group in active:
            result.append(group.popleft())
            if len(result)==count:
                break
        active = [group for group in active if group]
    return result


def plan(args):
    lock = json.loads(args.lock.read_text())
    map_hash, lights = housings(args.signal_heads)
    frozen = read_frozen_test(args.heldout,lock)
    if map_hash != lock['map_sha256']:
        raise ValueError('Signal geometry belongs to another map')
    centers = np.asarray([light['xyz'] for light in lights])
    keepout = args.keepout
    frames, xyz, routes, distance = candidate_frames(args,frozen,map_hash,centers,keepout)
    group_ids = intersections(centers)
    groups = np.stack([distance[:,group].min(1) for group in group_ids],axis=1)
    candidates = [(int((group<35.).sum()),idx) for idx,group in enumerate(groups.T)]
    ranked = [idx for count,idx in sorted(candidates,reverse=True) if count>=50]
    if len(ranked)<3:
        raise ValueError(f'Insufficient signal coverage for distinct training and validation groups: {candidates}')
    reserved = ranked[1:3]
    val_near = groups[:,reserved].min(1)
    train_mask = val_near >= 90.
    fit_groups = [idx for idx in range(groups.shape[1]) if idx not in reserved]
    nearby = groups[:,fit_groups].min(1)<44.
    rng = np.random.default_rng(20261210)
    val = diverse(np.flatnonzero(val_near<38.),xyz,rng,args.validation)
    positive = diverse(np.flatnonzero(train_mask & nearby),xyz,rng,args.signal_priority)
    remainder = train_mask.copy()
    remainder[positive] = False
    fit = positive + diverse(np.flatnonzero(remainder),xyz,rng,args.fit-len(positive))
    if len(fit)<args.fit or len(val)<90:
        raise ValueError(f'Only {len(fit)} training frames and {len(val)} validation frames remain after spatial separation')
    records = {'fit':[frames[i] for i in fit], 'validation':[frames[i] for i in val]}
    used = {row['route'] for rows in records.values() for row in rows}
    for rows in records.values():
        rows.sort(key=lambda row:(row['route'],row['frame']))
    counts = {'fit_frames':len(fit), 'validation_frames':len(val), 'archive_candidates':len(frames),
              'fit_near_signal_frames':int(nearby[fit].sum()), 'minimum_fit_distance_to_reserved_signals':float(val_near[fit].min()),
              'minimum_route_distance_to_frozen_sites_m':min(routes[route]['minimum_to_heldout_m'] for route in used),
              'fit_recordings':len(set(row['route'] for row in records['fit'])),
              'validation_recordings':len(set(row['route'] for row in records['validation']))}
    atomic_json(args.output,{'map_sha256':map_hash,'frozen_sites_verified':sorted(lock['sites']),
                             'light_housings':lights,'reserved_light_ids':[lights[i]['id'] for g in reserved for i in group_ids[g]],
                             'counts':counts,'routes':{k:routes[k] for k in used},**records})
    print(json.dumps(counts),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','heldout','lock','signal-heads','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--fit',type=int,default=10500)
    parser.add_argument('--validation',type=int,default=480)
    parser.add_argument('--signal-priority',type=int,default=3400)
    parser.add_argument('--keepout',type=float,default=68.)
    parsed=parser.parse_args()
    if parsed.fit<10000 or not 1<=parsed.signal_priority<=parsed.fit or parsed.validation<90 or parsed.keepout<68.:
        parser.error('Use at least 10,000 training frames, 90 validation frames, and the 68 m frozen-site buffer')
    plan(parsed)
