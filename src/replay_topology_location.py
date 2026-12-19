"""Unscored CPU replay. Mount sanitized packets, directed road graph and legacy OSM only."""
import argparse
from hashlib import sha256
import json
import math
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter
import numpy as np
from location_service import LocationService, translated
from sd_local_map import NavigationRoads, metric
from topology_location import RoadIndex, TopologyLocation, wrap

ARMS = ('recorded', 'bias3', 'yaw2', 'blind3')


def legacy_graph(bev):
    # Same predicted lane graph. No visibility/road raster was saved by this head export.
    return dict(coordinate_frame='ego', units='m',
                lanes=[dict(id=i, center=p, age=0., confidence=1., source='sensor')
                       for i, p in enumerate(bev['centers'])],
                successors=[{'from':i,'to':j,'confidence':1.} for i,j in bev['links']])


def corrupt(rows, path, scenario):
    # Fixed direction per path. Independent of trajectory, labels and predictions.
    seed = int(sha256(('loc-v1-'+str(path)).encode()).hexdigest()[:8], 16)
    angle = 2*math.pi*seed/(2**32)
    for row in rows:
        msg = row.copy()
        if scenario in ('bias3','blind3'):
            msg['latitude'], msg['longitude'] = translated(msg['latitude'], msg['longitude'],
                                                          [3*math.cos(angle), 3*math.sin(angle)])
            if scenario == 'bias3':
                msg['gnss_accuracy_m'] = 3.2
        if scenario == 'yaw2':
            msg['compass_rad'] += math.radians(2 if seed % 2 else -2)
            msg['compass_std_deg'] = 2.
        yield msg


def replay(task):
    clip, scenario, name, v1, fixed = task
    tag = clip['tag']
    rows = json.loads(Path('/inputs', tag+'.json').read_bytes())
    assert len(rows) == clip['n']
    node, old = TopologyLocation(SD, experimental_v1=v1, adaptive=not fixed), LocationService(OSM)
    result = []
    for msg in corrupt(rows, clip['path'], scenario):
        start = perf_counter()
        response = node.observe(**msg)
        elapsed = (perf_counter()-start)*1000
        old_fix = None
        if scenario != 'yaw2':
            packet = msg.copy()
            packet.pop('gnss_accuracy_m', None)
            packet['memory_topology'] = legacy_graph(packet.pop('bev'))
            baseline = old.observe(**packet)['navigation_fix']
            old_fix = metric(baseline['latitude'], baseline['longitude']).tolist()
        pose = response['pose_xy_yaw']
        result.append(dict(frame=msg['frame'], gnss=metric(msg['latitude'], msg['longitude']).tolist(),
                           legacy=old_fix, motion=response['motion_xy_m'], geometry=response['geometry_xy_m'],
                           topology=pose[:2], yaw0=wrap(msg['compass_rad']-np.pi/2), yaw=pose[2],
                           decision=response['decision'], links=response['head_links'],
                           expanded=response['expanded'], support=response['supporting_frames'], eligible=response['link_candidates'], ms=round(elapsed, 4)))
    path = Path('/results', name, scenario+'-'+tag+'.json')
    with path.open('x') as f:
        json.dump(result, f, allow_nan=False, separators=(',',':'))
    return scenario, tag, len(result), sum(r['decision']=='topology' for r in result)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--v1', action='store_true')
    parser.add_argument('--fixed', action='store_true')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    global SD, OSM
    SD = RoadIndex.read('/roads.json')
    OSM = NavigationRoads('/osm')
    assert not Path('/references').exists()
    manifest = json.loads(Path('/manifest.json').read_bytes())
    assert manifest['map'] == SD.version and manifest['locked'] == 6
    clips = manifest['clips']
    if args.smoke:
        clips = clips[:2]
    root = Path('/results', args.output)
    root.mkdir()
    scenarios = ARMS[:3] if args.v1 else ARMS if args.fixed else ('recorded','bias3','yaw2','blind3')
    tasks = [(c, arm, args.output, args.v1, args.fixed) for c in clips for arm in scenarios]
    with Pool(args.workers) as pool:
        done = []
        for item in pool.imap_unordered(replay, tasks):
            done.append(item)
            if args.smoke or len(done)%10 == 0:
                print(len(done), '/', len(tasks), item, flush=True)
    assert sum(c[2] for c in done) == sum(c['n'] for c in clips)*len(ARMS)
    (root/'complete.json').write_text(json.dumps(done))


if __name__ == '__main__':
    run()
