"""One-time Town15 export. No training. Keep private references out of the service."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import math
import numpy as np
import carla
from export_town15_sd import build, validate, SOURCE
from sd_local_map import metric

ROOT = Path('/work')


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))


def road_graph():
    raw = build(SOURCE)
    validate(raw)
    # Directed road groups only. Do not expose individual lane trajectories or road paint.
    roads = [{k: g[k] for k in ('id', 'count', 'p')} for g in raw['groups']]
    out = dict(schema='Optimus.SD.roads/1', source=raw['sha256'], crs=raw['crs'],
               groups=roads, links=raw['links'])
    write(ROOT/'roads.json', out)
    print('SD', len(roads), 'directed groups,', len(out['links']), 'links')


def export():
    inventory = json.loads(Path('/out/inventory.json').read_bytes())
    split = json.loads(Path('/split.json').read_bytes())
    separation = json.loads(Path('/out/recordings.json').read_bytes())['split_separation_m']
    assert split['locked'] == 6 and separation >= 68
    info = json.loads(Path('/pred/base.json').read_bytes())
    assert info['step'] == 55040 and info['complete'] and info['frames'] == 9598
    assert info['model'] == 'e46cdb446841b81c918699adc24eb9094b3c195ea970c635e38937c2f1583ced'
    town = carla.Map('Town15', SOURCE.read_text())
    assert sha256(SOURCE.read_bytes()).hexdigest() == inventory['map_sha256']
    for name in ('inputs', 'references'):
        (ROOT/name).mkdir(exist_ok=True)
    clips = []
    seen = set()
    for clip in info['clips']:
        tag = clip['tag']
        index = int(tag.split('-')[1])
        assert tag == f'dev-{index}' and f'scale-{index}' not in split['tags']
        route = inventory['routes'][index]
        assert route['min_distance_m'] >= separation
        folder = Path(route['directory'])
        stream = (folder/'samples.jsonl').read_bytes()
        sha = sha256(stream).hexdigest()
        assert sha == clip['sha'] == route['samples_sha256'] and sha not in seen
        seen.add(sha)
        assert clip['model'] == info['model'] and clip['step'] == info['step']
        rows = [json.loads(line) for line in stream.splitlines()]
        with gzip.open(Path('/pred/base')/(tag+'.json.gz')) as f:
            outputs = json.load(f)['rows']
        assert len(rows) == len(outputs) == clip['n']
        inputs, refs = [], []
        prev = None
        for row, out in zip(rows, outputs, strict=True):
            frame, timestamp = row['frame'], row['sim_time_s']
            assert frame == out['frame'] and abs(timestamp-out['time']) < .0001
            # Only 'direct' is prior-free. Never use match flags, assigned labels, counts or fused.
            direct = out['direct']
            centers = (np.asarray(direct['p'], dtype=float)/100).tolist()
            links = [[e[0], e[1]] for e in direct['edges']]
            bev = dict(source='direct', units='m', frame=frame, time=timestamp,
                       centers=centers, links=links)
            speed = row['vehicle']['speed_mps']
            dt = timestamp-prev[0] if prev else .1
            assert .05 < dt < .16
            da = row['imu']['gyro_radps'][2]*dt if prev else 0.
            ds = .5*(speed+prev[1])*dt if prev else 0.
            prev = timestamp, speed
            step = [dt, ds*math.cos(.5*da), ds*math.sin(.5*da), da]
            inputs.append(dict(mission_id=tag, frame=frame, sim_time_s=timestamp, step=step,
                               latitude=row['gnss']['latitude'], longitude=row['gnss']['longitude'],
                               compass_rad=row['imu']['compass_rad'], bev=bev))
            # Reference points are transformed by the actual CARLA map, not by fitting to GPS.
            pose = row['label_pose']
            geo = town.transform_to_geolocation(carla.Location(*pose['xyz_m']))
            refs.append([frame, *metric(geo.latitude, geo.longitude), pose['yaw_rad']])
        write(ROOT/'inputs'/(tag+'.json'), inputs)
        write(ROOT/'references'/(tag+'.json'), refs)
        clips.append(dict(tag=tag, n=len(inputs), sha=sha, route=route['route'],
                          path=route['path_id'], min_distance=route['min_distance_m'],
                          lanes=sum(len(r['bev']['centers']) for r in inputs),
                          edges=sum(len(r['bev']['links']) for r in inputs),
                          linked=sum(bool(r['bev']['links']) for r in inputs)))
    assert len(clips) == 43 and sum(c['n'] for c in clips) == 9598
    write(ROOT/'manifest.json', dict(model=info['model'], step=info['step'], map=inventory['map_sha256'],
                                    locked=split['locked'], clips=clips))
    print(len(clips), 'clips', {k: sum(c[k] for c in clips) for k in ('n','lanes','edges','linked')})


if __name__ == '__main__':
    import sys
    if 'sd' in sys.argv:
        road_graph()
    if 'data' in sys.argv:
        export()
