"""Package verified CARLA traces, camera frames, and event intervals for the local replay."""

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path


def detected_stops(rows, result):
    """Use observed speed and intermittent control sources, with the launch wait excluded."""
    stops, interval = [], []
    departed = False

    def close(end):
        if not interval or end - interval[0]['sim_time_s'] < .50 - 1e-6:
            return
        start = interval[0]['sim_time_s']
        sources = Counter(row['source'] for row in interval)
        stopped_at_goal = result == 'complete' and interval[-1] is rows[-1]
        stops.append({'type': 'stop', 'time': start, 'end': end, 'duration': end - start,
                      'goal_distance_m': interval[0]['goal_distance_m'], 'at_goal': stopped_at_goal,
                      'sources': dict(sources), 'main_source': sources.most_common(1)[0][0]})

    for row in rows:
        speed = row['speed_mps']
        departed = departed or speed > .45
        if departed and speed < .25:
            interval.append(row)
        elif interval:
            close(row['sim_time_s'])
            interval.clear()
    if interval:
        close(rows[-1]['sim_time_s'])
    return stops


def export_run(root, number, decoder_epoch):
    name = f'town15-bev-{number}'
    directory = root / number
    if not (directory / 'run.json').is_file():
        return None
    report = json.loads((directory / 'run.json').read_text())
    if report['map'].rsplit('/', 1)[-1] != 'Town15' or report['route'] != name:
        raise ValueError(f'Recording does not belong to {name}')
    native = report['policy'] in ('METIS ACS-BEV V1.2','METIS ACS-BEV V1.53','METIS ACS-BEV V1.54','METIS ACS-BEV V1.55','METIS ACS-BEV V1.56','METIS ACS-BEV V1.57')
    if (report['checkpoint_epoch'] if native else report['decoder_overfit_epoch']) != decoder_epoch:
        raise ValueError('The recording did not use the requested driving decoder')
    if (not native and report['seen_in_training']) or report['expert_used']:
        raise ValueError('Unexpected policy or expert control')
    with (directory / 'run.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or any(a['frame'] >= b['frame'] for a, b in zip(rows, rows[1:])):
        raise ValueError('An ordered, nonempty simulator trace is required')
    camera_file = directory / 'camera-frames.json'
    cameras = json.loads(camera_file.read_text()) if camera_file.is_file() else []
    observation_frames = [camera['frame'] for camera in cameras]
    if any(a >= b for a, b in zip(observation_frames, observation_frames[1:])):
        raise ValueError('Camera observations are out of order')
    for record in cameras:
        for file in record['files'].values():
            if not (directory / file).is_file():
                raise FileNotFoundError(directory / file)
    if report.get('sensor_mode')=='lidar_diagnostic' and native:
        if cameras or report['camera']:
            raise ValueError('Ambiguous camera-free diagnostic')
    elif not cameras:
        raise ValueError('This camera policy produced no replay images')

    frames = [row['frame'] for row in rows]

    def time_at(frame):
        index = bisect_left(frames, frame)
        return rows[min(index, len(rows) - 1)]['sim_time_s'] if frame <= rows[-1]['frame'] else (
            (frame - report['start_frame']) * .05)

    stops = detected_stops(rows, report['result'])
    events = stops + [{'type': 'collision', 'time': time_at(row['frame']), 'actor': row['actor'], 'frame': row['frame']}
                      for row in report['collisions']]
    scene = report['scene']
    for key, label in (('trigger_frame', 'pedestrian_enter'), ('clear_frame', 'pedestrian_clear')):
        if scene.get(key) is not None:
            events.append({'type': label, 'time': time_at(scene[key]), 'frame': scene[key]})
    if report['result'] != 'collision':
        events.append({'type': 'finish', 'time': rows[-1]['sim_time_s'], 'result': report['result']})
    report['stop_count'] = len(stops)
    report['camera_frames'] = len(cameras)
    report['chase_frames'] = sum('chase' in camera['files'] for camera in cameras)
    return {'id': number, 'summary': report, 'events': sorted(events, key=lambda item: item['time']),
            'telemetry': rows, 'cameras': cameras}


def main(args):
    payload = {number: item for number in ('06', '07')
               if (item := export_run(args.root, number, args.decoder_epoch)) is not None}
    if not payload:
        raise ValueError('Neither route produced a completed closed-loop report')
    path = args.root / 'replay.json'
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    temporary.replace(path)
    print(json.dumps({number: {key: item['summary'][key] for key in ('result', 'stop_count', 'camera_frames',
                      'chase_frames', 'collisions', 'goal_distance_m', 'traveled_m')}
                      for number, item in payload.items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--decoder-epoch', required=True, type=int)
    main(parser.parse_args())
