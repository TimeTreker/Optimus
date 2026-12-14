"""Load paired sensor observations from expert drives or dedicated map sweeps."""

from bisect import bisect_right
import json

import numpy as np
import torch

from bev_policy import CAMERAS, IMAGE_SIZE, relative_pose
from train_bev import Demonstrations, read_sensors, rows


SITE_SCHEMA = 'town15-semantic-sensors/v1'


def read_site(directory, info, use_camera, image_size=IMAGE_SIZE, *, site_map='Town15'):
    frames = rows(directory/'samples.jsonl')
    times = [row['sim_time_s'] for row in frames]
    capture = info['capture']
    if (info['status'] != 'complete' or info['map'].rsplit('/', 1)[-1] != site_map
            or len(frames) != info['samples'] or len(frames) < 80
            or len(capture['dropped_frames']) > .04 * capture['expected_frames']
            or any(new <= old for old,new in zip(times,times[1:]))):
        raise ValueError(f'Invalid {site_map} site capture {directory}')
    required = {'lidar','imu','gnss',*CAMERAS} if use_camera else {'lidar','imu','gnss'}
    images, grids = [], []
    for row in frames:
        stamps = row['capture_times_s']
        if (not required <= stamps.keys()
                or any(abs(stamps[name]-row['sim_time_s']) > .003 for name in required)
                or not all(np.isfinite(row['label_pose']['xyz_m']))
                or not np.isfinite(row['label_pose']['yaw_rad'])):
            raise ValueError(f'Misaligned site frame {directory}/{row["frame"]}')
        rgb, grid = read_sensors(directory,row,info['calibration'],use_camera,image_size)
        if use_camera:
            images.append(rgb)
        grids.append(grid)
    return {'rgb':np.stack(images) if use_camera else None,'lidar':np.stack(grids),'rows':frames,'time':times}


class VectorRecordings:
    def __init__(self, directories, use_camera, image_size=IMAGE_SIZE, *, site_map='Town15'):
        self.episodes, self.routes = [], []
        self.calibration = None
        self.image_size = image_size
        for directory in directories:
            info = json.loads((directory/'manifest.json').read_text())
            if info.get('schema') == SITE_SCHEMA:
                episode = read_site(directory,info,use_camera,image_size,site_map=site_map)
            else:
                drive = Demonstrations([directory],use_camera,image_size)
                if not drive.episodes:
                    continue
                episode, = drive.episodes
            if self.calibration is not None and self.calibration != info['calibration']:
                raise ValueError(f'Recording has a different sensor rig: {directory}')
            self.calibration = info['calibration']
            self.episodes.append(episode)
            self.routes.append({'route':info['route']['id'],'path':str(directory),'site':info.get('site'),
                                'map_sha256':info.get('map_sha256')})


def temporal_inputs(episode, current):
    pair, motion = temporal_pairs(episode, current)
    rgb = episode['rgb'][pair] if episode['rgb'] is not None else np.zeros((len(pair),2,1),dtype=np.uint8)
    lidar = episode['lidar'][pair]
    return tuple(torch.from_numpy(value) for value in (rgb,lidar,motion))


def temporal_pairs(episode, current):
    times = episode['time']
    previous = [max(0,bisect_right(times,times[i]-.32,hi=i)-1) for i in current]
    pair = np.column_stack((previous,current))
    motion = np.stack([relative_pose(episode['rows'][a],episode['rows'][b]) for a,b in pair])
    return pair, motion
