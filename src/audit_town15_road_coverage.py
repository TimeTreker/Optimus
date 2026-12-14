"""Measure Town15 road and lane coverage from recorded vehicle poses."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import carla
import numpy as np


def lane_id(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


class RoadCoverage:
    def __init__(self, road, resolution):
        self.road = road
        self.resolution = resolution
        spans = defaultdict(set)
        for waypoint in road.generate_waypoints(resolution):
            if waypoint.lane_type == carla.LaneType.Driving:
                spans[lane_id(waypoint)].add(round(waypoint.s, 3))
        for start,end in road.get_topology():
            for waypoint in (start,end):
                if waypoint.lane_type == carla.LaneType.Driving and lane_id(waypoint) not in spans:
                    spans[lane_id(waypoint)].add(round(waypoint.s,3))
        self.positions = {lane:np.array(sorted(values)) for lane, values in spans.items()}
        self.sections = defaultdict(list)
        for lane in self.positions:
            self.sections[lane[0],lane[2]].append(lane)

    def waypoint_at_sample(self, lane, station):
        road,section,identifier = lane
        for s in (station,station+.001,station-.001,station+.005,station-.005):
            waypoint=self.road.get_waypoint_xodr(road,identifier,float(s))
            if waypoint is not None and waypoint.section_id==section:
                return waypoint
        return None

    def observations(self, poses):
        covered = defaultdict(set)
        skipped = 0
        for xyz, heading in poses:
            waypoint = self.match_pose(xyz,heading)
            if waypoint is None:
                skipped += 1
                continue
            route = lane_id(waypoint)
            points = self.positions[route]
            low = points.searchsorted(waypoint.s-self.resolution/2-1.e-3)
            high = points.searchsorted(waypoint.s+self.resolution/2+1.e-3, side='right')
            covered[route].update(range(low,high))
        return covered, skipped

    def match_pose(self, xyz, heading):
        location = carla.Location(*map(float, xyz))
        waypoint = self.road.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if waypoint is not None and lane_id(waypoint) in self.positions:
            transform = waypoint.transform
            lateral = math.hypot(transform.location.x-location.x, transform.location.y-location.y)
            direction = math.cos(math.radians(transform.rotation.yaw)-heading)
            if lateral <= waypoint.lane_width/2+.35 and abs(transform.location.z-location.z)<=1.8 and direction>=.5:
                return waypoint
        return None

    def report(self, covered):
        roads = defaultdict(lambda:[0,0])
        lane_count = observed_count = 0
        for lane, points in self.positions.items():
            seen = len(covered.get(lane, ()))
            roads[lane[0]][0] += seen
            roads[lane[0]][1] += len(points)
            lane_count += seen > 0
            observed_count += seen
        total = sum(len(points) for points in self.positions.values())
        return {'road_ids_hit':sum(seen>0 for seen,_ in roads.values()),'road_ids_total':len(roads),
                'road_ids_fully_sampled':sum(seen==count for seen,count in roads.values()),
                'lane_sections_hit':lane_count,'lane_sections_total':len(self.positions),
                'lane_points_covered':observed_count,'lane_points_total':total,
                'lane_coverage_fraction':observed_count/total,
                'roads':{str(key):{'covered':seen,'total':count} for key,(seen,count) in sorted(roads.items())}}


def merge(coverage, part):
    for lane, points in part.items():
        coverage[lane].update(points)


def recorded(directory, map_hash, index):
    poses = []
    count = 0
    for manifest_path in sorted(directory.glob('*/manifest.json')):
        if manifest_path.parent.name.startswith('.'):
            continue
        manifest = json.loads(manifest_path.read_text())
        if (manifest['status'] != 'complete' or manifest['map_sha256'] != map_hash
                or manifest['map'].rsplit('/',1)[-1] != 'Town15' or manifest.get('collision_events')):
            continue
        rows = (manifest_path.parent/'samples.jsonl').read_text().splitlines()
        if len(rows) != manifest['samples']:
            raise ValueError(f'Incomplete sensor route {manifest_path.parent}')
        for text in rows:
            pose = json.loads(text)['label_pose']
            poses.append((pose['xyz_m'],pose['yaw_rad']))
        count += 1
    coverage, rejected = index.observations(poses)
    return coverage, {'routes':count,'frames':len(poses),'unmatched_pose_frames':rejected, **index.report(coverage)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('map','capture','collection','plan','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--resolution',type=float,default=2.)
    args = parser.parse_args()
    if args.resolution <= 0:
        parser.error('Expected positive lane-point spacing')
    text = args.map.read_text()
    map_hash = hashlib.sha256(text.encode()).hexdigest()
    index = RoadCoverage(carla.Map('Town15',text),args.resolution)
    plan = json.loads(args.plan.read_text())
    if plan['map_sha256'] != map_hash:
        raise ValueError('The route plan is for another road network')
    total_recorded, planned = defaultdict(set), defaultdict(set)
    result = {'map_sha256':map_hash,'lane_sample_spacing_m':args.resolution,'splits':{}}
    for label,directory in (('new_training',args.capture/'train'),('original_training',args.collection/'train'),
                            ('validation',args.collection/'validation'),('held_out',args.collection/'test')):
        observed, result['splits'][label] = recorded(directory,map_hash,index)
        if label == 'new_training':
            merge(planned,observed)
        merge(total_recorded,observed)
    proposed, _ = index.observations((point[:3],math.radians(point[3])) for site in plan['sites'] for point in site['path'])
    merge(planned,proposed)
    result['recorded_union'] = index.report(total_recorded)
    result['new_training_and_remaining_plan'] = index.report(planned)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps({name:{k:v for k,v in report.items() if k != 'roads'} for name,report in (
        *result['splits'].items(), ('recorded_union',result['recorded_union']),
        ('new_training_and_remaining_plan',result['new_training_and_remaining_plan']))}),flush=True)


if __name__ == '__main__':
    main()
