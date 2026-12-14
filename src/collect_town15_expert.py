"""Drive specified Town15 coverage paths with BehaviorAgent and retain policy supervision."""

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.local_planner import RoadOption
import carla
from shapely.geometry import LineString
from shapely.ops import unary_union

from campus_route import connect, locate, teacher_plan
from collect import collect
from collect_semantic_sites import SEPARATION_M, angle
from road_network import load_network


def route_path(waypoints):
    return LineString([(wp.transform.location.x,wp.transform.location.y) for wp in waypoints])


def protected_route_geometry(road,planner,split,closed_loop,navigation_osm=None):
    paths = [LineString([point[:2] for point in site['path']]) for site in split['sites'] if site['split']!='train']
    network = load_network(navigation_osm) if navigation_osm is not None else None
    for source in closed_loop:
        route = json.loads(source.read_text())
        path = teacher_plan(planner,[locate(road,anchor) for anchor in route['anchors']])
        paths.append(route_path([waypoint for waypoint,_ in path]))
        if network is not None:
            _,nodes = network.plan(route)
            geo = [road.geolocation_to_transform(carla.GeoLocation(*network.nodes[node])) for node in nodes]
            if len(geo)>1:
                paths.append(LineString([(point.x,point.y) for point in geo]))
    return unary_union(paths)


def project_path(road, site):
    waypoints = []
    references = site.get('waypoint_ids',[None]*len(site['path']))
    for (x,y,z,yaw,*_),reference in zip(site['path'],references,strict=True):
        location = carla.Location(x=float(x),y=float(y),z=float(z))
        if reference is None:
            wp = road.get_waypoint(location,lane_type=carla.LaneType.Driving)
        else:
            road_id,section,lane,distance = reference
            wp = None
            for s in (distance,distance-.005,distance+.005):
                candidate = road.get_waypoint_xodr(road_id,lane,s)
                if candidate is not None and candidate.section_id==section:
                    wp = candidate
                    break
        if wp is None or wp.transform.location.distance(location)>1.25 or abs(angle(wp.transform.rotation.yaw-yaw))>20.:
            raise ValueError(f'Route leaves its declared driving lane at {site["id"]}')
        if not waypoints or wp.id != waypoints[-1].id:
            waypoints.append(wp)
    minimum_points,minimum_length = (14,24.) if site.get('precise_stop') else (20,35.)
    if site.get('short_survey'):
        minimum_points,minimum_length = 3,3.8
    if len(waypoints)<minimum_points or route_path(waypoints).length<minimum_length:
        raise ValueError(f'Route is too short for a full expert recording: {site["id"]}')
    if site.get('tight_turn'):
        dense = []
        for first,last in zip(waypoints,waypoints[1:]):
            dense.append(first)
            if (first.road_id,first.section_id,first.lane_id)!=(last.road_id,last.section_id,last.lane_id):
                continue
            spans = math.ceil(abs(last.s-first.s)/.55)
            for step in range(1,spans):
                waypoint=road.get_waypoint_xodr(first.road_id,first.lane_id,first.s+(last.s-first.s)*step/spans)
                if waypoint is not None and waypoint.section_id==first.section_id:
                    dense.append(waypoint)
        return [*dense,waypoints[-1]]
    return waypoints


def task_for(road, site, waypoints):
    options = [RoadOption.LANEFOLLOW]*len(waypoints)
    turns = []
    previous = False
    for index,wp in enumerate(waypoints):
        if wp.is_junction and not previous and index>0:
            end = next((j for j in range(index+1,len(waypoints)) if not waypoints[j].is_junction),len(waypoints)-1)
            change = angle(waypoints[end].transform.rotation.yaw-waypoints[index-1].transform.rotation.yaw)
            decision = RoadOption.LEFT if change< -28. else RoadOption.RIGHT if change>28. else RoadOption.STRAIGHT
            options[index:end+1] = [decision]*(end+1-index)
            if decision in (RoadOption.LEFT,RoadOption.RIGHT):
                turns.append((end,decision.name.lower()))
        previous = wp.is_junction
    interior = {index:direction for index,direction in turns[:2] if 0<index<len(waypoints)-1}
    for index in (len(waypoints)//3,2*len(waypoints)//3,len(waypoints)//2):
        if len(interior)>=2:
            break
        if 0<index<len(waypoints)-1:
            interior.setdefault(index,'follow')
    anchors = []
    for index, command in [(0,'follow'),*sorted(interior.items()),(len(waypoints)-1,'stop')]:
        geo = road.transform_to_geolocation(waypoints[index].transform.location)
        name = ('departure' if index==0 else 'delivery_stop' if command=='stop'
                else 'junction_exit' if command in ('left','right') else 'delivery_approach')
        anchors.append({'name':name,'latitude':geo.latitude,'longitude':geo.longitude,
                        'altitude':geo.altitude,'command':command})
    task = {'map':'Town15','id':'expert-'+site['id'],'anchors':anchors,'coverage_site':site['id'],
            'coverage_split':site['split'],'planned_turns':site.get('planned_turns',[])}
    if site.get('target_offset_m'):
        task['expert_lateral_offset_m'] = site['target_offset_m']
    if site.get('lookahead_m'):
        task['expert_lookahead_m'] = site['lookahead_m']
    if site.get('survey_steering'):
        task['coverage_steering'] = 'curvature feedforward with heading and cross-track feedback'
    if site.get('offset_profile'):
        task['coverage_offset_profile'] = site['offset_profile']
    if site.get('short_survey'):
        task['short_coverage_survey'] = True
    if 'waypoint_ids' in site:
        task['coverage_reference'] = {'path':site['path'],'waypoint_ids':site['waypoint_ids']}
    return task,list(zip(waypoints,options,strict=True))


def record_site(args, site, source, session, road, planner, fingerprint, protected):
    waypoints = project_path(road,site)
    training = site['split']=='train'
    if training and (site.get('survey_steering') or site.get('short_survey')):
        raise ValueError('Physical coverage surveys cannot be used as training demonstrations')
    if training and route_path(waypoints).distance(protected) < SEPARATION_M:
        raise ValueError('route enters the held-out area')
    route, exact_plan = task_for(road,site,waypoints)
    source.parent.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=source.parent,prefix=f'.{source.name}-partial-'))
    precise_stop = site.get('precise_stop',False) or site.get('slow_retry',False)
    offset = site.get('target_offset_m',0.)
    retry = site.get('slow_retry',False) or bool(offset)
    tight_turn = site.get('tight_turn',False)
    if site.get('short_survey'):
        speed = 4.5
    elif tight_turn:
        speed = 5.5
    elif retry:
        speed = 8.
    else:
        speed = 11.5 if precise_stop else 16.
    config = SimpleNamespace(lidar_only=args.physics_survey,weather=site['weather'],crossing=False,precise_stop=precise_stop,
                             speed_kmh=speed,lateral_offset=offset,tight_turn=tight_turn,lookahead_m=site.get('lookahead_m'),
                             survey_steering=site.get('survey_steering',False),offset_profile=site.get('offset_profile'),
                             max_sim_seconds=max(95.,route_path(waypoints).length/min(3.,speed/3.6)
                                                 +(95. if precise_stop else 50.)),
                             max_wall_hz=args.wall_hz,capture_loss=.035)
    collect(config,work,session=session,route=route,waypoint_plan=exact_plan,map_sha256=fingerprint,
            planner=planner)
    if training:
        actual = [json.loads(row)['label_pose']['xyz_m'][:2] for row in (work/'samples.jsonl').read_text().splitlines()]
        if LineString(actual).distance(protected)<SEPARATION_M:
            raise ValueError('expert trajectory entered the held-out area')
    work.rename(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan','map','existing-sites','capture','rejections'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--closed-loop',type=Path,nargs='+',required=True)
    parser.add_argument('--navigation-osm',type=Path)
    parser.add_argument('--batch-routes',type=int,default=60)
    parser.add_argument('--wall-hz',type=float,default=36.)
    parser.add_argument('--physics-survey',action='store_true',help='Record physical coverage without rendered cameras')
    args = parser.parse_args()
    session = connect()
    _, world = session
    road = world.get_map()
    fingerprint = hashlib.sha256(road.to_opendrive().encode()).hexdigest()
    split = json.loads(args.existing_sites.read_text())
    plan = json.loads(args.plan.read_text())
    if fingerprint!=split['map_sha256'] or fingerprint!=plan['map_sha256'] or args.map.read_text()!=road.to_opendrive():
        raise ValueError('Expert route plan does not match the connected Town15 map')
    if args.physics_survey and any(site['split']!='survey' for site in plan['sites']):
        raise ValueError('Physics-only recording requires survey routes')
    planner = GlobalRoutePlanner(road,2.)
    default_osm = args.map.with_name('Town15-navigation.osm')
    navigation_osm = args.navigation_osm or (default_osm if default_osm.is_file() else None)
    protected = protected_route_geometry(road,planner,split,args.closed_loop,navigation_osm)
    complete = 0
    leases = args.capture/'.leases'
    leases.mkdir(parents=True,exist_ok=True)
    sites = plan['sites']
    first_training = next((index for index,site in enumerate(sites) if site['split']=='train'),None)
    if first_training is not None:
        sites = [sites[first_training],*sites[:first_training],*sites[first_training+1:]]
    for site in sites:
        if complete >= args.batch_routes:
            break
        source = args.capture/site['split']/('expert-'+site['id'])
        if (source/'manifest.json').is_file():
            continue
        try:
            with (leases/site['id']).open('a') as lease:
                try:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (source/'manifest.json').is_file():
                    continue
                record_site(args,site,source,session,road,planner,fingerprint,protected)
            complete += 1
            print(json.dumps({'recorded':site['id'],'split':site['split'],'completed':complete}),flush=True)
        except (ValueError,RuntimeError) as error:
            if ('waiting for the simulator' in str(error) or 'Connection refused' in str(error)
                    or 'clock' in str(error)):
                raise
            attempt = {'site':site['id'],'error':str(error)}
            print(json.dumps(attempt),flush=True)
            with args.rejections.open('a') as output:
                output.write(json.dumps(attempt)+'\n')
    print(json.dumps({'expert_routes_completed':complete}),flush=True)


if __name__=='__main__':
    main()
