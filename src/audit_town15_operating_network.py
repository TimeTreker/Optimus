"""Audit vehicle-reachable lanes and complete junction maneuvers in Town15."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import carla
import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

from audit_town15_road_coverage import RoadCoverage, lane_id, merge
from campus_route import locate
from collect_semantic_sites import SEPARATION_M, WEATHER, walk


def reachable_lanes(index, missions, *, all_spawns=False, spawn_lanes=(), excluded_roads=()):
    graph = defaultdict(set)
    road = index.road
    for entry, end in road.get_topology():
        node = lane_id(entry)
        graph[node].update(lane_id(wp) for wp in [end,*end.next(.25),*end.next(1.5)]
                           if lane_id(wp) in index.positions)
    for wp in road.generate_waypoints(8.):
        node = lane_id(wp)
        for direction,permission in (('left',carla.LaneChange.Left),('right',carla.LaneChange.Right)):
            if not (int(wp.lane_change) & int(permission)):
                continue
            adjacent = getattr(wp,'get_'+direction+'_lane')()
            if adjacent is not None and lane_id(adjacent) in index.positions and wp.lane_id*adjacent.lane_id>0:
                graph[node].add(lane_id(adjacent))
    origins = set()
    for filename in sorted(missions.rglob('town15-*.json')):
        mission = json.loads(filename.read_text())
        if mission.get('map','').rsplit('/',1)[-1] != 'Town15' or not mission.get('anchors'):
            continue
        wp = road.get_waypoint(locate(road,mission['anchors'][0]),lane_type=carla.LaneType.Driving)
        if wp is not None and lane_id(wp) in index.positions:
            origins.add(lane_id(wp))
    if all_spawns:
        origins.update(key for key in spawn_lanes if key in index.positions)
        for start in road.get_spawn_points():
            wp = road.get_waypoint(start.location,lane_type=carla.LaneType.Driving)
            if wp is not None and lane_id(wp) in index.positions:
                origins.add(lane_id(wp))
    origins = {lane for lane in origins if lane[0] not in excluded_roads}
    if not origins:
        raise ValueError('No delivery departure anchors match Town15 driving lanes')
    reached, pending = set(origins), list(origins)
    while pending:
        for upcoming in graph[pending.pop()] - reached:
            if upcoming[0] in excluded_roads:
                continue
            reached.add(upcoming)
            pending.append(upcoming)
    return origins,reached


def junction_links(description, lane_positions, *, excluded_exits=()):
    driving = {(road,lane) for road,_,lane in lane_positions}
    road_elements = {int(node.get('id')):node for node in description.findall('road')} if excluded_exits else {}
    links = {}
    for junction in description.findall('junction'):
        for connection in junction.findall('connection'):
            entry, connector = int(connection.get('incomingRoad')),int(connection.get('connectingRoad'))
            for lane in connection.findall('laneLink'):
                start, end = int(lane.get('from')),int(lane.get('to'))
                if connector in road_elements:
                    direction = 'successor' if end<0 else 'predecessor'
                    outgoing = road_elements[connector].find(f'link/{direction}[@elementType="road"]')
                    if outgoing is not None and int(outgoing.get('elementId')) in excluded_exits:
                        continue
                if (entry,start) in driving and (connector,end) in driving:
                    links[(entry,start,connector,end)] = int(junction.get('id'))
    return links


def short_entry_aliases(road, links, lane_positions):
    """Recognize legal approaches across a short declared OpenDRIVE entry road."""
    by_connector = defaultdict(set)
    for move in links:
        by_connector[move[2:]].add(move)
    driving = {(road_id,lane) for road_id,_,lane in lane_positions}
    aliases = defaultdict(set)
    for start,_ in road.get_topology():
        connector = start.road_id,start.lane_id
        if connector not in by_connector:
            continue
        adjacent = {(point.road_id,point.lane_id) for point in start.previous(.005)}
        if len(adjacent)!=1:
            continue
        approach = {(point.road_id,point.lane_id) for distance in (.05,.2,.5,.8,1.2,1.6,2.05)
                    for point in start.previous(distance)}
        for observed in (approach & driving)-adjacent:
            key = (*observed,*connector)
            if observed[0]!=connector[0] and key not in links:
                aliases[key].update(move for move in by_connector[connector] if move[:2] in adjacent)
    return {observation:next(iter(moves)) for observation,moves in aliases.items() if len(moves)==1}


def maneuvers(lanes, links, aliases=None):
    transitions = []
    for lane in lanes:
        if not transitions or transitions[-1] != lane:
            transitions.append(lane)
    seen = set()
    aliases = aliases or {}
    for i, (entry, connection) in enumerate(zip(transitions,transitions[1:]),1):
        if entry is None or connection is None:
            continue
        key = (*entry,*connection)
        move = aliases.get(key,key)
        if move not in links:
            continue
        exit_index = i + 1
        while (exit_index<len(transitions) and transitions[exit_index] is not None
               and transitions[exit_index][0]==connection[0]):
            exit_index += 1
        if exit_index<len(transitions) and transitions[exit_index] is not None and transitions[exit_index] not in (entry,move[:2]):
            seen.add(move)
    return seen


def native_turn_spans(reference, links, aliases):
    lanes = [(road,lane) for road,_,lane,_ in reference['waypoint_ids']]
    for i,(entry,connector) in enumerate(zip(lanes,lanes[1:]),1):
        if entry[0]==connector[0]:
            continue
        key = (*entry,*connector)
        move = (aliases or {}).get(key,key)
        if move not in links:
            continue
        end = next((j for j in range(i+1,len(lanes)) if lanes[j][0]!=connector[0]),None)
        if end is not None and lanes[end] not in (entry,move[:2]):
            yield move,max(0,i-3),min(len(lanes),end+3)


def follows_reference(actual, yaw, reference_path, tolerance=1.05):
    coords = reference_path[:,:3]
    segment_length = np.linalg.norm(np.diff(coords,axis=0),axis=1)
    distance = np.r_[0.,segment_length.cumsum()]
    if distance[-1]<3. or len(actual)<4:
        return False
    spacing = np.linspace(0.,distance[-1],math.ceil(distance[-1]/.65)+1)
    centerline = np.column_stack([np.interp(spacing,distance,axis) for axis in coords.T])
    heading = np.interp(spacing,distance,np.unwrap(np.deg2rad(reference_path[:,3])))
    deviation = np.linalg.norm(centerline[:,None]-actual[None],axis=-1)
    angle = np.abs((heading[:,None]-yaw[None]+math.pi)%(2*math.pi)-math.pi)
    supported = (deviation<=tolerance)&(angle<=math.radians(35.))
    matches = []
    cursor = 0
    for row in supported:
        upcoming = np.flatnonzero(row[cursor:])
        if not len(upcoming):
            return False
        cursor += int(upcoming[0])
        matches.append(cursor)
    traveled = actual[matches[0]:matches[-1]+1]
    return (len(traveled)>=4 and np.linalg.norm(np.diff(traveled,axis=0),axis=1).max()<=1.65
            and deviation[:,matches[0]:matches[-1]+1].min(axis=0).max()<=tolerance+.3)


def cover_reference(covered, index, waypoint_ids):
    for road,section,lane,s in waypoint_ids:
        key = road,section,lane
        if key not in index.positions:
            continue
        points = index.positions[key]
        low = points.searchsorted(s-index.resolution/2-.001)
        high = points.searchsorted(s+index.resolution/2+.001,side='right')
        covered[key].update(range(low,high))


def inspect(directory,index,fingerprint,links,*,collision_free_prefixes=False,aliases=None,
            native_references=None,geometric_turns=None,dynamics_only=False):
    observed, covered = set(),defaultdict(set)
    count = 0
    pattern = '.expert-*-partial-*/manifest.json' if collision_free_prefixes else '*/manifest.json'
    if dynamics_only:
        pattern = '.expert-*-partial-*/survey-poses.json'
    for manifest in sorted(directory.glob(pattern)):
        if manifest.parent.name.startswith('.') and not collision_free_prefixes:
            continue
        info = json.loads(manifest.read_text())
        if info['map_sha256']!=fingerprint:
            continue
        if info.get('odometry_source') == 'relative motion along scripted driving-lane sweeps':
            continue
        expected = 'survey_dynamics' if dynamics_only else 'failed' if collision_free_prefixes else 'complete'
        if info['status']!=expected or (info.get('collision_events') and not collision_free_prefixes):
            continue
        point_survey = dynamics_only and info['route'].get('point_coverage_survey',False)
        if point_survey and info['collision_events']:
            continue
        if dynamics_only:
            if info['route'].get('coverage_split')!='survey' or (manifest.parent/'manifest.json').is_file():
                continue
            rows = info['observations']
        else:
            rows = [json.loads(row) for row in (manifest.parent/'samples.jsonl').read_text().splitlines()]
        if collision_free_prefixes:
            # The manifest exists only after the recorder validated sensor synchronization.
            limit = min((event['frame'] for event in info['collision_events']),default=math.inf) - info['sim_hz']
            moving = [row for row in rows if row['frame']<limit and row['vehicle']['speed_mps']>.2]
            poses = [row['label_pose'] for row in moving]
            jumps = [math.dist(a['xyz_m'],b['xyz_m']) for a,b in zip(poses,poses[1:])]
            min_distance = (3. if info['route'].get('short_coverage_survey') else 7.) if dynamics_only else 12.
            if point_survey:
                min_distance = .60
            minimum_poses = 8 if point_survey else 25
            if len(poses)<minimum_poses or sum(jumps)<min_distance or max(jumps,default=0.)>2.5:
                continue
        else:
            poses = [row['label_pose'] for row in rows]
        trace = []
        previous = previous_key = previous_waypoint = None
        for pose in poses:
            waypoint = index.match_pose(pose['xyz_m'],pose['yaw_rad'])
            if waypoint is None:
                trace.append(None)
                previous = previous_key = previous_waypoint = None
                continue
            key = lane_id(waypoint)
            crossed = []
            if previous_key is not None and key!=previous_key:
                before, after = previous['xyz_m'],pose['xyz_m']
                distance = math.dist(before,after)
                if .08<distance<=1.2:
                    # A centimetre-long section can fall between two synchronized poses.
                    # Only credit its station when the poses cross it on the same road and lane.
                    same_lane = (previous_key[0],previous_key[2])==(key[0],key[2])
                    station_span = abs(previous_waypoint.s-waypoint.s)
                    if same_lane and station_span<=2*distance+.12:
                        low,high=sorted((previous_waypoint.s,waypoint.s))
                        for section_key in index.sections[key[0],key[2]]:
                            stations=index.positions[section_key]
                            start=stations.searchsorted(low-.001)
                            end=stations.searchsorted(high+.001,side='right')
                            covered[section_key].update(range(start,end))
                    steps = math.ceil(distance/.04)
                    yaw = previous['yaw_rad']
                    turn = math.remainder(pose['yaw_rad']-yaw,2*math.pi)
                    for step in range(1,steps):
                        fraction = step/steps
                        point = [start+fraction*(end-start) for start,end in zip(before,after)]
                        intermediate = index.match_pose(point,yaw+fraction*turn)
                        if intermediate is not None:
                            crossed.append(intermediate)
            for matched in (*crossed,waypoint):
                match_key = lane_id(matched)
                trace.append((match_key[0],match_key[2]))
                points = index.positions[match_key]
                a = points.searchsorted(matched.s-index.resolution/2-.001)
                b = points.searchsorted(matched.s+index.resolution/2+.001,side='right')
                covered[match_key].update(range(a,b))
            previous,previous_key,previous_waypoint = pose,key,waypoint
        episode_turns = set() if point_survey else maneuvers(trace,links,aliases)
        route = info['route'] if isinstance(info.get('route'),dict) else {}
        reference = route.get('coverage_reference') or (native_references or {}).get(route.get('coverage_site'))
        if reference and not point_survey:
            actual = np.asarray([pose['xyz_m'] for pose in poses])
            yaw = np.asarray([pose['yaw_rad'] for pose in poses])
            path = np.asarray(reference['path'])
            matched_lanes=set(trace)
            for move,start,end in native_turn_spans(reference,links,aliases):
                tolerance = 1.25 if move[2:] in matched_lanes else 1.05
                if move in episode_turns or not follows_reference(actual,yaw,path[start:end],tolerance):
                    continue
                episode_turns.add(move)
                if geometric_turns is not None:
                    geometric_turns.add(move)
                cover_reference(covered,index,reference['waypoint_ids'][start:end])
            for start in range(0,len(path)-2,6):
                end = min(start+9,len(path))
                if follows_reference(actual,yaw,path[start:end]):
                    cover_reference(covered,index,reference['waypoint_ids'][start:end])
        observed.update(episode_turns)
        count += len(poses)
    return count,observed,covered


def approach_from(middle, entry, count):
    route = []
    connector = middle.road_id,middle.lane_id
    wp = middle
    for _ in range(count):
        available = wp.previous(2.)
        if not available:
            break
        yaw = wp.transform.rotation.yaw
        preference = ((wp.road_id,wp.lane_id),connector,entry) if (wp.road_id,wp.lane_id)!=connector else (connector,entry)

        def rank(candidate):
            lane = candidate.road_id,candidate.lane_id
            order = preference.index(lane) if lane in preference else len(preference)
            difference = (candidate.transform.rotation.yaw-yaw+180)%360-180
            return order,abs(difference)

        wp = min(available,key=rank)
        route.append(wp)
    return route


def driven_near(index, observed, waypoint):
    key = lane_id(waypoint)
    if key not in observed or key not in index.positions:
        return False
    points = index.positions[key]
    low = points.searchsorted(waypoint.s-index.resolution/2)
    high = points.searchsorted(waypoint.s+index.resolution/2,side='right')
    return any(point in observed[key] for point in range(low,high))


def plan_missing(index,links,observed,protected, *, include_survey=False, variants=False, aliases=None,
                 driven=None, unvisited_junctions=(), unvisited_turns=()):
    by_connector = defaultdict(list)
    for lane,positions in index.positions.items():
        by_connector[lane[0],lane[2]].append(positions[len(positions)//2])
    covered_junctions = {links[move] for move in observed if move in links}
    choices = []
    blocked = Counter()
    for move,junction in sorted(links.items(),key=lambda pair:(pair[1] in covered_junctions,pair[1],pair[0])):
        if move in observed:
            continue
        road, lane = move[2:]
        for s in by_connector[road,lane]:
            middle = index.road.get_waypoint_xodr(road,lane,float(s))
            if middle is None:
                continue
            lengths = [(21,21),(16,26),(26,16),(12,36),(30,26),(32,17)] if variants else [(21,21)]
            known_start = driven is not None and (junction in unvisited_junctions or move in unvisited_turns)
            if variants and move in unvisited_turns:
                lengths.extend(((8,34),(6,38)))
            previous = approach_from(middle,move[:2],120 if known_start else max(before for before,_ in lengths))
            if known_start:
                last = 6
                for before,point in enumerate(previous,1):
                    if before-last>=24 and not point.is_junction and driven_near(index,driven,point):
                        lengths.append((before,21))
                        last = before
            for before,after in lengths:
                sequence = [*reversed(previous[:before]),middle,*walk(middle,'next',after)]
                actual = [(wp.road_id,wp.lane_id) for wp in sequence]
                if (len(sequence)<(14 if variants else 24) or (sequence[0].is_junction and not variants)
                        or move not in maneuvers(actual,links,aliases)):
                    continue
                transforms = [wp.transform for wp in sequence]
                path = [[t.location.x,t.location.y,t.location.z,t.rotation.yaw,t.rotation.pitch,t.rotation.roll]
                        for t in transforms]
                curve = LineString([p[:2] for p in path])
                distance = curve.distance(protected)
                longest = 290. if before>32 else 114. if variants else 88.
                if not ((26. if variants else 40.) <= curve.length <= longest):
                    continue
                if distance<SEPARATION_M+5.:
                    blocked[junction] += 1
                    if not include_survey:
                        continue
                waypoint_ids = [[*lane_id(wp),wp.s] for wp in sequence]
                offsets = (0.,-.30,.30) if (variants and move in unvisited_turns
                                             and min(wp.lane_width for wp in sequence)>=2.65) else (0.,)
                for offset in offsets:
                    choices.append((junction,move,path,round(distance,2),waypoint_ids,offset))
            if any(entry[1]==move for entry in choices):
                break
    # Put one route per missing junction ahead of additional lane movements.
    prioritized, more, selected = [], [], set(covered_junctions)
    for entry in choices:
        destination = more if entry[0] in selected else prioritized
        destination.append(entry)
        selected.add(entry[0])
    routes = [{'id':f't15-junction-{junction}-{move[0]}-{move[1]}-{move[2]}-{move[3]}' + (f'-{number}' if variants else ''),
               'split':('train' if distance>=SEPARATION_M+5. else 'survey'),
               'target_kind':'road','junction_id':junction,'maneuver':list(move),
               'path':path,'weather':WEATHER[junction%len(WEATHER)],'distance_to_frozen_sites_m':distance,
               **({'waypoint_ids':waypoint_ids} if variants else {}),
               **({'target_offset_m':offset} if offset else {})}
              for number,(junction,move,path,distance,waypoint_ids,offset) in enumerate((*prioritized,*more))]
    return routes,len(prioritized),blocked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('map','capture','collection','missions','output','priority-plan'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    source=args.map.read_text()
    fingerprint=hashlib.sha256(source.encode()).hexdigest()
    index=RoadCoverage(carla.Map('Town15',source),2.)
    origins,reachable=reachable_lanes(index,args.missions)
    lane_positions={key:points for key,points in index.positions.items() if key in reachable}
    links=junction_links(ElementTree.fromstring(source),lane_positions)
    aliases=short_entry_aliases(index.road,links,lane_positions)
    report={'map_sha256':fingerprint,'departure_lanes':sorted(origins),'splits':{}}
    all_movements,all_observations=set(),defaultdict(set)
    for name, directory in (('new_training',args.capture/'train'),('original_training',args.collection/'train'),
                             ('validation',args.collection/'validation'),('held_out',args.collection/'test')):
        frames,moves,covered=inspect(directory,index,fingerprint,links,aliases=aliases)
        report['splits'][name]={'frames':frames,'junction_ids':sorted({links[move] for move in moves}),
                                'completed_movements':len(moves)}
        all_movements.update(moves)
        merge(all_observations,covered)
    junctions=set(links.values())
    done={links[move] for move in all_movements}
    plan=json.loads((args.collection/'sites.json').read_text())
    if fingerprint!=plan['map_sha256']:
        raise ValueError('The frozen split belongs to a different map')
    protected=unary_union([LineString([p[:2] for p in site['path']]) for site in plan['sites'] if site['split']!='train'])
    new_sites,missing_junctions,blocked=plan_missing(index,links,all_movements,protected,aliases=aliases)
    reachable_points=sum(map(len,lane_positions.values()))
    observed_points=sum(len(all_observations[key]) for key in reachable)
    report.update(reachable_driving_road_ids=len({key[0] for key in reachable}),
                  reachable_lane_sections=len(reachable),operating_lane_points=reachable_points,
                  operating_lane_points_observed=observed_points,observed_junction_ids=sorted(done),
                  unobserved_junction_ids=sorted(junctions-done),reachable_junctions=len(junctions),
                  observed_movements=len(all_movements),reachable_movements=len(links),
                  new_routes=len(new_sites),missing_junctions_with_planned_route=missing_junctions,
                  candidate_movements_intersecting_heldout_buffer=dict(blocked))
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    with args.priority_plan.open('x') as stream:
        json.dump({'map_sha256':fingerprint,'priority':[site['id'] for site in new_sites],
                   'distinct_junctions_first':missing_junctions,'new_sites':new_sites},
                  stream,separators=(',',':'),allow_nan=False)
    print(json.dumps({'roads':report['reachable_driving_road_ids'],'lane_fraction':observed_points/reachable_points,
                      'junctions_observed':len(done),'junctions_total':len(junctions),
                      'verified_maneuvers':len(all_movements),'possible_maneuvers':len(links),
                      'newly_prioritized_junctions':missing_junctions,'new_routes':len(new_sites)}),flush=True)


if __name__=='__main__':
    main()
