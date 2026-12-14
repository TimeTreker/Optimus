"""Plan the next Town15 driving batch by observed lanes and completed turns."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree

from agents.navigation.global_route_planner import GlobalRoutePlanner
import carla
from shapely.geometry import LineString

from audit_town15_operating_network import inspect, junction_links, maneuvers, plan_missing, reachable_lanes, short_entry_aliases
from audit_town15_road_coverage import RoadCoverage, lane_id, merge
from collect_semantic_sites import SEPARATION_M, WEATHER, walk
from collect_town15_expert import protected_route_geometry
from plan_town15_road_gaps import path_labels, propose


def route_trace(index,site):
    if 'waypoint_ids' in site:
        return [(road,lane) for road,_,lane,_ in site['waypoint_ids']]
    trace = []
    for point in site['path']:
        wp = index.match_pose(point[:3],math.radians(point[3]))
        trace.append((wp.road_id,wp.lane_id) if wp is not None else None)
    return trace


def gaps(seen, network, excluded_points=()):
    return {(lane,i) for lane,points in network.items() for i in range(len(points))
            if i not in seen.get(lane,()) and (lane,i) not in excluded_points}


def spawn_approaches(index, spawns, missing_lanes):
    directions = {(road,lane) for road,_,lane in missing_lanes}
    for spawn in spawns:
        if spawn['lane'] is None or (spawn['lane'][0],spawn['lane'][2]) not in directions:
            continue
        waypoint = index.match_pose(spawn['xyz_m'],math.radians(spawn['yaw_deg']))
        if waypoint is None or lane_id(waypoint)!=tuple(spawn['lane']):
            continue
        sequence = [waypoint,*walk(waypoint,'next',62)]
        if len(sequence)<14:
            continue
        transforms = [wp.transform for wp in sequence]
        path = [[pose.location.x,pose.location.y,pose.location.z,pose.rotation.yaw,pose.rotation.pitch,pose.rotation.roll]
                for pose in transforms]
        if LineString([point[:2] for point in path]).length>=25.:
            yield {'path':path,'waypoint_ids':[[*lane_id(wp),wp.s] for wp in sequence],
                   'target_kind':'road','precise_stop':True}


def crosses_unavailable_interval(waypoint_ids, excluded_intervals):
    if not excluded_intervals:
        return False
    previous = None
    for road,section,lane,s in waypoint_ids:
        key = road,section,lane
        start = previous[1] if previous is not None and previous[0]==key else s
        lower,upper = sorted((start,s))
        if any(low<=upper and high>=lower for low,high in excluded_intervals.get(key,())):
            return True
        previous = key,s
    return False


def select_routes(index, links, protected, sites, rejected, limit, physical_missing, deferred_moves,
                  expert_missing, deferred_expert_moves, aliases, excluded_roads, excluded_intervals,
                  *, focus_physical=False, offset_failures=None):
    candidates = []
    for site in sites:
        path = site['path']
        trace = route_trace(index,site)
        if any(lane is not None and lane[0] in excluded_roads for lane in trace):
            continue
        if crosses_unavailable_interval(site.get('waypoint_ids',()),excluded_intervals):
            continue
        shape = LineString([point[:2] for point in path])
        if shape.length<35. or len(path)<20 or site.get('maneuver') is not None:
            site = {**site,'precise_stop':True}
        distance = shape.distance(protected)
        split = 'survey' if site.get('survey_steering') or site.get('short_survey') or distance<SEPARATION_M+5. else 'train'
        signature = ['precise_stop',path] if site.get('precise_stop') else path
        if 'waypoint_ids' in site:
            signature = ['lane_reference',signature,site['waypoint_ids']]
        if site.get('target_offset_m'):
            signature = ['lane_offset',site['target_offset_m'],signature]
        if site.get('tight_turn'):
            signature = ['low_speed_dense_waypoints',site.get('lookahead_m'),signature]
        if site.get('survey_steering'):
            signature = ['curvature_survey',site.get('offset_profile'),signature]
        if site.get('short_survey'):
            signature = ['short_physical_survey',signature]
        key = hashlib.sha256(json.dumps(signature,separators=(',',':')).encode()).hexdigest()[:16]
        identifier = 'op-'+key
        if identifier in rejected:
            continue
        points = path_labels(index,path,site.get('waypoint_ids')) & expert_missing
        turns = maneuvers(trace,links,aliases) & deferred_expert_moves
        if split=='survey':
            points &= physical_missing
            turns &= deferred_moves
        if points or turns:
            metadata = {**site,'id':identifier,'split':split,'distance_to_heldout_m':round(distance,2),
                        'weather':site.get('weather',WEATHER[int(key,16)%len(WEATHER)]),
                        'planned_turns':[list(turn) for turn in sorted(turns)]}
            candidates.append((metadata,points,turns))
    selected = []
    final_turns = deferred_moves.copy() if focus_physical and len(deferred_moves)<=3 else set()
    physically_unseen_junctions = set(links.values())-{links[move] for move in set(links)-deferred_moves}
    while candidates and len(selected)<limit:
        def usefulness(item):
            site,points,turns = item
            lane_gain = points & (physical_missing if site['split']=='survey' else expert_missing)
            turn_gain = turns & (deferred_moves if site['split']=='survey' else deferred_expert_moves)
            unseen_turns = turn_gain & deferred_moves
            new_junctions = {links[turn] for turn in unseen_turns} & physically_unseen_junctions
            failed = sum((offset_failures or {}).get((move,site.get('target_offset_m',0.)),0) for move in unseen_turns)
            gain = (110*len(new_junctions)+95*len(unseen_turns)+14*len(turn_gain)
                    +len(lane_gain)+2*len(lane_gain & physical_missing))
            attempt_penalty = 3*min(failed,6)
            if site.get('tight_turn'):
                attempt_penalty = 0
            if site.get('survey_steering'):
                attempt_penalty = -8
            if site.get('offset_profile'):
                attempt_penalty -= 9
                if site['offset_profile'].get('rear_tracking_m'):
                    attempt_penalty -= 6
            if site.get('verified_offset'):
                attempt_penalty -= 6
            if site.get('short_survey'):
                attempt_penalty += 3
            return (max(1,gain-attempt_penalty) if gain else 0,
                    int(site['split']=='train'),site['id'])
        best = max(range(len(candidates)),key=lambda idx:usefulness(candidates[idx]))
        if not usefulness(candidates[best])[0]:
            break
        site,points,turns = candidates.pop(best)
        if any(saved['id']==site['id'] for saved in selected):
            continue
        selected.append(site)
        physical_missing.difference_update(points)
        deferred_moves.difference_update(turns)
        physically_unseen_junctions.difference_update(links[move] for move in turns)
        if site['split']=='train' or focus_physical:
            expert_missing.difference_update(points)
            deferred_expert_moves.difference_update(turns)
    if final_turns and len(selected)<limit:
        attempted = {site['id'] for site in selected}
        for move in sorted(final_turns):
            trial_routes = [(site,points) for site,points,turns in candidates
                            if move in turns and site['id'] not in attempted and site.get('survey_steering')]
            trial_routes.sort(key=lambda row: (not bool(row[0].get('offset_profile',{}).get('rear_tracking_m')),
                                               not bool(row[0].get('offset_profile')),len(row[0]['path']),-len(row[1])))
            different_profiles = set()
            for site,_ in trial_routes:
                variant=json.dumps(site.get('offset_profile',{}),sort_keys=True),site.get('target_offset_m',0.)
                if variant in different_profiles:
                    continue
                selected.append(site)
                attempted.add(site['id'])
                different_profiles.add(variant)
                if len(selected)>=limit or len(different_profiles)>=3:
                    break
    return selected


def plan_batch(index, network, links, protected, observed, moves, expert, expert_moves, legacy, rejected, limit,
               reserved=(), aliases=None, excluded_roads=(), excluded_points=(), excluded_intervals=None, spawns=(),
               focus_physical=False, offset_failures=None, fitted_lanes=None, survey_profiles=None):
    physical_missing = gaps(observed,network,excluded_points)
    deferred_moves = set(links)-moves
    if not (physical_missing or deferred_moves):
        return []
    expert_missing = physical_missing.copy() if focus_physical else gaps(expert,network,excluded_points)
    deferred_expert_moves = deferred_moves.copy() if focus_physical else set(links)-expert_moves
    for site in reserved:
        points = path_labels(index,site['path'],site.get('waypoint_ids'))
        turns = maneuvers(route_trace(index,site),links,aliases)
        physical_missing.difference_update(points)
        deferred_moves.difference_update(turns)
        if site['split']=='train':
            expert_missing.difference_update(points)
            deferred_expert_moves.difference_update(turns)
    missing_lanes = {lane for lane,_ in physical_missing}
    unvisited = set(links.values())-{links[move] for move in moves}
    available, _, _ = plan_missing(index,links,moves if focus_physical else expert_moves,
                                   protected,include_survey=True,variants=True,aliases=aliases,
                                   driven=observed,unvisited_junctions=unvisited,unvisited_turns=deferred_moves)
    failed_turns=Counter()
    for (move,_),count in (offset_failures or {}).items():
        failed_turns[move]+=count
    for site in tuple(available):
        move=tuple(site['maneuver'])
        if move in deferred_moves and failed_turns[move]>=3 and not site.get('target_offset_m'):
            for lookahead,offset in ((2.1,-.12),(2.6,0.),(1.6,.12)):
                available.append({**site,'tight_turn':True,'lookahead_m':lookahead,'target_offset_m':offset})
        if move in deferred_moves and failed_turns[move]>=8 and not site.get('target_offset_m'):
            for offset in (0.,-.16):
                available.append({**site,'tight_turn':True,'survey_steering':True,'target_offset_m':offset})
            profile=(survey_profiles or {}).get(move[2:])
            if profile:
                base_profile={key:value for key,value in profile.items()
                              if key not in ('kinematic_path','kinematic_evidence','reference_rear_offset_m')}
                available.append({**site,'tight_turn':True,'survey_steering':True,
                                  'target_offset_m':base_profile['entry_offset_m'],'offset_profile':base_profile})
                for preview,entry in ((.85,-.35),(1.85,-.35),(1.2,-.42)):
                    trial={**base_profile,'heading_preview_m':preview,'entry_offset_m':entry}
                    available.append({**site,'tight_turn':True,'survey_steering':True,
                                      'target_offset_m':entry,'offset_profile':trial})
                trial={**base_profile,'entry_offset_m':-.40,'track_front_clearance':True}
                available.append({**site,'tight_turn':True,'survey_steering':True,
                                  'target_offset_m':trial['entry_offset_m'],'offset_profile':trial})
                if profile.get('kinematic_path'):
                    for lookahead in (1.65,2.35,2.8):
                        trial={**profile,'entry_offset_m':-.25,'rear_tracking_m':lookahead}
                        available.append({**site,'tight_turn':True,'survey_steering':True,
                                          'target_offset_m':trial['entry_offset_m'],'offset_profile':trial})
                    trial={**profile,'entry_offset_m':-.25,'rear_tracking_m':2.1,'junction_speed_kmh':1.8}
                    available.append({**site,'tight_turn':True,'survey_steering':True,
                                      'target_offset_m':trial['entry_offset_m'],'offset_profile':trial})
                    for speed in (1.8,3.2):
                        trial={**profile,'entry_offset_m':-.20,'rear_tracking_m':2.35,
                               'junction_speed_kmh':speed,'rear_heading_gain':.60}
                        available.append({**site,'tight_turn':True,'survey_steering':True,
                                          'target_offset_m':trial['entry_offset_m'],'offset_profile':trial})
                    trial={**profile,'entry_offset_m':-.20,'rear_tracking_m':2.35,'junction_speed_kmh':2.4,
                           'rear_heading_gain':.60,'ackermann_survey':True}
                    available.append({**site,'tight_turn':True,'survey_steering':True,
                                      'target_offset_m':trial['entry_offset_m'],'offset_profile':trial})
    generated = list(propose(index,observed if focus_physical else expert,protected,include_survey=True))
    generated.extend(propose(index,observed,protected,include_survey=True,lead=30,follow=51,spacing=50.,
                             min_length=115.,max_length=166.,lanes=missing_lanes))
    generated.extend(spawn_approaches(index,spawns,missing_lanes))
    if focus_physical:
        # Include valid approaches that start or stop near a map discontinuity.
        for lead,follow,max_length in ((20,0,55.),(20,3,55.),(0,20,55.),(0,34,74.)):
            for site in propose(index,observed,protected,include_survey=True,lead=lead,follow=follow,spacing=4.,
                                min_length=25.,max_length=max_length,lanes=missing_lanes,precise_approach=True):
                generated.append({**site,'precise_stop':True})
    if focus_physical and len(physical_missing)<=150:
        for lead,follow in ((0,8),(8,0),(4,6),(0,3),(3,0)):
            for site in propose(index,observed,protected,include_survey=True,lead=lead,follow=follow,spacing=2.,
                                min_length=3.8,max_length=24.,lanes=missing_lanes,precise_approach=True,min_waypoints=3):
                generated.append({**site,'precise_stop':True,'short_survey':True})
    for site in tuple(generated):
        waypoints=site.get('waypoint_ids',())
        if not waypoints:
            continue
        start=tuple(waypoints[0][:3])
        if start in (fitted_lanes or {}):
            generated.append({**site,'precise_stop':True,'verified_offset':True,'target_offset_m':fitted_lanes[start]})
    selected = select_routes(index,links,protected,[*available,*generated,*legacy],rejected,limit,
                             physical_missing,deferred_moves,expert_missing,deferred_expert_moves,aliases,excluded_roads,
                             excluded_intervals or {},focus_physical=focus_physical,offset_failures=offset_failures)
    if selected or not (physical_missing or deferred_moves) or reserved:
        return selected

    # A staggered start or a longer exit can recover gaps left by the ordinary routes.
    alternatives = []
    for lead,follow in ((6,40),(25,11),(38,32),(24,38),(8,16),(12,15),(16,8),(40,7)):
        alternatives.extend(propose(index,observed,protected,include_survey=True,lead=lead,follow=follow,
                                    spacing=4.,min_length=25.,max_length=150.,lanes=missing_lanes,precise_approach=True))
    for site in alternatives:
        site['precise_stop'] = True
    return select_routes(index,links,protected,alternatives,rejected,limit,physical_missing,deferred_moves,
                         physical_missing.copy(),deferred_moves.copy(),aliases,excluded_roads,excluded_intervals or {},
                         focus_physical=True)


def archived_references(index,links,aliases,protected,root,fingerprint):
    references = {}
    historical = defaultdict(list)
    for file in root.rglob('coverage-*-plan.json'):
        if not file.with_name(file.name.replace('-plan.json','-report.json')).is_file():
            continue
        archived = json.loads(file.read_text())
        if archived['map_sha256']!=fingerprint:
            continue
        for site in archived['sites']:
            if 'waypoint_ids' in site:
                references[site['id']] = site
            elif 'maneuver' in site:
                key = tuple(site['maneuver']),tuple(map(tuple,site['path']))
                historical[key].append(site['id'])
    wanted = {move for move,_ in historical}
    if wanted:
        restored,_,_ = plan_missing(index,{move:junction for move,junction in links.items() if move in wanted},set(),
                                    protected,include_survey=True,variants=True,aliases=aliases)
        for site in restored:
            key = tuple(site['maneuver']),tuple(map(tuple,site['path']))
            for identifier in historical.get(key,()):
                references[identifier] = site
    return references


def verify_obstruction(item, evidence, network, map_description, excluded_roads, spawn_lanes):
    key=item['road_id'],item['section_id'],item['lane_id']
    if sum(lane[:2]==key[:2] and lane[2]*key[2]>0 for lane in network)!=1:
        raise ValueError(f'Cannot establish a single-lane obstruction for {key}')
    station=item['barrier_s_m']
    lower,upper=item['s_m']
    if not lower<=station<=upper:
        raise ValueError(f'Obstruction is outside the excluded interval for {key}')
    measured={sample['s_m']:sample for block in evidence['blocks'] if tuple(block['lane'])==key and block['control_seen']
              for sample in block['target_samples']}
    proof=measured.get(station)
    if proof is None or not any(label==item['obstacle_label'] and proof['lane_width_m']/2+abs(offset)<item['vehicle_width_m']
                               for row in proof['horizontal_sections'] for label,offset in row['hits']):
        raise ValueError(f'No confirmed fixed obstacle inside the vehicle clearance for {key}')
    if 'isolated_exit_road' in item:
        exit_road=item['isolated_exit_road']
        road=map_description.find(f'road[@id="{key[0]}"]')
        end='predecessor' if key[2]>0 else 'successor'
        exit_link=road.find(f'link/{end}[@elementType="road"]')
        if (key in spawn_lanes or exit_road not in excluded_roads or exit_link is None
                or int(exit_link.attrib['elementId'])!=exit_road or (key[2]>0 and lower!=0.)):
            raise ValueError(f'No verified isolated outlet for {key}')
    else:
        for s in network[key]:
            if lower<=s<=upper and abs(s-station)>1.:
                sample=measured.get(round(float(s),2))
                if sample is None or sample['lane_width_m']>=item['vehicle_width_m']:
                    raise ValueError(f'Additional excluded station has no verified width restriction at {key}, {s:.2f} m')


def settled_offsets(item, root, fingerprint):
    probe=json.loads((root/item['surface_probes']).read_text())
    if probe['map_sha256']!=fingerprint:
        raise ValueError('Vehicle offset verification uses a different Town15 map')
    key=tuple(item['lane'])
    return {(sample['s_m'],placement['offset_m']) for block in probe['blocks']
            if block['control_seen'] and tuple(block['lane'])==key
            for sample in block['target_samples'] for placement in sample['vehicle_fit']
            if placement['outcome']=='settled'}


def verify_early_contacts(item, index, capture, fingerprint):
    lane=item['road_id'],item['section_id'],item['lane_id']
    offsets=set()
    for identifier in item['capture_ids']:
        for path in (capture/'expert/survey').glob(f'.expert-{identifier}-partial-*/survey-poses.json'):
            episode=json.loads(path.read_text())
            route=episode['route']
            if episode['map_sha256']!=fingerprint or route.get('coverage_split')!='survey':
                continue
            first=route['coverage_reference']['waypoint_ids'][0]
            if tuple(first[:3])!=lane or abs(first[3]-item['station_m'])>.12:
                continue
            contacts=episode['collision_events']
            samples=episode['observations']
            if contacts and samples and all(event['other_actor_id']==0 for event in contacts) and len(samples)<=18:
                offsets.add(route.get('expert_lateral_offset_m',0.))
    waypoint=index.waypoint_at_sample(lane,item['station_m'])
    if waypoint is None:
        raise ValueError(f'Invalid contact-survey station for {lane}')
    margin=(waypoint.lane_width-item['vehicle_width_m'])/2.
    if (not offsets or 0. not in offsets or margin<=0. or min(offsets)>-.85*margin or max(offsets)<.85*margin):
        raise ValueError(f'Contact tests do not span the usable van positions for {lane}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('map','capture','collection','missions','output','report','rejections'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--closed-loop',type=Path,nargs='+',required=True)
    parser.add_argument('--navigation-osm',type=Path)
    parser.add_argument('--seed-plan',type=Path,nargs='*',default=[])
    parser.add_argument('--reserve-plan',type=Path,nargs='*',default=[])
    parser.add_argument('--batch-routes',type=int,default=72)
    args=parser.parse_args()
    map_xml=args.map.read_text()
    fingerprint=hashlib.sha256(map_xml.encode()).hexdigest()
    split=json.loads((args.collection/'sites.json').read_text())
    if split['map_sha256']!=fingerprint:
        raise ValueError('The frozen geographic split belongs to another map')
    road=carla.Map('Town15',map_xml)
    index=RoadCoverage(road,2.)
    evidence_root=args.collection/'town15-scale/operating-e2e'
    spawns_path=evidence_root/'town15-simulator-spawn-points.json'
    spawns=[]
    if spawns_path.is_file():
        spawn_data=json.loads(spawns_path.read_text())
        if spawn_data['map_sha256']!=fingerprint:
            raise ValueError('Simulator spawn points refer to another Town15 map')
        spawns=spawn_data['spawns']
    spawn_lanes={tuple(point['lane']) for point in spawns if point['lane'] is not None}
    exclusions_path=evidence_root/'physical-exclusions.json'
    exclusions=[]
    lane_exclusions=[]
    obstructions=[]
    vehicle_clearance=[]
    width_limits=[]
    early_contacts=[]
    fitted_lanes={}
    survey_profiles={}
    if exclusions_path.is_file():
        evidence=json.loads(exclusions_path.read_text())
        if evidence['map_sha256']!=fingerprint:
            raise ValueError('Physical exclusion evidence refers to another Town15 map')
        exclusions=evidence['roads']
        lane_exclusions=evidence.get('lane_intervals',[])
        obstructions=evidence.get('obstructions',[])
        vehicle_clearance=evidence.get('vehicle_clearance_intervals',[])
        width_limits=evidence.get('width_limited_intervals',[])
        early_contacts=evidence.get('near_barrier_intervals',[])
        for item in evidence.get('verified_vehicle_offsets',[]):
            key=tuple(item['lane'])
            offset=item['offset_m']
            if not {(station,offset) for station in item['stations_m']}<=settled_offsets(item,evidence_root,fingerprint):
                raise ValueError(f'Van could not be placed at the verified offset on {key}')
            fitted_lanes[key]=offset
        for item in evidence.get('survey_offset_profiles',[]):
            profile_road,_,profile_lane=item['lane']
            if not {tuple(station) for station in item['stations_and_offsets_m']}<=settled_offsets(item,evidence_root,fingerprint):
                raise ValueError(f'Survey offset profile is missing vehicle clearance evidence on {(profile_road,profile_lane)}')
            if 'kinematic_evidence' in item:
                file=evidence_root/item['kinematic_evidence']
                result=json.loads(file.read_text())
                clearance=json.loads(file.with_name(result['source']).read_text())
                if result['map_sha256']!=fingerprint or clearance['map_sha256']!=fingerprint or result['lane']!=item['lane']:
                    raise ValueError('Survey path references a different Town15 lane')
                accepted={(station['s_m'],placement['offset_m'],placement['yaw_offset_deg'])
                          for block in clearance['blocks'] if block['control_seen'] and block['lane']==item['lane']
                          for station in block['target_samples'] for placement in station['vehicle_fit']
                          if placement['outcome']=='spawn_accepted'}
                order=sorted((p['s_m'],p['offset_m'],p['yaw_offset_deg']) for p in result['path'])
                if not set(order)<=accepted or len(order)<10:
                    raise ValueError('Survey path lacks a verified sequence of vehicle poses')
                item={**item,'kinematic_path':order,'reference_rear_offset_m':result['rear_reference_offset_m']}
            survey_profiles[profile_road,profile_lane]=item
        if any(not (evidence_root/item['surface_probes']).is_file()
               for item in (*exclusions,*lane_exclusions,*obstructions,*vehicle_clearance,*width_limits)):
            raise ValueError('Missing physical exclusion probe evidence')
        for item in exclusions:
            probe=json.loads((evidence_root/item['surface_probes']).read_text())
            if probe['map_sha256']!=fingerprint or not probe['samples']:
                raise ValueError('Road surface probe does not verify this Town15 map')
    excluded_roads={item['road_id'] for item in exclusions}
    _,declared=reachable_lanes(index,args.missions,all_spawns=True,spawn_lanes=spawn_lanes)
    _,reached=reachable_lanes(index,args.missions,all_spawns=True,spawn_lanes=spawn_lanes,excluded_roads=excluded_roads)
    network={lane:points for lane,points in index.positions.items() if lane in reached}
    excluded_intervals=defaultdict(list)
    surveyed_levels={}
    for item in lane_exclusions:
        key=item['road_id'],item['section_id'],item['lane_id']
        source_name=item['surface_probes']
        if source_name not in surveyed_levels:
            probe=json.loads((evidence_root/source_name).read_text())
            if probe['map_sha256']!=fingerprint:
                raise ValueError('A lane surface probe refers to another Town15 map')
            surveyed_levels[source_name]={(sample['road'],sample['section'],sample['lane'],sample['s_m']):sample['cross_section']
                                           for sample in probe['samples']}
        low,high=item['s_m']
        for s in network.get(key,()):
            if low<=s<=high:
                layers=surveyed_levels[source_name].get((*key,round(float(s),2)))
                if layers is None or any(abs(z)<=2. for ray in layers for _,z in ray['surfaces']):
                    raise ValueError(f'Lane surface exclusion lacks corroboration at {key}, {s:.2f} m')
        excluded_intervals[key].append((low,high))
    description=ElementTree.fromstring(map_xml)
    closed_connectors=set()
    for item in obstructions:
        evidence=json.loads((evidence_root/item['surface_probes']).read_text())
        if evidence['map_sha256']!=fingerprint:
            raise ValueError('Vehicle clearance uses a different Town15 map')
        verify_obstruction(item,evidence,network,description,excluded_roads,spawn_lanes)
        key=item['road_id'],item['section_id'],item['lane_id']
        excluded_intervals[key].append(tuple(item['s_m']))
        closed_connectors.add((key[0],key[2]))
    for item in vehicle_clearance:
        evidence=json.loads((evidence_root/item['surface_probes']).read_text())
        key=item['road_id'],item['section_id'],item['lane_id']
        if evidence['map_sha256']!=fingerprint:
            raise ValueError(f'Body-clearance evidence uses a different Town15 map for {key}')
        measured={station['s_m']:station['vehicle_fit'] for block in evidence['blocks']
                  if block['control_seen'] and tuple(block['lane'])==key for station in block['target_samples']}
        low,high=item['s_m']
        for station in network[key]:
            if low<=station<=high and not any(start<=station<=end for start,end in excluded_intervals[key]):
                placements=measured.get(round(float(station),2),())
                offsets={pose['offset_m'] for pose in placements}
                if (len(offsets)<5 or not {0.,-.25,.25}<=offsets
                        or any(pose['outcome'] not in ('no_surface','spawn_collision') for pose in placements)):
                    raise ValueError(f'Van placements do not confirm the obstruction for {key}, {station:.2f} m')
        excluded_intervals[key].append((low,high))
    for item in width_limits:
        evidence=json.loads((evidence_root/item['surface_probes']).read_text())
        key=item['road_id'],item['section_id'],item['lane_id']
        if (evidence['map_sha256']!=fingerprint
                or sum(lane[:2]==key[:2] and lane[2]*key[2]>0 for lane in network)!=1):
            raise ValueError(f'No verified single-lane width restriction for {key}')
        measured={station['s_m']:station['lane_width_m'] for block in evidence['blocks']
                  if block['control_seen'] and tuple(block['lane'])==key for station in block['target_samples']}
        low,high=item['s_m']
        for station in network[key]:
            if not low<=station<=high:
                continue
            waypoint=index.waypoint_at_sample(key,station)
            if (waypoint is None or waypoint.lane_width>=item['vehicle_width_m']
                    or measured.get(round(float(station),2),math.inf)>=item['vehicle_width_m']):
                raise ValueError(f'Lane width restriction is unsupported for {key}, {station:.2f} m')
        excluded_intervals[key].append((low,high))
    for item in early_contacts:
        key=item['road_id'],item['section_id'],item['lane_id']
        if (key[0],key[2]) not in closed_connectors or item['s_m']!=[item['station_m'],item['station_m']]:
            raise ValueError('An early contact exclusion needs a single station beside a confirmed blocked connector')
        verify_early_contacts(item,index,args.capture,fingerprint)
        excluded_intervals[key].append(tuple(item['s_m']))
    excluded_points={(lane,i) for lane,intervals in excluded_intervals.items() if lane in network
                     for i,s in enumerate(network[lane]) if any(low<=s<=high for low,high in intervals)}
    declared_links=junction_links(description,{lane:index.positions[lane] for lane in declared})
    links=junction_links(description,network,excluded_exits=excluded_roads)
    closed_turns=sorted(move for move in links if move[2:] in closed_connectors)
    for move in closed_turns:
        del links[move]
    aliases=short_entry_aliases(road,links,network)
    planner=GlobalRoutePlanner(road,2.)
    default_osm=args.map.with_name('Town15-navigation.osm')
    navigation_osm=args.navigation_osm or (default_osm if default_osm.is_file() else None)
    protected=protected_route_geometry(road,planner,split,args.closed_loop,navigation_osm)
    native_references=archived_references(index,links,aliases,protected,evidence_root,fingerprint)
    all_seen,all_moves=defaultdict(set),set()
    geometric_turns=set()
    details={}
    expert,expert_moves=None,None
    for name,directory in (('raw_training',args.capture/'train'),('historical',args.collection/'train'),
                           ('map_validation',args.collection/'validation'),('map_holdout',args.collection/'test'),
                           ('expert_train',args.capture/'expert/train'),('expert_survey',args.capture/'expert/survey')):
        frames,moves,seen=inspect(directory,index,fingerprint,links,aliases=aliases,native_references=native_references,
                                 geometric_turns=geometric_turns)
        merge(all_seen,seen)
        all_moves.update(moves)
        details[name]={'frames':frames,'lane_points':sum((lane,i) not in excluded_points for lane in network for i in seen[lane]),
                       'complete_turns':len(moves),'junctions':len({links[move] for move in moves})}
        if name=='expert_train':
            expert,expert_moves=seen,moves
    for split_name in ('train','survey'):
        frames,moves,seen=inspect(args.capture/'expert'/split_name,index,fingerprint,links,collision_free_prefixes=True,
                                 aliases=aliases,native_references=native_references,geometric_turns=geometric_turns)
        merge(all_seen,seen)
        all_moves.update(moves)
        details['driven_prefix_'+split_name]={'frames':frames,
                                              'lane_points':sum((lane,i) not in excluded_points for lane in network for i in seen[lane]),
                                              'complete_turns':len(moves),'junctions':len({links[move] for move in moves})}
    ticks,moves,seen=inspect(args.capture/'expert/survey',index,fingerprint,links,collision_free_prefixes=True,
                           aliases=aliases,native_references=native_references,geometric_turns=geometric_turns,
                           dynamics_only=True)
    merge(all_seen,seen)
    all_moves.update(moves)
    details['survey_dynamics_without_aligned_images']={
        'physics_ticks':ticks,'lane_points':sum((lane,i) not in excluded_points for lane in network for i in seen[lane]),
        'complete_turns':len(moves),'junctions':len({links[move] for move in moves})}
    legacy=[]
    for filename in args.seed_plan:
        plan=json.loads(filename.read_text())
        if plan['map_sha256']!=fingerprint:
            raise ValueError(f'Plan {filename} belongs to another map')
        legacy.extend(plan.get('sites',plan.get('new_sites',[])))
    seen_ids={path.parent.name.removeprefix('expert-') for path in (args.capture/'expert').glob('*/expert-*/manifest.json')}
    failures=Counter()
    stationary_stops=Counter()
    if args.rejections.is_file():
        for line in args.rejections.read_text().splitlines():
            attempt=json.loads(line)
            site=attempt['site']
            error=attempt['error']
            if native_references.get(site,{}).get('short_survey') and error=='Expected the Town15 sparse GNSS pilot route with four anchors':
                continue
            failures[site]+=1
            if 'stalled=True' in error and error.endswith('collision events=0'):
                stationary_stops[site]+=1
    seen_ids.update(site for site,count in failures.items()
                    if count>=2 and (count>=3 or stationary_stops[site]!=count))
    offset_failures=Counter()
    for identifier,count in failures.items():
        failed=native_references.get(identifier,{})
        for move in failed.get('planned_turns',()):
            offset_failures[(tuple(move),failed.get('target_offset_m',0.))]+=count
    reserved=[]
    for filename in args.reserve_plan:
        plan=json.loads(filename.read_text())
        if plan['map_sha256']!=fingerprint:
            raise ValueError(f'Reserved plan {filename} is for another map')
        reserved.extend(plan['sites'])
    focus_physical=details['expert_train']['frames']>=100_000
    # Near completion a second approach to the same gap is useful if a different
    # route is already scheduled. Exact route IDs still remain exclusive.
    pending=[] if focus_physical else [site for site in reserved if site['id'] not in seen_ids and not failures[site['id']]]
    seen_ids.update(site['id'] for site in reserved)
    sites=plan_batch(index,network,links,protected,all_seen,all_moves,expert,expert_moves,legacy,seen_ids,
                     args.batch_routes,reserved=pending,aliases=aliases,excluded_roads=excluded_roads,
                     excluded_points=excluded_points,excluded_intervals=excluded_intervals,spawns=spawns,
                     focus_physical=focus_physical,offset_failures=offset_failures,fitted_lanes=fitted_lanes,
                     survey_profiles=survey_profiles)
    for site in sites:
        if failures[site['id']]:
            site['slow_retry'] = True
    missing=gaps(all_seen,network,excluded_points)
    missing_turns=set(links)-all_moves
    roads={lane[0] for lane in network}
    covered_roads={lane[0] for lane in network if any((lane,i) not in excluded_points for i in all_seen[lane])}
    incomplete_roads={lane[0] for lane,_ in missing}
    report={'map_sha256':fingerprint,'splits':details,'sample_spacing_m':index.resolution,
            'simulator_spawn_points':len(spawns),'available_spawn_lane_sections':len(spawn_lanes & reached),
            'declared_reachable_road_ids':len({lane[0] for lane in declared}),
            'declared_reachable_lane_points':sum(len(index.positions[lane]) for lane in declared),
            'declared_reachable_turns':len(declared_links),'physically_unavailable_roads':exclusions,
            'physically_unavailable_lane_intervals':[*lane_exclusions,*obstructions,*vehicle_clearance,*width_limits,*early_contacts],
            'physically_unavailable_turns':[list(move) for move in closed_turns],
            'excluded_lane_sample_points':len(excluded_points),
            'roads_unreachable_after_physical_exclusions':sorted({lane[0] for lane in declared}-roads-excluded_roads),
            'reachable_road_ids':len(roads),'observed_road_ids':len(covered_roads),
            'unobserved_road_ids':sorted(roads-covered_roads),
            'fully_sampled_road_ids':len(roads-incomplete_roads),'reachable_lane_points':sum(map(len,network.values()))-len(excluded_points),
            'covered_lane_points':sum(map(len,network.values()))-len(excluded_points)-len(missing),
            'reachable_turns':len(links),'covered_turns':len(all_moves),'reachable_junctions':len(set(links.values())),
            'covered_junctions':len({links[turn] for turn in all_moves}),
            'uncovered_junction_ids':sorted(set(links.values())-{links[turn] for turn in all_moves}),
            'turns_with_geometry_confirmation':len(geometric_turns),
            'short_entry_alias_count':len(aliases),
            'short_entry_aliases':[{'sampled':list(sampled),'declared':list(declared)} for sampled,declared in sorted(aliases.items())],
            'complete_coverage':not (missing or missing_turns),'missing_turns':[list(turn) for turn in sorted(missing_turns)],
            'roads_with_uncovered_lane_points':sorted(incomplete_roads),
            'planned_routes':len(sites),'protected_survey_routes':sum(site['split']=='survey' for site in sites)}
    if missing:
        missed_sections=defaultdict(list)
        for lane,number in sorted(missing):
            missed_sections['/'.join(map(str,lane))].append(float(network[lane][number]))
        report['uncovered_lane_distances_m']=dict(missed_sections)
    with args.output.open('x') as output:
        json.dump({'map_sha256':fingerprint,'sites':sites},output,separators=(',',':'),allow_nan=False)
    with args.report.open('x') as output:
        json.dump(report,output,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k not in (
        'missing_turns','roads_with_uncovered_lane_points','uncovered_lane_distances_m','short_entry_aliases')}),flush=True)


if __name__=='__main__':
    main()
