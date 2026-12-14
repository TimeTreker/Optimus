"""Export a CARLA scene reference and the road-level graph used by navigation."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from campus_route import connect, locate
from sparse_nav import distance_xy


def lane_key(wp):
    return wp.road_id, wp.section_id, wp.lane_id


def road_key(lane):
    road, section, lane_id = lane
    return road, section, 1 if lane_id > 0 else -1


def collect_lanes(wmap):
    lanes = defaultdict(dict)
    connections = set()
    for wp in wmap.generate_waypoints(4):
        lanes[lane_key(wp)][round(wp.s, 3)] = wp
    for first, following in wmap.get_topology():
        a, b = lane_key(first), lane_key(following)
        lanes[a][round(first.s, 3)] = first
        lanes[b][round(following.s, 3)] = following
        if a != b:
            connections.add((a, b))
    geometry = {}
    for lane, samples in sorted(lanes.items()):
        entries = [samples[s] for s in sorted(samples, reverse=lane[2] > 0)]
        points = []
        for wp in entries:
            geo = wmap.transform_to_geolocation(wp.transform.location)
            points.append((round(geo.latitude, 9), round(geo.longitude, 9)))
        geometry[lane] = (entries[0].is_junction, points)
    return geometry, connections


def add_way(root, references, attributes):
    way = ET.SubElement(root, 'way', id=str(len(root) + 1), version='1')
    for node in references:
        ET.SubElement(way, 'nd', ref=str(node))
    for key, value in {'highway': 'unclassified', 'oneway': 'yes', **attributes}.items():
        ET.SubElement(way, 'tag', k=key, v=value)


def osm_document(lanes, connections):
    representatives = {}
    for lane in sorted(lanes, key=lambda lane: (-len(lanes[lane][1]), abs(lane[2]), lane)):
        representatives.setdefault(road_key(lane), lane)
    root = ET.Element('osm', version='0.6', generator='Optimus CARLA SD map exporter', upload='never')
    first_last = {}
    road_ways = []
    for road, lane in sorted(representatives.items()):
        junction, points = lanes[lane]
        references = []
        for latitude, longitude in points:
            index = len(root) + 1
            ET.SubElement(root, 'node', id=str(index), version='1', lat=str(latitude), lon=str(longitude))
            references.append(index)
        first_last[road] = references[0], references[-1]
        if len(references) >= 2:
            road_ways.append((references, {'carla:road_id': str(road[0]), 'junction': 'yes' if junction else 'no'}))
    for references, attributes in road_ways:
        add_way(root, references, attributes)
    links = {(road_key(a), road_key(b)) for a, b in connections if road_key(a) != road_key(b)}
    for a, b in sorted(links):
        add_way(root, (first_last[a][1], first_last[b][0]), {'optimus:connector': 'yes'})
    return root


def scene_network(lanes, connections, center):
    visible = {lane for lane, (_, points) in lanes.items()
               if min(distance_xy(*center, *point) for point in points) <= 165}
    roads = [{'road': str(lane[0]), 'junction': junction, 'connector': False, 'points': points}
             for lane, (junction, points) in lanes.items() if lane in visible and len(points) > 1]
    for a, b in sorted(connections):
        if a in visible and b in visible:
            roads.append({'road': str(a[0]), 'junction': lanes[a][0] or lanes[b][0], 'connector': True,
                          'points': [lanes[a][1][-1], lanes[b][1][0]]})
    return {'format': 'OpenDRIVE 1.4', 'roads': roads}


def scenario_document(center):
    root = ET.Element('OpenSCENARIO')
    ET.SubElement(root, 'FileHeader', revMajor='1', revMinor='2', author='Optimus',
                  date=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  description='Town15 delivery road-network inspection scene')
    ET.SubElement(root, 'CatalogLocations')
    network = ET.SubElement(root, 'RoadNetwork')
    ET.SubElement(network, 'LogicFile', filepath='Town15.xodr')
    area = ET.SubElement(network, 'UsedArea')
    for offset in (-165, 165):
        position = ET.SubElement(area, 'Position')
        ET.SubElement(position, 'WorldPosition', x=f'{center.x + offset:.3f}', y=f'{-center.y + offset:.3f}', z='0')
    ET.SubElement(root, 'Entities')
    storyboard = ET.SubElement(root, 'Storyboard')
    ET.SubElement(ET.SubElement(storyboard, 'Init'), 'Actions')
    ET.SubElement(storyboard, 'StopTrigger')
    return root


def write(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def xml_bytes(root):
    ET.indent(root, space='  ')
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    route = json.loads(args.route.read_text())
    _, world = connect()
    wmap = world.get_map()
    start, end = (locate(wmap, route['anchors'][index]) for index in (0, -1))
    center = (start + end) * 0.5
    geo = wmap.transform_to_geolocation(center)
    lanes, connections = collect_lanes(wmap)
    osm = osm_document(lanes, connections)
    view = scene_network(lanes, connections, (geo.latitude, geo.longitude))
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / 'Town15.xodr', wmap.to_opendrive().encode())
    write(args.output / 'Town15-delivery-area.xosc', xml_bytes(scenario_document(center)))
    write(args.output / 'scene-network.json', json.dumps(view, separators=(',', ':')).encode())
    write(args.output / 'Town15-navigation.osm', xml_bytes(osm))
    print(f"Exported {len(osm.findall('way'))} directed OSM ways and {len(view['roads'])} scene traces")


if __name__ == '__main__':
    main()
