"""Directed road-level routing on Optimus's private OSM XML export."""

from collections import defaultdict
from functools import lru_cache
from heapq import heappop, heappush
from itertools import groupby
import math
import xml.etree.ElementTree as ET

from sparse_nav import distance_xy, offset_xy


def tags(element):
    return {tag.get('k'): tag.get('v') for tag in element.findall('tag')}


class RoadNetwork:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.nodes = {int(node.get('id')): (float(node.get('lat')), float(node.get('lon')))
                      for node in root.findall('node')}
        self.ways = []
        self.graph = defaultdict(list)
        self.road_of = {}
        self.junction_nodes = set()
        for way in root.findall('way'):
            info = tags(way)
            if 'highway' not in info:
                continue
            references = [int(node.get('ref')) for node in way.findall('nd')]
            if len(references) < 2:
                continue
            self.ways.append((info, references))
            if 'carla:road_id' in info:
                self.road_of.update((node, info['carla:road_id']) for node in references)
            if info.get('junction') == 'yes':
                self.junction_nodes.update(references)
            for a, b in zip(references, references[1:]):
                length = max(0.05, distance_xy(*self.nodes[a], *self.nodes[b]))
                self.graph[a].append((b, length))
                if info.get('oneway') != 'yes':
                    self.graph[b].append((a, length))

    def nearby_nodes(self, anchor):
        coordinate = (anchor['latitude'], anchor['longitude'])
        nearby = sorted((distance_xy(*coordinate, *where), node) for node, where in self.nodes.items())
        return {node: distance * 3 for distance, node in nearby[:10] if distance <= 22}

    def shortest_leg(self, sources, targets):
        costs = dict(sources)
        previous = {node: None for node in sources}
        queue = [(cost, node) for node, cost in sources.items()]
        queue.sort()
        best = math.inf
        destination = None
        while queue:
            cost, node = heappop(queue)
            if cost >= best:
                break
            if costs[node] != cost:
                continue
            if node in targets and cost + targets[node] < best:
                best, destination = cost + targets[node], node
            for successor, length in self.graph[node]:
                candidate = cost + length
                if candidate < costs.get(successor, math.inf):
                    costs[successor] = candidate
                    previous[successor] = node
                    heappush(queue, (candidate, successor))
        if destination is None:
            raise ValueError('No directed OSM route between successive mission stops')
        path = []
        while destination is not None:
            path.append(destination)
            destination = previous[destination]
        return list(reversed(path))

    def turns(self, path):
        bearings = []
        for a, b in zip(path, path[1:]):
            east, north = offset_xy(*self.nodes[a], *self.nodes[b])
            bearings.append(math.atan2(east, north) if math.hypot(east, north) >= .5 else None)

        for junction, indices in groupby(range(len(path)), key=lambda index: path[index] in self.junction_nodes):
            if not junction:
                continue
            run = list(indices)
            start, end = run[0], run[-1]
            if not start or end == len(path) - 1:
                continue
            # Within-junction segments avoid jumps between representative lanes on connector edges.
            internal = [bearing for bearing in bearings[start:end] if bearing is not None]
            if len(internal) >= 2:
                inbound, outbound = internal[0], internal[-1]
            else:
                inbound = bearings[start - 2] if start >= 2 else None
                outbound = bearings[end + 1] if end + 1 < len(bearings) else None
                if inbound is None or outbound is None:
                    continue
            change = outbound - inbound
            angle = math.degrees(math.atan2(math.sin(change), math.cos(change)))
            if 35 <= abs(angle) <= 150:
                yield start, end, 'right' if angle > 0 else 'left'

    def plan(self, route):
        anchors = [dict(anchor) for anchor in route['anchors']]
        nearby = [self.nearby_nodes(anchor) for anchor in anchors]
        if not all(nearby):
            raise ValueError('A mission stop does not match the exported road network')
        planned = []
        anchor_indices = [0]
        sources = nearby[0]
        for targets in nearby[1:]:
            leg = self.shortest_leg(sources, targets)
            sources = {leg[-1]: 0}
            planned.extend(leg if not planned else leg[1:])
            anchor_indices.append(len(planned) - 1)
        guidance = {'points': [self.nodes[node] for node in planned],
                    'anchor_indices': anchor_indices, 'turns': list(self.turns(planned))}
        return {**route, 'anchors': anchors, 'sd_route': guidance}, planned

    def display(self, route):
        _, path = self.plan(route)
        points = [self.nodes[node] for node in path]
        center = [sum(axis) / len(points) for axis in zip(*points)]
        roads = []
        for info, references in self.ways:
            geometry = [self.nodes[node] for node in references]
            if min(distance_xy(*center, *point) for point in geometry) > 165:
                continue
            roads.append({'points': geometry, 'junction': info.get('junction') == 'yes',
                          'connector': info.get('optimus:connector') == 'yes', 'road': info.get('carla:road_id')})
        return {'route_id': route['id'], 'format': 'OSM XML 0.6', 'roads': roads, 'planned': points}


@lru_cache(maxsize=2)
def load_network(path):
    return RoadNetwork(path)
