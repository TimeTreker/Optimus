"""Build a review-only road-level SD map from the unmodified CARLA Town15 OpenDRIVE.

NDS-inspired layer separation. This JSON is not an NDS encoding. No routing, labels,
trajectory inputs, training data or learned outputs are used to construct this map.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from export_road_context import RoadContext
from opendrive_features import ReferenceLine
from sd_local_map import metric

SOURCE = Path('/maps/Town15.xodr')
NAME = 'Town15-sd-review.json'
DIGEST = '4e0b0a75124548a64aefdf831d4940eb82718f229408ef49a839db2c9951a342'
FACTORS = {'mph': 1.609344, 'km/h': 1., 'm/s': 3.6}


def position(ctx, xyz):
    lon, lat, _ = ctx.geographic(xyz)
    return np.round(metric(lat, lon), 2).tolist()


def speeds(road, lane, lo, hi):
    # s always increases with the reference line. Positive travel lanes run in reverse.
    data = []
    for kind in road.findall('type'):
        node = kind.find('speed')
        if node is not None:
            data.append((float(kind.get('s')), 0, node))
    for node in lane.findall('speed'):
        data.append((lo + float(node.get('sOffset')), 1, node))
    bands = []
    for s in sorted({lo, *(x for x, _, _ in data if lo < x < hi)}):
        rows = [item for item in data if item[0] <= s]
        start, override, item = max(rows, key=lambda v: (v[1], v[0]))
        unit = item.get('unit', 'm/s')
        value = float(item.get('max'))
        bands.append(dict(s=s, value=value, unit=unit, kph=round(value*FACTORS[unit], 2),
                          source='lane' if override else 'road', sourceS=start))
    return bands


def groups(ctx, roads):
    result, index = [], {}
    for rid, road in sorted(roads.items()):
        sections = road.findall('lanes/laneSection')
        stops = [float(e.get('s')) for e in sections[1:]] + [float(road.get('length'))]
        for i, (section, end) in enumerate(zip(sections, stops)):
            begin = float(section.get('s'))
            driving = {int(l.get('id')): l for l in section.findall('.//lane[@type="driving"]')}
            for reverse in (False, True):
                ids = sorted((lid for lid in driving if (lid > 0) == reverse), key=abs)
                if not ids:
                    continue
                keys = [(rid, i, lid) for lid in ids]
                for key in keys:
                    assert key in ctx.lanes and key not in index
                    index[key] = len(result)
                # Outer edges are used only to compute the carriageway axis, then discarded.
                # Semantic count is based on the declared driving lanes, even where tapering.
                s = np.linspace(begin, end, max(2, 1+math.ceil((end-begin)/2)))
                if reverse:
                    s = s[::-1]
                def sample(k, edge):
                    return np.stack([np.interp(s, ctx.lane_positions[k], a) for a in edge.T], axis=1)
                left = sample(keys[0], ctx.lanes[keys[0]].left)
                right = sample(keys[-1], ctx.lanes[keys[-1]].right)
                path = [position(ctx, v) for v in (left+right)/2]
                limits = {str(lid): speeds(road, driving[lid], begin, end) for lid in ids}
                result.append(dict(id=len(result), road=rid, section=i, reverse=reverse,
                                   s0=begin, s1=end, junction=ctx.junctions[rid], count=len(ids),
                                   lanes=ids, speeds=limits, p=path))
    assert set(index) == set(ctx.lanes)
    return result, index


def fixtures(ctx, roads):
    points, markers = [], []
    definitions = {v['id']: v for v in ctx.signals}
    refs = defaultdict(list)
    for rid, road in roads.items():
        ref = ReferenceLine(road)
        for n in road.findall('signals/*'):
            turn = n.find('userData/vectorSignal')
            for span in n.findall('validity'):
                a, b = sorted(int(span.get(k)) for k in ('fromLane', 'toLane'))
                if a == b == 0:
                    continue
                refs[n.get('id')].append(dict(road=rid, lanes=[x for x in range(a,b+1) if x],
                     turn=turn.get('turnRelation') if turn is not None else None,
                     kind=n.tag, orientation=n.get('orientation'), s=float(n.get('s'))))
        for n in road.findall('objects/object'):
            name = n.get('name', '')
            if not name.startswith(('Speed_', 'Stencil_SpeedLimit_')):
                continue
            anchor, _ = ref.at(float(n.get('s')), float(n.get('t')), float(n.get('zOffset', 0)))
            markers.append(dict(id=n.get('id'), road=rid, name=name, unit=None,
                                s=float(n.get('s')), orientation=n.get('orientation'),
                                p=position(ctx, anchor*[1,-1,1])))
    for uid, v in definitions.items():
        kind = {'205':'yield', '206':'stop'}.get(v['source_type'], v['kind'])
        points.append(dict(id=uid, road=v['road_id'], kind=kind, name=v['source_name'],
                           type=v['source_type'], state=None, p=position(ctx,v['world']), refs=refs[uid]))
    return points, markers


def turn_type(angle):
    if abs(angle) >= 150:
        return 'UTurn'
    if abs(angle) < 32:
        return 'Straight'
    return 'Right' if angle > 0 else 'Left'


def movements(doc, roads, index, points, ctx):
    exits, skipped = [], Counter()
    controls = defaultdict(list)
    for item in points:
        for row in item['refs']:
            for lid in row['lanes']:
                controls[row['road'],lid].append((item['id'],row['turn']))
    for j in doc.findall('junction'):
        for c in j.findall('connection'):
            incoming, via = (int(c.get(k)) for k in ('incomingRoad','connectingRoad'))
            path = roads[via]
            forward = c.get('contactPoint') == 'start'
            ids = list(range(len(path.findall('lanes/laneSection'))))
            if not forward:
                ids.reverse()
            before, after = ('predecessor', 'successor') if forward else ('successor','predecessor')
            src, dst = (path.find('link/'+k) for k in (before, after))
            assert incoming == int(src.get('elementId')) and ctx.junctions[via] == int(j.get('id'))
            outgoing = int(dst.get('elementId'))
            def end_section(rid, link):
                return 0 if link.get('contactPoint') == 'start' else len(roads[rid].findall('lanes/laneSection'))-1
            i, k = end_section(incoming, src), end_section(outgoing, dst)
            for row in c.findall('laneLink'):
                a, b = int(row.get('from')), int(row.get('to'))
                if (incoming,i,a) not in index:
                    lane = roads[incoming].findall('lanes/laneSection')[i].find(f'.//lane[@id="{a}"]')
                    skipped[lane.get('type')] += 1
                    continue
                assert forward == (b < 0) and (a < 0) == (src.get('contactPoint') == 'end')
                pieces, binds, headings = [], set(), []
                lid = b
                for section in ids:
                    key = (via, section, lid)
                    pieces.append([index[key],lid])
                    binds.update(controls[via, lid])
                    for wp in ctx.lane_endpoints[key][::1 if forward else -1]:
                        headings.append(wp.transform.rotation.yaw)
                    lane = path.findall('lanes/laneSection')[section].find(f'.//lane[@id="{lid}"]')
                    lid = int(lane.find('link/'+after).get('id'))
                assert (lid < 0) == (dst.get('contactPoint') == 'start')
                angle = round((headings[-1]-headings[0]+180)%360-180, 1)
                tagged = {t for _,t in binds if t}
                direction = next(iter(tagged)) if len(tagged)==1 else turn_type(angle)
                exits.append(dict(junction=int(j.get('id')), connection=c.get('id'),
                             src=index[incoming,i,a], lane=a, via=pieces,
                             dst=index[outgoing,k,lid], outLane=lid,
                             turn=direction, headingChange=angle, controls=sorted({u for u,_ in binds}),
                             evidence='turnRelation' if len(tagged)==1 else 'angle'))
    return exits, dict(skipped)

def restrictions(ways, turns):
    # An absent laneLink means "no connection modeled for this lane", not a legal ban.
    all_exits, by_lane = defaultdict(set), defaultdict(set)
    for t in turns:
        target = (t['turn'], t['dst'])
        all_exits[t['src']].add(target)
        by_lane[t['src'], t['lane']].add(target)
    gaps = []
    for src, exits in sorted(all_exits.items()):
        for lid in ways[src]['lanes']:
            for name, dest in sorted(exits - by_lane[src,lid]):
                gaps.append(dict(src=src, lane=lid, turn=name, dst=dest,
                                 evidence='other-lane-only', legal=None))
    return dict(explicit=[], unlinked=gaps)


def build(path):
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    if sha != DIGEST:
        raise ValueError('Unexpected source. Re-audit the sign vocabulary and turn restrictions for a different map.')
    ctx = RoadContext(blob.decode())
    doc = ET.fromstring(blob)
    roads = {int(r.get('id')): r for r in doc.findall('road')}
    ways, index = groups(ctx, roads)
    points, markers = fixtures(ctx, roads)
    turns, excluded = movements(doc, roads, index, points, ctx)
    rules = restrictions(ways, turns)
    # Preserve ordinary direction-to-direction continuity, separately from the laneLink table.
    links = set()
    for (rid, i, lid), u in index.items():
        road = roads[rid]
        sections = road.findall('lanes/laneSection')
        after = 'successor' if lid < 0 else 'predecessor'
        lane = sections[i].find(f'.//lane[@id="{lid}"]')
        link = lane.find('link/'+after)
        if link is None:
            continue
        j = i + (1 if lid<0 else -1)
        target = rid
        if not 0 <= j < len(sections):
            endpoint = road.find('link/'+after)
            if endpoint is None or endpoint.get('elementType') != 'road':
                continue
            target = int(endpoint.get('elementId'))
            j = 0 if endpoint.get('contactPoint')=='start' else len(roads[target].findall('lanes/laneSection'))-1
        v = index.get((target, j, int(link.get('id'))))
        if v is not None:
            links.add((u,v))
    for t in turns:
        chain = [t['src'], *(a for a,_ in t['via']), t['dst']]
        links.update(zip(chain,chain[1:]))
    counts = dict(roads=len(roads), groups=len(ways), lanes=len(index), junctions=len(doc.findall('junction')),
                  approaches=len({e['src'] for e in turns}), turns=len(turns), excluded=excluded,
                  turnEvidence=dict(Counter(t['evidence'] for t in turns)),
                  unlinked=len(rules['unlinked']), explicit=0, markers=len(markers),
                  signals=dict(Counter(x['kind'] for x in points)))
    return dict(schema='Optimus.SD.review/1', source=path.name, sha256=sha,
                crs='metres east,south of 2.1E 41.5N, metric() in sd_local_map.py',
                use='review only', counts=counts, groups=ways, links=sorted(links),
                turns=turns, restrictions=rules, controls=points, speedObjects=markers)


def validate(data):
    g = data['groups']
    counts = data['counts']
    assert len(g)==754 and sum(v['count'] for v in g)==917
    assert len(data['turns'])==393 and sum(counts['excluded'].values())==489
    assert counts['signals']['traffic_light']==25 and len(data['controls'])==118
    assert len({item['id'] for item in data['controls']})==118
    assert len(data['speedObjects'])==137 and all(v['unit'] is None for v in data['speedObjects'])
    assert len(data['links'])==len(set(map(tuple,data['links'])))
    assert all(0<=a<len(g) and 0<=b<len(g) for a,b in data['links'])
    for v in g:
        assert len(v['p']) >= 2 and v['s1']>v['s0'] and v['count']==len(v['lanes'])
        for num in v['lanes']:
            bands = v['speeds'][str(num)]
            assert bands[0]['s']==v['s0'] and bands[-1]['s']<v['s1']
            assert all(b['value'] in (35,40,55) and b['unit']=='mph' and
                       abs(b['kph']-b['value']*1.609344)<.006 for b in bands)
    for t in data['turns']:
        assert t['lane'] in g[t['src']]['lanes'] and t['outLane'] in g[t['dst']]['lanes']
        assert all(lid in g[u]['lanes'] and g[u]['junction']==t['junction'] for u,lid in t['via'])
        assert t['turn'] in {'Left','Right','Straight','UTurn'}
    assert data['restrictions']==restrictions(g,data['turns'])
    for x in data['restrictions']['unlinked']:
        assert x['legal'] is None
        assert not any((t['src'],t['lane'],t['dst'],t['turn'])==(x['src'],x['lane'],x['dst'],x['turn'])
                       for t in data['turns'])
    assert not data['restrictions']['explicit']
    print(json.dumps(counts), flush=True)


if __name__=='__main__':
    out = Path('/sd')/NAME
    if sys.argv[1]=='sdcheck':
        saved = json.loads(out.read_bytes())
        validate(saved)
        assert saved == json.loads(json.dumps(build(SOURCE),allow_nan=False))
        print('Readback and source reconstruction match')
    else:
        result = build(SOURCE)
        validate(result)
        buf = json.dumps(result, allow_nan=False, separators=(',',':')).encode()
        with out.open('xb') as fp:
            fp.write(buf)
        print(out, len(buf), hashlib.sha256(buf).hexdigest())
