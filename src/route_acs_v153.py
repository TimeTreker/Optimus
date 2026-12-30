"""Local road intent, in the read-time vehicle axes. Only Routing keeps the trip."""
from pathlib import Path
import json
import math
import numpy as np

OFFSET = np.arange(-4, 61, 2, dtype=float)
OUT = Path('/out53')


def road_packet(sd, row, terminal, latency=.075):
    # Translation cancels when subtracting the foot of the road on the same
    # section. Advance the foot by the along-road velocity for the read time.
    bearing = row['imu']['compass_rad']
    angle = bearing + row['imu']['gyro_radps'][2] * latency
    xx, yy = np.array(sd.points).T
    arc = np.asarray(sd.distances)
    def point(d):
        return np.stack([np.interp(d, arc, xx), np.interp(d, arc, yy)], axis=-1)
    def unit(d):
        v = point(d+.75)-point(d-.75)
        return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-6)
    def vehicle(a):
        s,c = math.sin(angle), math.cos(angle)
        return a @ np.array([[s,-c],[c,s]])
    ds = row['vehicle']['speed_mps']*latency * vehicle(unit(sd.distance))[0]
    at = np.clip(sd.distance + ds, 0., arc[-1])
    raw = at + OFFSET
    keep = (raw>=0)&(raw<=arc[-1])
    d = np.clip(raw,0,arc[-1])
    # Include the end once, even between knots. No flags for a distant end.
    if at < arc[-1] <= at+60:
        keep[np.searchsorted(raw,arc[-1])] = True
    z = np.zeros((len(d),9),np.float32)
    z[:,:2] = vehicle(point(d)-point(at))/40.
    z[:,2:4] = vehicle(unit(d))
    z[:,4] = (d-at)/40.
    for lo,hi,command in sd.turns:
        if command in ('left','right') and lo<=at+60 and hi>=at-4:
            idx = (d>=lo)&(d<=hi)
            if not idx.any():
                idx[np.argmin(np.abs(d-lo))] = True
            z[idx,5+int(command=='right')] = 1.
    if terminal and arc[-1]<=at+60:
        z[d==arc[-1],7] = 1.
    z[:,8] = keep
    z[~keep] = 0
    assert keep[2] and np.isfinite(z).all()
    return z


def atomic(file, obj):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(file)


def mission_plan(network, route):
    # Keep the original routing contract for sparse trips. For dense survey
    # missions a greedy snap to the wrong carriageway can cause a long detour.
    # Minimise network length + anchor distance over the whole ordered mission.
    if route.get('anchors') and all(a['command']=='follow' for a in route['anchors']):
        candidates=[network.nearby_nodes(a) for a in route['anchors']]
        paths={k:([k],[0]) for k in candidates[0]}
        costs=candidates[0]
        for targets in candidates[1:]:
            new, next_cost={}, {}
            for k, penalty in targets.items():
                try:
                    leg=network.shortest_leg(costs,{k:0.})
                except ValueError:
                    continue
                path,ix=paths[leg[0]]
                length=sum(min(w for n,w in network.graph[a] if n==b) for a,b in zip(leg,leg[1:]))
                next_cost[k]=costs[leg[0]]+length+penalty
                new[k]=(path+leg[1:],ix+[len(path)+len(leg)-2])
            paths,costs=new,next_cost
        if not paths:
            raise ValueError('no connected road path for survey mission')
        path,ix=paths[min(costs,key=costs.get)]
        sd=dict(points=[network.nodes[k] for k in path],anchor_indices=ix,turns=list(network.turns(path)))
        return dict(route,sd_route=sd)
    return network.plan(route)[0]


def prepare():
    from sparse_nav import SDRouteProgress
    from road_network import load_network
    from acs_native_data import load, read, ROOT, digest
    from town15_intent import mission
    network=load_network('/maps/Town15-navigation.osm')
    manifest=read(ROOT/'manifest.json')
    cache=read(Path('/cache/cache.json'))
    assert manifest['locked']==6 and cache['manifest']==digest((ROOT/'manifest.json').read_bytes())
    tags=set(cache['tags'])
    train=[e for e in manifest['train'] if e['tag'] in tags]
    assert len(train)==28 and sum(e['n'] for e in train)==7073
    assert not {e['sha'] for e in manifest['dev']}&{e['sha'] for e in train}
    arrays={}
    info={'train':[], 'dev':[], 'failed':[]}
    for split,entries in [('train',train),('dev',manifest['dev'])]:
        for e in entries:
            rows,m=load(e)
            route=mission(m)['route']
            try:
                trip=mission_plan(network,route)
                sd=SDRouteProgress(trip['sd_route'])
                if sd.distances[-1]<1:
                    raise ValueError('degenerate road')
            except ValueError as ex:
                info['failed'].append([e['tag'],str(ex)])
                print('unroutable',e['tag'],ex)
                continue
            terminal=trip['anchors'][-1]['command']=='stop'
            packets=[]
            for row in rows:
                pos=row['gnss']
                sd.observe(pos['latitude'],pos['longitude'])
                packets.append(road_packet(sd,row,terminal))
            tag=e['tag']
            key=split+'_'+tag
            arrays[key]=x=np.stack(packets)
            arrays[key+'_frame']=np.array([r['frame'] for r in rows])
            desc=dict(tag=tag,n=len(x),sha=e['sha'],stop=terminal,route=e['route'],
                      length=round(sd.distances[-1],2),advance=round(sd.distance,2),
                      turns=int(x[:,:,5:7].any((1,2)).sum()))
            info[split].append(desc)
            print(split,tag,desc['n'],desc['length'],desc['advance'],desc['turns'],terminal)
    np.savez(OUT/'packets.npz',**arrays)
    atomic(OUT/'routes.json',info)


if __name__=='__main__':
    prepare()
