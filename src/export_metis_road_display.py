"""Static road overview for the replay UI. No route search, network or model access."""
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree
import sys
import numpy as np
from export_road_context import RoadContext,physical_lane_segments,lane_key
from prepare_fusion5k import MANIFEST,read,digest
from sd_local_map import metric
from prepare_metis_horizon import WEB
import evaluate_metis_v2 as storage


def to_cm(ctx,points):
    fix=np.array([ctx.geographic(point)[:2] for point in points])
    return np.rint(100*metric(fix[:,1],fix[:,0]).T).astype(int).tolist()


def segments(ctx,coverage):
    """Split a carriageway when its available driving lanes change, preserving gaps."""
    groups=defaultdict(list)
    for idx,(key,lane,start,end) in enumerate(physical_lane_segments(ctx,coverage)):
        road,section,number=key
        original=ctx.lanes[key]
        j=int(np.linalg.norm(original.left-lane.left[0],axis=1).argmin())
        assert np.array_equal(lane.left,original.left[j:j+len(lane.left)])
        s=ctx.lane_positions[key][j:j+len(lane.left)]
        wp0,wp1=ctx.lane_endpoints[key]
        forward=wp0.transform.get_forward_vector()
        motion=(original.left[1]+original.right[1]-original.left[0]-original.right[0])*.5
        reverse=bool(motion@np.array([forward.x,forward.y,forward.z])<0)
        if reverse:
            start,end=end,start
        groups[road,section,reverse].append(dict(idx=idx,key=key,s=s,lane=lane,start=start,end=end,
                                                tail=wp0 if reverse else wp1))
    return groups


def ribbons(items,reverse):
    edges=sorted(set(e['s'][i] for e in items for i in (0,-1)))
    if reverse:
        edges.reverse()
    for a,b in zip(edges,edges[1:]):
        active=[e for e in items if e['s'][0]<=min(a,b) and e['s'][-1]>=max(a,b)]
        if not active:
            continue
        grid=np.unique(np.concatenate([e['s'] for e in active]))
        grid=grid[(grid>=min(a,b))&(grid<=max(a,b))]
        if reverse:
            grid=grid[::-1]
        parts=[]
        for e in sorted(active,key=lambda e:abs(e['key'][2])):
            def sample(points):
                return np.column_stack([np.interp(grid,e['s'],col) for col in points.T])
            left,right=sample(e['lane'].left),sample(e['lane'].right)
            if parts and np.max(np.linalg.norm(parts[-1][-1][2]-left,axis=1))<.25:
                parts[-1].append((e,left,right))
            else:
                parts.append([(e,left,right)])
        yield from parts


def export_opendrive(xodr,ctx):
    """Lossless export. Preserve source curves, georeference, elevations and full junction definitions."""
    dst=WEB/'maps'
    dst.mkdir(exist_ok=True)
    content=xodr.read_bytes()
    tmp=dst/'Town15.tmp'
    tmp.write_bytes(content)
    assert digest(tmp)==ctx.map_sha256
    doc=ElementTree.parse(tmp)
    assert doc.getroot().tag=='OpenDRIVE'
    driving=doc.findall('.//lane[@type="driving"]')
    assert len(driving)==len(ctx.lanes)
    info=dict(sha256=ctx.map_sha256,roads=len(doc.findall('road')),junctions=len(doc.findall('junction')),
              laneSections=len(doc.findall('.//laneSection')),driving=len(driving),
              widths=len(doc.findall('.//width')),markings=len(doc.findall('.//roadMark')),
              connections=len(doc.findall('.//laneLink')),signals=len(doc.findall('.//signal')))
    tmp.replace(dst/'Town15.xodr')
    storage.WEB=dst
    storage.dump_clip('manifest',info)
    print(info)
    return info


def paint(ctx,entry,side,edge):
    key=entry['key']
    geometry=ctx.lanes[key]
    base=geometry.left if side==0 else geometry.right
    start=np.linalg.norm(base-edge[0],axis=1).argmin()
    end=np.linalg.norm(base-edge[-1],axis=1).argmin()
    step=1 if end>=start else -1
    style=geometry.markings[side]
    # Exact per-interval style runs, in travel order.
    indices=list(range(start,end+step,step))
    assert len(indices)==len(edge) and np.allclose(base[indices],edge)
    runs=[]
    for j,k in enumerate(indices[:-1]):
        kind=style[k]
        if kind is None:
            continue
        if runs and runs[-1][1]==j and runs[-1][2:]==list(kind):
            runs[-1][1]=j+1
        else:
            runs.append([j,j+1,*kind])
    return runs


def build():
    xodr=Path('/maps/Town15.xodr')
    coverage_path=Path('/prior/20261205T115901Z/coverage-37-report.json')
    coverage=read(coverage_path)
    ctx=RoadContext(xodr.read_text())
    assert ctx.map_sha256==coverage['map_sha256']==MANIFEST['map_sha256']
    metadata=export_opendrive(xodr,ctx)
    # Include all authored geometry. Coverage exclusions are labelled, never used to create shortcuts.
    groups=segments(ctx,{})
    restricted={v['road_id'] for v in coverage['physically_unavailable_roads']}
    intervals=defaultdict(list)
    for item in coverage['physically_unavailable_lane_intervals']:
        intervals[item['road_id'],item['section_id'],item['lane_id']].append(item['s_m'])
    ways=[]
    pieces=defaultdict(list)
    tail={}
    head={}
    guide={}
    for (road,section,rev),items in sorted(groups.items()):
        for part in ribbons(items,rev):
            wid=len(ways)
            ribbon=[]
            left=part[0][1]
            right=part[-1][2]
            center=(left+right)*.5
            width=np.rint(100*np.linalg.norm(left-right,axis=1)).astype(int)
            assert np.isfinite(center).all() and (width>=0).all()
            for e,l,r in part:
                k=e['key']
                xy=to_cm(ctx,(l+r)*.5)
                left_cm,right_cm=to_cm(ctx,l),to_cm(ctx,r)
                assert len(xy)==len(left_cm)==len(right_cm)
                real_width=np.rint(100*np.linalg.norm(l-r,axis=1)).astype(int)
                mask=np.full(len(l),road in restricted,bool)
                for lo,hi in intervals[k]:
                    pos=e['s'][::-1] if rev else e['s']
                    mask|=(pos>=lo)&(pos<=hi)
                ribbon.append(dict(id=k[2],p=xy,left=left_cm,right=right_cm,width=real_width.tolist(),
                                   paint=[paint(ctx,e,0,l),paint(ctx,e,1,r)],
                                   excluded=np.flatnonzero(mask).tolist()))
                pieces[e['idx']].append((wid,k,xy))
            ways.append(dict(id=wid,road=road,section=section,reverse=rev,link=False,
                             count=len(part),width=width.tolist(),p=to_cm(ctx,center),
                             junction=ctx.junctions[road]>=0))
            guide[wid]=ribbon
        for e in items:
            assert pieces[e['idx']]
            if e['start']:
                head[e['key']]=pieces[e['idx']][0]
            if e['end']:
                tail[e['key']]=(pieces[e['idx']][-1],e['tail'])
    connections=defaultdict(list)
    def add(u,v):
        i,k,p=u
        j,t,q=v
        if i!=j:
            connections[i,j].append(dict(lanes=[k[2],t[2]],p=[p[-1],q[0]]))
    for spans in pieces.values():
        for u,v in zip(spans,spans[1:]):
            assert u[2][-1]==v[2][0]
            add(u,v)
    for k,(u,wp) in tail.items():
        direct={lane_key(p) for p in wp.next(.15)}-{k}
        if not direct:
            direct={lane_key(p) for p in wp.next(.5)}-{k}
        for target in sorted((direct|ctx.successors.get(k,set()))-{k}):
            if target in head:
                add(u,head[target])
    total=len(ways)
    for (i,j),turns in sorted(connections.items()):
        assert i<total and j<total and turns
        # Logical edges are distinct from physical centerlines. Do not invent bends between road centers.
        ways.append(dict(id=len(ways),link=True,source=i,target=j,p=[ways[i]['p'][-1],ways[j]['p'][0]]))
        guide[len(ways)-1]=turns
    assert len(guide)==len(ways)
    assert len(pieces)==metadata['driving']
    assert sum(w['count'] for w in ways if not w['link'])==len(pieces)
    for w in ways:
        if w['link']:
            for edge in guide[w['id']]:
                for i,key in enumerate(('source','target')):
                    assert edge['lanes'][i] in {v['id'] for v in guide[w[key]]}
    print('XODR',len(ctx.lanes),'physical pieces',len(pieces),'directional road spans',total,
          'two-lane',sum(w.get('count')==2 for w in ways),'road connections',len(connections),
          'lane connections',sum(map(len,connections.values())))
    return dict(source=xodr.name,sha=ctx.map_sha256,metadata=metadata,coverage=digest(coverage_path),ways=ways,
                links=len(connections),pieces=len(pieces)),guide


def export(dest,book=None):
    roads,lanes=book or build()
    storage.WEB=dest
    storage.dump_clip('sd-sections',roads)
    # Keep offline lane geometry explicitly separate from the SD representation.
    storage.dump_clip('reference-lanes',dict(sha=roads['sha'],lanes=lanes))


if __name__=='__main__':
    book=build()
    for key in sys.argv[1:]:
        assert key in ('trial','full','long')
        export(WEB/key,book)
