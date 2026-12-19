"""Static SD road display and per-state vehicle marker. Never writes model inputs."""
from pathlib import Path
from xml.etree import ElementTree
import sys
import numpy as np
from sd_local_map import metric
from metis_v2 import relative
from train_metis_head_b import OUT,read,digest
from metis_head_fusion import read_map
from prepare_metis_horizon import WEB
import evaluate_metis_v2 as storage


def export_roads(dest):
    path=Path('/maps/Town15-navigation.osm')
    doc=ElementTree.parse(path)
    nodes={n.get('id'):np.rint(metric(float(n.get('lat')),float(n.get('lon')))*100).astype(int).tolist()
           for n in doc.iter('node')}
    ways=[]
    for way in doc.iter('way'):
        tags={t.get('k'):t.get('v') for t in way.iter('tag')}
        pts=[nodes[t.get('ref')] for t in way.iter('nd')]
        assert len(pts)>=2 and tags.get('highway')
        # Use the original node order, including every directed connection.
        # A connector only encodes an adjacency, not a measured lane geometry.
        ways.append(dict(id=int(way.get('id')),link=tags.get('optimus:connector')=='yes',p=pts))
    assert len(ways)==len(doc.findall('way')) and len({w['id'] for w in ways})==len(ways)
    result=dict(ways=ways,source=path.name,sha=digest(path),links=sum(w['link'] for w in ways))
    storage.WEB=dest
    storage.dump_clip('sd-town15',result)
    print(path.name,len(ways)-result['links'],'roads',result['links'],'directed links')


def anchor_fix(pose):
    lat,lon,compass=pose[1:4]
    if not np.isfinite([lat,lon,compass]).all():
        return None
    return np.array([*metric(lat,lon),compass-np.pi/2])


def advance(fix,motion):
    if fix is None:
        return None
    dx,dy,da=motion
    c,s=np.cos(fix[2]),np.sin(fix[2])
    return fix+np.array([dx*c-dy*s,dx*s+dy*c,da])


def encode(position):
    if position is None:
        return None
    return [*np.rint(position[:2]*100).astype(int).tolist(),round(float(position[2]),7)]


def world_pose(poses,anchor,j):
    assert anchor<=j
    return encode(advance(anchor_fix(poses[anchor]),relative(poses[anchor],poses[j])))


def integrate(old,motion,dt,fix):
    """Viewer-only causal complementary filter. Never smooth moving vehicle coordinates directly."""
    if old is None or not 0.<dt<=.35 or abs(motion[2])>.6 or np.linalg.norm(motion[:2])>4.:
        return fix
    predicted=advance(old,motion)
    if fix is None:
        return predicted
    residual=fix-predicted
    # Bound the influence of a noisy absolute position, including the first sample after blackout.
    predicted[:2]+=(1.-np.exp(-dt/1.5))*residual[:2]*min(1.,1.5/max(1.e-8,np.linalg.norm(residual[:2])))
    # Recorded compass is already smooth. Filtering the yaw introduces lag in turns.
    predicted[2]=fix[2]
    return predicted


def filter_path(poses,cut=-1,end=None,initial=None):
    """A positive cut skips twenty GNSS/compass samples. No rejoin to the intact stream."""
    start=0 if cut<0 else cut
    if start:
        assert start>0 and initial is not None
    track=[None]*start
    old=initial
    for j in range(start,len(poses) if end is None else end):
        hidden=cut>=0 and j<cut+20
        dx=relative(poses[j-1],poses[j]) if j else np.zeros(3)
        dt=poses[j,0]-poses[j-1,0] if j else 0.
        if hidden:
            old=advance(old,dx)
        else:
            old=integrate(old,dx,dt,anchor_fix(poses[j]))
        track.append(old)
    return track


def display_states(poses,counts):
    auto=filter_path(poses)
    tracks={}
    for cut,j,anchor in counts:
        assert anchor<=j
        if j>anchor:
            stable=advance(auto[anchor],relative(poses[anchor],poses[j]))
        elif cut<0:
            stable=auto[j]
        else:
            assert cut>0 and j>=cut+20
            if cut not in tracks:
                tracks[cut]=filter_path(poses,cut,min(cut+36,len(poses)),auto[cut-1])
            stable=tracks[cut][j]
        key='auto' if cut==-1 else 'sweep' if cut==0 else str(cut)
        yield j,key,dict(raw=world_pose(poses,anchor,j),stable=encode(stable))


def motion_errors(poses,rows):
    """Frame-step disagreement with odometry only, not global positioning accuracy."""
    for j in range(1,len(rows)):
        if not 0.<poses[j,0]-poses[j-1,0]<=.35:
            continue
        step=relative(poses[j-1],poses[j])
        result=[rows[j]['frame']]
        for key in ('raw','stable'):
            prev,now=[rows[t]['auto'][key] for t in (j-1,j)]
            if prev is None or now is None:
                break
            prediction=advance(np.array(prev)/[100,100,1],step)
            delta=np.array(now)/[100,100,1]-prediction
            result.extend([round(float(np.linalg.norm(delta[:2])),5),
                           round(float(abs(np.degrees(np.arctan2(np.sin(delta[2]),np.cos(delta[2]))))),6)])
        if len(result)==5:
            yield result


def restore_sensor_positions(poses,rows,index):
    """The old 5k inference packet deliberately stores zeros in its GNSS/compass fields."""
    import json
    from prepare_metis_native import inventory
    entry=next(e for e in inventory() if e['name']=='old' and e['index']==index)
    samples=Path(entry['folder'])/'samples.jsonl'
    assert digest(samples)==entry['sha']
    sensors={}
    with samples.open() as f:
        for line in f:
            r=json.loads(line)
            assert abs(r['capture_times_s']['gnss']-r['sim_time_s'])<.003
            assert abs(r['capture_times_s']['imu']-r['sim_time_s'])<.003
            sensors[r['frame']]=[r['gnss']['latitude'],r['gnss']['longitude'],r['imu']['compass_rad']]
    assert entry['original']==[r[0] for r in rows]
    poses[:,1:4]=[sensors[r[0]] for r in rows]


def export_marker(dest,tag):
    prefix,n=tag.split('-')
    subset={'path':'held','expert':'fresh','old':'old'}[prefix]
    with np.load(OUT/'predictions'/(tag+'.npz')) as rec:
        poses=rec['pose']
    # Only the experiment timing is needed. Record no reference map or future path.
    rows=read(dest/(tag+'-returns.json'))
    out=[dict(frame=row[0]) for row in rows]
    assert len(poses)==len(out)
    if prefix=='old':
        restore_sensor_positions(poses,rows,int(n))
    assert np.isfinite(poses).all() and np.all(abs(poses[:,1]-41.5)<.05)
    counts=read_map(subset,int(n))['counts']
    for (j,key,value),(_,_,anchor) in zip(display_states(poses,counts),counts,strict=True):
        if prefix=='old':
            from export_metis_horizon_layers import prior
            value['sd']=prior(poses,anchor,j)
        out[j][key]=value
    storage.WEB=dest
    storage.dump_clip(tag+'-aligned',out)
    return list(motion_errors(poses,out))


def audit(dest):
    metrics=read(dest/'metrics.json')
    combined=[]
    for group in ('held','fresh','old'):
        errors={}
        for c in metrics[group]['clips']:
            tag=c['name']
            errors[tag]=export_marker(dest,tag)
        combined.extend(r[1:] for rows in errors.values() for r in rows)
        if 'path-1094' in errors:
            path=errors['path-1094']
            print('path-1094',len(path),np.percentile(np.array(path)[:,1:],[50,95],axis=0))
            print('example', [r for r in path if 39406<=r[0]<=39410])
        storage.dump_clip('alignment-'+group,errors)
    print('All transitions',len(combined),np.percentile(np.array(combined),[50,95,100],axis=0))


if __name__=='__main__':
    name=sys.argv[1]
    assert name in ('trial','full','long')
    dest=WEB/name
    export_roads(dest)
    audit(dest)
