"""Build the two sensor grids from exactly the same recorded frames, once per clip."""
from pathlib import Path
from hashlib import sha256
import json
import multiprocessing as mp
import sys
import time
import cv2
import numpy as np
import torch
from train_metis_head_b import groups, source, read, digest, atomic_json, OUT, SIX, PARENT, V3
from prepare_fusion5k import ARCH, RIG
from metis_head_fusion import read_map, ROOT as GRAPH
from native_raster import Raster, gather, sampling, context, SIZES, CAMERAS
from metis_map_v7 import features
from metis_map_v4 import axes
import train_metis_v7 as v7

ROOT=Path('/native')
WEB=ROOT/'viewer'
CACHE=ROOT/'shards'
FIT=('scale','expert')
PILOT={'scale':4,'expert':2,'dev':2,'held':2,'fresh':1,'old':1}


def status(key,s,**kw):
    print(s,flush=True)
    atomic_json(WEB/(key+'.json'),dict(text=s,updated=time.time(),**kw))


def inventory():
    routes=read(ARCH/'inventory.json')['routes']
    parts=groups()
    parts['old']=[dict(index=i,begin=100*i,end=100*i+100) for i in range(50)]
    ids=read(Path('/run5/samples.json'))
    byname={r['route']:r for r in routes}
    jobs=[]
    for name,entries in parts.items():
        for j,e in enumerate(entries):
            row=dict(e,name=name,tag=f"{name}-{e['index']}",pilot=j<PILOT[name])
            if name in ('expert','fresh'):
                row.update(folder='/experts/'+e['route'])
            else:
                if name=='old':
                    clip=ids[e['begin']:e['end']]
                    route=byname[clip[0]['route']]
                    assert all(v['route']==route['route'] for v in clip)
                    row.update(original=[v['frame'] for v in clip])
                else:
                    route=routes[e['index']]
                    assert route['route']==e['route']
                row.update(folder=route['directory'],sha=route['samples_sha256'])
            jobs.append(row)
    return jobs


def recorded(e):
    folder=Path(e['folder'])
    rig=read(folder/'manifest.json')['calibration']
    for k in (*CAMERAS,'lidar'):
        assert rig[k]['mount']==RIG[k]['mount'],(folder,k)
        if k!='lidar':
            for key in ('image_size_x','image_size_y','fov'):
                assert float(rig[k]['attributes'][key])==float(RIG[k]['attributes'][key])
    raw=(folder/'samples.jsonl').read_bytes()
    assert sha256(raw).hexdigest()==e['sha']
    rows=[json.loads(v) for v in raw.splitlines()]
    if 'original' in e:
        lookup={r['frame']:r for r in rows}
        rows=[lookup[f] for f in e['original']]
    names=e['name']
    if names in FIT:
        key=slice(e['begin'],e['end'])
        poses=positions[names][key]
    else:
        tag={'held':'path','dev':'path','fresh':'expert','old':'old'}[names]+'-'+str(e['index'])
        with np.load(OUT/'predictions'/(tag+'.npz')) as record:
            key,poses=record['ids'],record['pose']
    assert len(rows)==e['end']-e['begin']==len(poses)
    assert np.array_equal(table[names][0][key],[r['frame'] for r in rows])
    base=table[names][1][key]
    return rows,poses,base


def inputs(folder,rows,pose,base,data,example):
    plan=sampling(data,pose)
    ctx=context(np.asarray(base),plan)
    # Decode sensors in file order within each clip on the spinning data disk.
    images=np.empty((len(rows),4,270,480,3),'u1')
    for i,k in enumerate(CAMERAS):
        for j,r in enumerate(rows):
            images[j,i]=cv2.imread(str(folder/r['files'][k]),cv2.IMREAD_COLOR)
    grids={n:np.empty((len(rows),n,n,6),'u1') for n in SIZES}
    for j,r in enumerate(rows):
        cloud=np.load(folder/r['files']['lidar'],allow_pickle=False)
        for n in SIZES:
            grids[n][j]=lifts[n](images[j],cloud)
    if example:
        j=len(rows)//2
        for n,g in grids.items():
            a=g[j]
            rgb=np.repeat(a[:,:,:1],3,2)
            rgb[a[:,:,3]>0]=[237,211,39]
            rgb[a[:,:,4]>0]=[35,136,251]
            assert cv2.imwrite(str(WEB/f'grid-{n}.png'),rgb[::-1])
        assert cv2.imwrite(str(WEB/'raw.jpg'),images[j,0])
        assert (grids[256][j,::2,::2]!=grids[128][j]).mean()>.01
    return dict(context=ctx,**{f'grid{n}':gather(g,plan,n) for n,g in grids.items()})


def process(e):
    tag=e['tag']
    path=CACHE/(tag+'.npz')
    if path.is_file():
        with np.load(path) as prior:
            assert prior['hash'].item()==e['sha']
            return prior['sizes'].tolist()
    rows,pose,base=recorded(e)
    name=e['name']
    data=read_map(name,e['index'])
    assert (data['counts'][:,0]==-1).sum()==len(rows)
    arrays=inputs(Path(e['folder']),rows,pose,base,data,tag==first)
    x,p,r,w=features(data,pose)
    arrays.update(x=x.astype('f2'),pair=p,r=r.astype('f2'),w=w,hash=e['sha'])
    if name in FIT:
        # Only now open training targets. No evaluation labels in sensor shards.
        target=np.load(GRAPH/(tag+'-targets.npy'))
        local=target[:,:24].reshape(-1,12,2)@axes(data['q'])
        hidden=(data['counts'][:,0]==0).repeat(np.diff(data['offsets']))
        y=np.column_stack([local.reshape(len(x),24),target[:,24:],w,hidden]).astype('f4')
        arrays.update(y=y,z=v7.edge_labels(data,p,e['begin'],name))
    assert np.isfinite(x).all() and np.isfinite(r).all() and np.isfinite(arrays['context']).all()
    sizes=[len(rows),len(x),len(p)]
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,sizes=sizes,**arrays)
    tmp.replace(path)
    return sizes


def build(stage):
    global positions,table,lifts,first
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert read(GRAPH/'info.json')['upstream']==digest(SIX/'guard'/'policy.json')
    assert read(GRAPH/'info.json')['audit']==digest(OUT/'audit.json')
    assert digest(V3/'expert-poses.npy')==read(V3/'expanded.json')['info']['pose']
    jobs=inventory()
    first=jobs[0]['tag']
    if stage=='pilot':
        jobs=[e for e in jobs if e['pilot'] and e['name'] in FIT]
    elif stage=='preview':
        jobs=[e for e in jobs if e['pilot'] and e['name'] not in FIT]
    elif stage=='sample':
        jobs=[e for e in jobs if e['name'] not in FIT]
    else:
        assert stage=='prepare' and read(ROOT/'pilot-ok.json')['sizes']==list(SIZES)
        jobs=[e for e in jobs if e['name'] in FIT]
    CACHE.mkdir(exist_ok=True)
    lifts={n:Raster(RIG,n) for n in SIZES}
    positions={'scale':np.load(PARENT/'poses.npy',mmap_mode='r'),
               'expert':np.load(V3/'expert-poses.npy',mmap_mode='r')}
    table={k:tuple(source(k)(n) for n in ('frame','bev')) for k in set(e['name'] for e in jobs)}
    v7.labels={k:tuple(source(k)(n) for n in ('lane_count','lane_geometry','lane_links')) for k in FIT}
    start=time.monotonic()
    total=sum(e['end']-e['begin'] for e in jobs)
    count=np.zeros(3,'i8')
    desc={'pilot':'小样本训练','preview':'小样本回放','prepare':'全量训练','sample':'全量回放'}[stage]
    def announce(i):
        status(stage,f'{desc} · 原生双网格　{int(count[0]):,} / {total:,} 帧　{i} / {len(jobs)} 段',
               frames=int(count[0]),total=total,clips=i,seconds=round(time.monotonic()-start,1))
    announce(0)
    with mp.get_context('fork').Pool(min(8,len(jobs))) as pool:
        for j,item in enumerate(pool.imap_unordered(process,jobs),1):
            count+=item
            if j<=10 or j%5==0 or j==len(jobs):
                announce(j)
    assert count[0]==total
    if stage=='prepare':
        assert count[:2].tolist()==[444877,3955219]
    atomic_json(ROOT/(stage+'.json'),dict(tags=[e['tag'] for e in jobs],counts=count.tolist(),
                source=digest(GRAPH/'info.json'),sizes=list(SIZES)))


if __name__=='__main__':
    build(sys.argv[1])
