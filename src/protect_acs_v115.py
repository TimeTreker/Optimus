"""Offline loss-only local road envelopes. No world coordinates are exported."""
from pathlib import Path
import base64
from collections import Counter
import hashlib
import json
import math
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from opendrive_features import ReferenceLine

LAYER={'sidewalk':1,'shoulder':2,'parking':3,'driving':4,'border':5}
ROOT=Path('/job')
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from acs_v15 import cached
from acs_v12_labels import CELLS,ids,table
from acs_staged import save
from acs_v15_priors import FIELDS
from train_acs_v16_full import digest
import io
import os


def read(path):
    return json.loads(Path(path).read_bytes())


def polynomial(items,x,key):
    if not items:return np.zeros_like(x)
    start=np.array([float(i.get(key)) for i in items])
    terms=np.array([[float(i.get(k)) for k in 'abcd'] for i in items])
    ix=np.searchsorted(start,x,'right')-1
    delta=x-start[ix]
    a,b,c,d=terms[ix].T
    return np.where(ix>=0,a+delta*(b+delta*(c+delta*d)),0.)


def roadside():
    raw=Path('/town.xodr').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==read('/loc.json')['map']
    # Authored lane ribbons only, at 0.1 m resolution, in the simulator's x,y axes.
    # This proxy ignores overpasses and banking. It does not imply sidewalk visibility.
    raster=np.zeros((20000,24000),dtype='u1')
    polys=[]
    for road in ET.fromstring(raw).findall('road'):
        ref=ReferenceLine(road)
        sections=road.findall('lanes/laneSection')
        for n,section in enumerate(sections):
            a=float(section.get('s'))
            b=float(sections[n+1].get('s') if n+1<len(sections) else road.get('length'))
            if b<=a:continue
            s=np.linspace(a,b,math.ceil((b-a)*2)+1)
            vals=[ref.at(t,0) for t in s]
            xy=np.array([point[:2] for point,_ in vals])
            heading=np.array([angle for _,angle in vals])
            left=np.column_stack([-np.sin(heading),np.cos(heading)])
            offset=polynomial(road.findall('lanes/laneOffset'),s,'s')
            for side,sign in [('left',1),('right',-1)]:
                start=offset
                for lane in sorted(section.findall(side+'/lane'),key=lambda x:abs(int(x.get('id')))):
                    assert not lane.findall('border')
                    w=polynomial(lane.findall('width'),s-a,'sOffset').clip(min=0)
                    end=start+sign*w
                    kind=lane.get('type')
                    if kind in LAYER and w.max()>.05:
                        span=np.vstack([xy+left*start[:,None],(xy+left*end[:,None])[::-1]])
                        points=np.rint((span*[1,-1]+[1200,1000])*10).astype('i4')
                        assert points.min()>=0 and (points<[24000,20000]).all()
                        polys.append((LAYER[kind],points))
                    start=end
    for kind,points in sorted(polys,key=lambda x:-x[0]):
        cv2.fillPoly(raster,[points],kind)
    print('Roadside ribbons',Counter(x[0] for x in polys),flush=True)
    return raster


def compute(job):
    e,group=job
    tag=e['tag']
    frames,_,priors=cached(tag,e['sha'])
    raw=(Path(e['folder'])/'samples.jsonl').read_bytes()
    assert digest(raw)==e['sha']
    meta=(ROOT/'ego'/(e['sha']+'.npz')).read_bytes()
    assert digest(meta)==catalog[e['sha']]
    with np.load(io.BytesIO(meta),allow_pickle=False) as z:
        rt=z['transform'][:,0]
        assert np.array_equal(frames,z['frame'])
    expert,ix,scene=ids(e)
    assert np.array_equal(frames,table(expert,'frame')[ix])
    data=np.empty((e['n'],2,20000),dtype='u1')
    count=Counter()
    for i,(sample,p) in enumerate(zip(raw.splitlines(),priors,strict=True)):
        ref=json.loads(sample)
        assert int(ref['frame'])==frames[i]
        # Same offline transform as the current map target. Never read later sensor packets.
        label=ref['label_pose']
        R,T=rt[i,:2],rt[i,2]
        uv=(CELLS-T)@R.T
        x,y=label['xyz_m'][:2]
        yaw=label['yaw_rad']
        c,s=math.cos(yaw),math.sin(yaw)
        col=np.rint((x+1200+c*uv[:,0]-s*uv[:,1])*10).astype('i4')
        row=np.rint((y+1000+s*uv[:,0]+c*uv[:,1])*10).astype('i4')
        assert row.min()>=0 and col.min()>=0 and row.max()<20000 and col.max()<24000
        sem=raster[row,col].copy()
        ij=np.floor((uv+[8,16])/[36/64,32/64]).astype(int)
        core=((ij>=0)&(ij<64)).all(1)
        road=np.zeros(20000,bool)
        road[core]=table(expert,'road')[scene[i]][tuple(ij[core].T)]
        sem[road&(sem==0)]=4
        safe=sem>0
        # Fallback when a service packet is missing, uncertain or outside mapped coverage.
        weight=np.full(20000,100,dtype='u1')
        if p is not None:
            tile=p.road.numpy()[:,FIELDS.index('length')].reshape(8,4)>0
            sigma=math.hypot(*p.sigma[:2])+60*p.sigma[2]
            if tile.any() and sigma<2 and safe.any():
                tiles=tile.repeat(25,0).repeat(25,1)
                # Continuous decay to a floor of 20% only outside both buffers.
                def distance(mask):
                    return cv2.distanceTransform((~mask).reshape(200,100).astype('u1'),
                                                cv2.DIST_L2,cv2.DIST_MASK_PRECISE).ravel()*.4
                gap=np.minimum(distance(safe)-2.,distance(tiles)-1.2)-sigma
                weight=np.rint(100-80*(gap/4).clip(0,1)).astype('u1')
                count['usable']+=1
        assert (weight[safe|road]==100).all() and weight.min()>=20
        count['frames']+=1
        count['discountable']+=int((weight<100).sum())
        count['protected']+=int(safe.sum())
        count['chart']+=int(road.sum())
        for k,v in LAYER.items():count[k]+=int((sem==v).sum())
        data[i,0]=sem
        data[i,1]=weight
    name=ROOT/'protect'/(tag+'.npz')
    with name.with_suffix('.part').open('wb') as stream:
        np.savez_compressed(stream,data=data,frames=frames)
    name.with_suffix('.part').replace(name)
    return tag,dict(group=group,sha=e['sha'],checksum=digest(name.read_bytes()),counts=count)


def main():
    global raster,catalog
    cv2.setNumThreads(1)
    manifest=(ROOT/'manifest.json').read_bytes()
    m=json.loads(manifest)
    groups=read(ROOT/'web/groups-10k.json')
    assert digest(manifest)==groups['manifest'] and groups['locked']==m['locked']==6
    catalog=read(ROOT/'ego.json')
    tags={t:g['id'] for g in groups['groups'][:4] for t in g['tags']}
    jobs=[(e,tags[e['tag']]) for e in m['train'] if e['tag'] in tags]
    assert len(jobs)==len(tags)==163 and set(tags).isdisjoint(e['tag'] for e in m['dev'])
    raster=roadside()
    totals=Counter()
    items={}
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context('fork')) as pool:
        for tag,entry in pool.map(compute,jobs):
            items[tag]=entry
            totals.update(entry['counts'])
            if len(items)%20==0:print(len(items),totals['frames'],flush=True)
    assert totals['frames']==40000 and set(items)==set(tags)
    save(ROOT/'protect/index.json',items)
    save(ROOT/'web/protection.json',dict(totals=totals,clips=len(items),layers=LAYER,
        manifest=groups['manifest'],index=digest((ROOT/'protect/index.json').read_bytes())))
    print('PROTECTED',totals,flush=True)


if __name__=='__main__':main()
