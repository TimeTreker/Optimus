"""Offline SD buffer diagnostic. Model training and inference never read these outputs."""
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

WIDTHS=(0,2,4,6,8,12)
LAYER={'sidewalk':1,'shoulder':2,'parking':3}
ROOT=Path('/analysis')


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


def main():
    cv2.setNumThreads(1)
    raster=roadside()
    summary=read('/counts.json')['all']
    f,l=np.mgrid[:200,:100].reshape(2,-1)*.4-19.8
    output={w:Counter() for w in WIDTHS}
    pairs=0
    meta={c['tag']:c for c in read('/manifest.json')['dev']}
    for entry in read('/final.json')['clips']:
        tag=entry['tag']
        # Original OpenDRIVE uses raw CARLA coordinates, not the SD metric origin.
        src=Path('/samples/'+tag+'.jsonl').read_bytes()
        assert hashlib.sha256(src).hexdigest()==meta[tag]['sha']
        truth=[]
        for line in src.splitlines():
            sample=json.loads(line)
            p=sample['label_pose']
            truth.append((sample['frame'],*p['xyz_m'][:2],p['yaw_rad']))
        tiles=read('/tiles/'+tag+'.json')
        assert len(truth)==len(tiles)
        for index,((frame,x,y,yaw),(stamp,bits)) in enumerate(zip(truth,tiles,strict=True)):
            assert frame==stamp
            if bits is None:continue
            data=read(f'/g4/{tag}/{index}.json')
            assert data['frame']==frame
            if not data['valid']:continue
            pairs+=1
            t=cv2.imdecode(np.frombuffer(base64.b64decode(data['fixed']),np.uint8),0)[::-1,::-1].ravel()
            core=(t&32)>0
            local=(np.frombuffer(bits.encode(),np.uint8).reshape(8,4)==48)
            background=local.repeat(25,axis=0).repeat(25,axis=1).astype('u1')
            dist=cv2.distanceTransform(background,cv2.DIST_L2,cv2.DIST_MASK_PRECISE).ravel()*.4
            # Reference at frame capture, no interpolation from a later frame.
            c,s=math.cos(yaw),math.sin(yaw)
            col=np.rint((x+1200+c*f+s*l)*10).astype('i4')
            row=np.rint((y+1000+s*f-c*l)*10).astype('i4')
            assert row.min()>=0 and col.min()>=0 and row.max()<20000 and col.max()<24000
            semantic=raster[row,col]
            low=np.array([z['k'] for z in data['cells'] if z.get('raised') and z['h']<.4],dtype=int)
            road=core&((t&4)>0)
            masks=dict(core=core,road=road,edge=core&((t&8)>0),free=core&((t&3)==1),
                       road_occ=road&((t&3)==2),**{k:core&(semantic==v) for k,v in LAYER.items()})
            for width in WIDTHS:
                missed=dist>width+1e-5
                out=output[width]
                for key,region in masks.items():out[key]+=int(np.count_nonzero(region&missed))
                out['low']+=int(np.count_nonzero(missed[low]))
            if pairs==1:total=Counter()
            for key,region in masks.items():total[key]+=int(np.count_nonzero(region))
            total['low']+=len(low)
    assert pairs==summary['paired']
    for key in ('core','road','edge','free','road_occ','low'):
        assert total[key]==summary[key]
        assert output[0][key]==summary[key+'_outside'] and output[2][key]==summary[key+'_wide_outside']
    for k in total:
        assert all(output[a][k]>=output[b][k] for a,b in zip(WIDTHS,WIDTHS[1:]))
    result=dict(pairs=pairs,total=total,outside=output)
    print(result,flush=True)
    (ROOT/'buffer.tmp').write_text(json.dumps(result))
    (ROOT/'buffer.tmp').replace(ROOT/'buffer.json')


if __name__=='__main__':main()
