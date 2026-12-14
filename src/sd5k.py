"""Run the Town15 paired experiment from the existing, fixed manifest."""
import sys,json,gzip,time
from pathlib import Path
import multiprocessing as mp
from collections import Counter
import numpy as np
import torch
from memory5k_inputs import WORK,ROOT,CKPT,read,load_clip,digest,atomic_json
from sd_local_map import NavigationRoads,RoadGuard,LocalMap,road_features,advance
from temporal_map_feedback import D,H
from sd_temporal_bev import RoadResidual

SD=Path('/sd')
OSM=Path('/maps/Town15-navigation.osm')
VARIANTS=('both','only','m1','m3','m5','stale','broken','noise','other')
def init():
    global nav,samples,evidence
    torch.set_num_threads(1)
    nav=NavigationRoads(OSM)
    samples=read(ROOT/'samples.json')
    evidence=np.load(SD/'evidence.npy',mmap_mode='r')

def poses(c):
    rows=samples[c*100:(c+1)*100]
    assert len({r['folder'] for r in rows})==1
    with open(Path(rows[0]['folder'])/'samples.jsonl') as f:
        records={r['frame']:(r['gnss']['latitude'],r['gnss']['longitude'],r['imu']['compass_rad'])
                 for r in map(json.loads,f)}
    return [records[r['frame']] for r in rows]

def corrupt(roads,mode,c):
    if not roads:return roads
    if mode=='broken':
        # Reverse existing travel directions and replace links by disconnected ones.
        return [dict(v,points=v['points'][::-1],successors=[roads[(i+2)%len(roads)]['id']])
                for i,v in enumerate(roads)]
    # A stale source has lost a nearby road and introduced a spurious side branch.
    keep=[r for r in roads if (r['id']+c)%4!=0]
    if len(keep)==len(roads):keep=keep[1:]
    if not keep:return []
    a=min(keep,key=lambda r:np.linalg.norm(r['points'][1]))
    p=np.array(a['points'])
    e=p[1]-p[0];v=np.array([-e[1],e[0]])/max(1,np.linalg.norm(e))*14.
    uid=-1-a['id']
    return [dict(r,successors=r['successors']+[uid]) if r is a else r for r in keep]+[
         dict(id=uid,points=[p[1].tolist(),(p[1]+v).tolist()],junction=True,successors=[])]

def build_clip(c):
    raw=load_clip(c)
    with np.load(WORK/f'train-{c:02d}.npz') as f:
        x=f['a'][:,:D+H];offsets=f['starts']
    samples_local=poses(c)
    rng=np.random.default_rng(9235+c)
    guards={m:RoadGuard() for m in VARIANTS}
    rows=[];logs=[];counts={m:Counter() for m in VARIANTS}
    for j,pose in enumerate(samples_local):
        i=c*100+j
        graph=raw[j][1]
        z=x[offsets[j]:offsets[j+1]]
        prior=LocalMap(time_s=j*.1)
        roads=nav.local(*pose)
        cases=dict(both=roads,only=roads,noise=nav.local(*pose,rng.normal(0,1.6,2)),
                   other=nav.local(*pose,(16.,-13.)),stale=corrupt(roads,'stale',c),
                   broken=corrupt(roads,'broken',c))
        for m in (1,3,5):cases['m'+str(m)]=nav.local(*pose,(m*.6,m*.8))
        view={};values=[]
        for k in VARIANTS:
            local=guards[k].read(LocalMap() if k=='only' else prior,cases[k],evidence[i],graph)
            feats=road_features(local,z)
            assert np.isfinite(feats).all()
            counts[k].update(r['state'] for r in local.roads)
            counts[k]['frames_with_road']+=int(len(local.roads)>0)
            counts[k]['active']+=int((feats[:,0]>0).sum())
            values.append(feats)
            if k in ('both','only','stale','broken','m5'):view[k]=local.roads
        if j==0:assert np.array_equal(values[0],values[1])
        rows.append(np.stack(values,1));logs.append(view)
    np.save(SD/f'roads-{c:02d}.npy',np.concatenate(rows))
    with gzip.open(SD/f'map-{c:02d}.gz','wt',compresslevel=1) as f:json.dump(logs,f,separators=(',',':'),allow_nan=False)
    return counts

def build():
    start=time.monotonic()
    meta=read(SD/'cache.json')
    assert meta['meta']==read(WORK/'observations.json') and meta['sha']==digest(SD/'evidence.npy')
    assert digest(ROOT/'samples.json')==meta['meta']['manifest'] and digest(CKPT)==meta['meta']['checkpoint']
    counts={k:Counter() for k in VARIANTS}
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for j,count in enumerate(pool.imap_unordered(build_clip,range(50))):
            for k in VARIANTS:counts[k].update(count[k])
            if j%10==9:print(j+1,round(time.monotonic()-start,1),counts['both'],flush=True)
    assert counts['both']['frames_with_road']>4500
    atomic_json(SD/'ready.json',dict(counts=counts,meta=meta,osm=digest(OSM),history_sha=digest(WORK/'feedback.pt')))

def checks():
    record=(0,0,False)
    for verdict in [1,1,1,0,-1,-1,-1,0,1,1,1]:
        record,status,trust=advance(record,verdict)
        print(verdict,record,status,trust)
        if verdict<0:assert trust==0
    assert status=='confirmed'
    from sd_local_map import WIDTH
    base=torch.rand(40,17);head=RoadResidual()
    assert torch.equal(head(torch.rand(40,D+H),base,torch.zeros(40,WIDTH)),base)
    nav=NavigationRoads(OSM)
    assert not nav.local(float('nan'),0.,0.)
    guard=RoadGuard()
    roads=[dict(id=1,points=[[0,0],[8,0]],junction=False,successors=[2]),
           dict(id=2,points=[[21,0],[26,0]],junction=False,successors=[])]
    def observe(t,flag):
        field=np.zeros((5,64,64),'f4')
        field[flag]=1.
        if flag==1:field[4]=1.
        return guard.read(LocalMap(time_s=t),roads,field,dict(lanes=[]))
    assert not observe(0.,1).roads[0]['successors']
    assert observe(.1,1).roads[0]['state']=='confirmed'
    assert observe(.2,2).roads[0]['state']=='occluded'
    for t in [.3,.4,.5]:assert observe(t,3).roads[0]['trust']==0
    rejected=observe(.6,0)
    assert rejected.roads[0]['state']=='invalidated'
    assert not road_features(rejected,np.zeros((2,D+H))).any()
    assert observe(0.,1).roads[0]['state']=='prior'
    assert not guard.read(LocalMap(time_s=.1),[],None,{}).roads and not guard.state
    print('segments',len(nav.p),'confirmation, conflict, reset, missing GNSS, fallback, disconnected links PASS')

if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='test':checks()
    elif stage=='build':build()
    elif stage=='train':
        from train_sd5k import train
        train(int(sys.argv[2]) if len(sys.argv)>2 else 100)
    elif stage=='evaluate':
        from eval_sd5k import evaluate
        evaluate()
