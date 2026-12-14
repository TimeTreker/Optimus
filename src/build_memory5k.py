"""Generate causal inputs once. Only the frozen independent sensor branch writes into memory."""
import time
import multiprocessing as mp
import numpy as np
from pathlib import Path
from memory5k_inputs import WORK, ROOT, KINDS, N, load_clip, read, atomic_json, Frames,digest,CKPT
from temporal_map_feedback import candidates,D,H
from local_map_memory import MapMemory, LocalMap, costs, match, group, vertices, fuse_lanes
from town15_element_targets import SHAPES

def supervision(entries,ref):
    # Columns: classification, number of supervised vertices, target delta xy pairs.
    y=np.zeros((len(entries),18),'f4')
    targets=group(ref)
    for k,ids in group(entries).items():
        if k=='stop_line':y[ids,0]=-1
        js=targets.get(k,[])
        if not js:continue
        a=np.stack([vertices(entries[j]) for j in ids])
        b=np.stack([vertices(ref[j]) for j in js])
        dist,perms=costs(a,b,entries[ids[0]]['geometry']=='Polygon')
        # Small tie-breaker favors direct evidence. Never inject true centers as candidates.
        penalty=np.array([.025*('age' in entries[i]) for i in ids])
        for i,j in match(dist+penalty[:,None],1.):
            n=len(a[i])
            if k!='stop_line':y[ids[i],0]=float(dist[i,j]<=.65)
            y[ids[i],1]=n
            y[ids[i],2:2+2*n]=(b[j][perms[i,j]]-a[i]).ravel()
    return y

def start_worker():
    global data,meta,steps,features,scores
    data=Frames('cpu')
    meta=read(WORK/'observations.json')
    steps,features,scores=(np.load(WORK/(k+'.npy'),mmap_mode='r') for k in ('steps','features','scores'))

def causal_frames(clip):
    memory=MapMemory(meta['cuts'])
    for j,(direct,graph) in enumerate(load_clip(clip)):
        i=clip*100+j
        step=steps[i]
        prior=memory.read(step)
        if j==0:assert not prior.elements and not prior.lanes and step[0]==0
        entries,n,x,p=candidates(direct,prior,features[i],scores[i],meta['order'])
        corrected=memory.update(prior,direct,graph)
        assert all(0<v['age'] and v['last_seen']<prior.time_s for v in prior.elements)
        yield i,direct,graph,prior,corrected,entries,n,x,p

def build_clip(clip):
    chunks=[];starts=[0];counts=[];total=0
    for i,direct,graph,prior,corrected,entries,n,x,p in causal_frames(clip):
        ref,_=data.references(i)
        y1=supervision(entries,ref)
        y0=np.zeros_like(y1)
        y0[:n]=supervision(entries[:n],ref)
        y0[n:,0]=-1
        flag=(np.arange(len(x))<n).astype('f4')
        chunks.append(np.column_stack((x,y1,y0,flag)))
        starts.append(starts[-1]+len(x))
        counts.append(n)
        total+=len(prior.elements)
    assert len(chunks)==100
    a=np.concatenate(chunks)
    assert np.isfinite(a).all() and a.shape[1]==D+H+37
    np.savez(WORK/f'train-{clip:02d}.npz',a=a,starts=starts,counts=counts)
    return clip,len(a),total,int((a[:,D+H]>0).sum()),int((a[:,D+H+18]>0).sum())

def build():
    meta=read(WORK/'observations.json')
    assert meta['manifest']==digest(ROOT/'samples.json') and meta['checkpoint']==digest(CKPT)
    begin=time.monotonic()
    records=[]
    with mp.get_context('fork').Pool(10,initializer=start_worker) as pool:
        for result in pool.imap_unordered(build_clip,range(50)):
            records.append(result)
            if len(records)%5==0:print(len(records),result,round(time.monotonic()-begin,1),flush=True)
    total=np.array(records).sum(0)[1:].tolist()
    print('candidates, prior, positives on, positives off',total,flush=True)
    atomic_json(WORK/'ready.json',dict(meta=meta,records=sorted(records),totals=total))
