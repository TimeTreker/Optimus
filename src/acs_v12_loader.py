"""Optional CPU producer processes. No CUDA context or optimizer in the workers."""
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time
import traceback
import io
import json
import hashlib
import numpy as np
import torch
import cv2
import train_acs_v12 as training
from acs_v12_labels import Stream
from acs_native_data import ROOT,read,save,digest

QUALIFIED=ROOT/'web'/'loader.json'


def generate(tasks,queue):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    clip=None
    while True:
        job=tasks.get()
        if job is None:
            return
        k,e,epoch,a,b=job
        try:
            if clip is None or clip.e['sha']!=e['sha']:
                clip=Stream(e,epoch)
            item=clip.window(a,b,True)
            meta=SimpleNamespace(e=e,hold=clip.hold,resets=clip.resets)
            # Avoid hundreds of shared-memory handle conversions in the
            # CUDA submission thread. One immutable serialized batch per job.
            payload=io.BytesIO()
            torch.save((meta,item),payload)
            buf=torch.frombuffer(payload.getbuffer(),dtype=torch.uint8).clone()
            queue.put((k,a,b,buf,None))
        except Exception:
            queue.put((k,a,b,None,traceback.format_exc()))
            return


def windows(jobs,epoch,slot,offset):
    for k in range(slot,len(jobs)):
        e=jobs[k]
        a=offset if k==slot else 0
        gaps=[]
        if e['gaps']:
            with np.load(ROOT/'ego'/(e['sha']+'.npz'),allow_pickle=False) as z:
                gaps=(np.where(np.diff(z['times'])>350000)[0]+1).tolist()
        while a<e['n']:
            b=min([a+training.WINDOW,e['n']]+[j for j in gaps if j>a])
            yield k,e,epoch,a,b
            a=b


def parallel(jobs,epoch,slot,offset,cuda,workers=2):
    ctx=torch.multiprocessing.get_context('spawn')
    processes=[]
    pending=deque()
    queues=[(ctx.Queue(),ctx.Queue(3)) for _ in range(workers)]
    it=iter(windows(jobs,epoch,slot,offset))
    def submit(index):
        item=next(it,None)
        if item is not None:
            queues[index][0].put(item)
            pending.append((index,item))
    try:
        for q,r in queues:
            p=ctx.Process(target=generate,args=(q,r),daemon=True)
            p.start()
            processes.append(p)
        for i in range(workers*3):
            submit(i%workers)
        while pending:
            start=time.monotonic()
            i,job=pending.popleft()
            k,a,b,buf,error=queues[i][1].get(timeout=180)
            if error:
                raise RuntimeError(error)
            assert (k,a,b)==(job[0],job[3],job[4])
            submit(i)
            # Only this job's child processes produce this in-memory stream.
            meta,batch=torch.load(io.BytesIO(memoryview(buf.numpy())),map_location='cpu',weights_only=False)
            del buf
            if cuda:
                raw,aux,y,valid,labels=batch
                batch=raw,aux,y,valid,{key:v.pin_memory() for key,v in labels.items()}
            yield k,meta,a,b,batch,time.monotonic()-start
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=4)
        for q,r in queues:
            for stream in (q,r):
                stream.cancel_join_thread()
                stream.close()


def stamp(data):
    h=hashlib.sha256()
    def walk(x):
        if isinstance(x,torch.Tensor):
            h.update(str((x.shape,x.dtype,x.stride())).encode())
            h.update(x.numpy().tobytes())
        elif isinstance(x,(tuple,list)):
            for v in x:
                walk(v)
        elif isinstance(x,dict):
            for k,v in x.items():
                walk(k)
                walk(v)
        else:
            h.update(repr(x).encode())
    walk(data)
    return h.hexdigest()


def benchmark():
    manifest,_=training.config()
    jobs=[next(e for e in manifest['train'] if e['tag']==name) for name in ('scale-0','expert-312')]
    # Use a real resume offset and cross a route boundary.
    offsets=jobs[0]['n']-50
    stats=[]
    control=[]
    for n in (0,2,3):
        it=parallel(jobs,1,0,offsets,False,n) if n else training.prefetch(jobs,1,0,offsets,False)
        seen=[]
        waits=[]
        frames=0
        for j in range(17):
            k,meta,a,b,data,lag=next(it)
            seen.append((k,a,b,meta.hold,stamp(data)))
            if j>=3:
                waits.append(lag)
                frames+=b-a
        it.close()
        if not control:
            control=seen
        assert control==seen
        stats.append(dict(workers=n,same=True,frames=frames,fetch_wait=sum(waits),average=sum(waits)/len(waits)))
        print(stats[-1])
    save(QUALIFIED,dict(samples=len(seen),sha=digest(Path(__file__).read_bytes()),stats=stats,
                         manifest=digest((ROOT/'manifest.json').read_bytes())))


if __name__=='__main__':
    if sys.argv[1]=='test':
        benchmark()
    else:
        spec=read(QUALIFIED)
        assert spec['sha']==digest(Path(__file__).read_bytes())
        assert spec['manifest']==digest((ROOT/'manifest.json').read_bytes())
        n=int(sys.argv[1])
        assert n in (2,3) and any(r['workers']==n and r['same'] for r in spec['stats'])
        print('verified input workers',n)
        training.prefetch=lambda *args: parallel(*args,workers=n)
        training.train('cuda')
