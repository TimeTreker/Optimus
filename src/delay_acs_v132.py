"""Training-only acquisition jitter and loss-side memory targets for V1.31.

No evaluator or model imports this stream. Deployment uses the original readout.
"""
from collections import deque
from contextlib import closing
from functools import lru_cache
from types import SimpleNamespace
from dataclasses import replace
import io
import time
import traceback
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from acs_clock import queue, replay
from acs_native_stream import frames_for, EventInput, Write, move, relative, DEADLINE
from acs_v12_labels import Stream, CELLS
from acs_v110_evidence import current_scan
from acs_v113_loss import verified, supervise
from acs_v17 import attach_packet
from train_acs_native import amp

# Independent of labels, clip names and the baseline transport generator.
CONFIG = dict(augmentation=True, auxiliary=True, probability=.14, lidar_share=.70,
              delay_min_us=75000, delay_max_us=155000, length=3,
              memory_us=600000, decay_us=300000, weight=.16)


def jitter(n, seed, cfg):
    rng = np.random.default_rng([seed, 132])
    lag = np.zeros((n,5),dtype=np.int64)
    i=0
    while i<n:
        if rng.random() >= cfg['probability']:
            i+=1
            continue
        sensor = 4 if rng.random()<cfg['lidar_share'] else int(rng.integers(4))
        length = int(rng.integers(1,cfg['length']+1))
        lag[i:i+length,sensor] = rng.integers(cfg['delay_min_us'],cfg['delay_max_us']+1)
        i+=length
    return lag


def retime(clip,epoch,cfg):
    # Regenerate original clocks with the original seed. A late event must
    # actually be queued, never translated into a dropped/copy-pasted frame.
    e=clip.e
    seed=(int(e['sha'][:8],16)+epoch*10007)&0xffffffff
    original,_,hidden,_=frames_for(e['tag'],clip.times,clip.resets,seed,'async',clip.hold,True)
    assert hidden==clip.hidden and all(a.now==b.live for a,b in zip(original,clip.steps,strict=True))
    lag=jitter(e['n'],seed,cfg)
    # Only previously publishable events can be delayed. Keep capture, rx,
    # original stream masks, and sensor identity fixed.
    events=[replace(a,ready=a.ready+int(lag[a.frame,a.source]))
            for f in original for _,v in f.writes for a in v.events]
    versions,reject=queue(e['tag'],events)
    frames,_=replay(clip.times,versions,clip.resets,lag=DEADLINE)
    assert not reject
    seq=0
    known=set()
    for i,(f,wire) in enumerate(zip(clip.steps,frames,strict=True)):
        if f.reset:
            known.clear()
        assert wire.deadline==f.deadline
        batch=[]
        for ref,v in wire.writes:
            src=clip.steps[ref]
            pose=move(clip.capture[ref],src.ego[0]*12.,src.ego[1],
                      (v.cutoff-clip.times[ref])*1.e-6)
            known.update(a.frame for a in v.events if a.source==4)
            items=tuple(EventInput(a.source,a.frame,a.cap,clip.capture[a.frame],a.frame in known)
                        for a in v.events)
            seq+=1
            batch.append(Write(v.cutoff,seq,v.published,pose,items))
        f.writes=batch
        f.live=wire.now
    return lag


def corrected(state,row):
    # Used for supervision only. The same offline edits are in the base loss.
    a=state.copy()
    for z in row['cells']:
        assert a[z['k']]==z['old']
        a[z['k']]=z['new'] if z.get('raised') or z.get('flat') else 0
    return a


def splat(field, k, val, pose, age, tau):
    x,y,a=pose
    c,s=math.cos(a),math.sin(a)
    xy=(CELLS[k]@np.asarray([[c,s],[-s,c]])+(x,y)+20)/.4-.5
    base=np.floor(xy).astype(np.int32)
    frac=xy-base
    for u,v in ((0,0),(1,0),(0,1),(1,1)):
        i,j=(base+(u,v)).T
        ok=(i>=0)&(i<200)&(j>=0)&(j<100)
        weight=np.prod(1-np.abs(frac-(u,v)),axis=1)*math.exp(-age/tau)
        np.maximum.at(field,(val[ok]-1,i[ok]*100+j[ok]),weight[ok].astype(np.float32))


class DelayStream(Stream):
    def __init__(self,e,epoch,cfg=None):
        assert e['name']!='dev' and epoch==1
        super().__init__(e,epoch)
        self.cfg=dict(CONFIG if cfg is None else cfg)
        self.before=[bool(f.live[4]) for f in self.steps]
        if self.cfg['augmentation']:
            retime(self,epoch,self.cfg)
        self.rows=verified(e['tag'],e['sha'])
        # No flow, trajectory or future occupancy target is consumed by this loss.
        self.supervision.future.fill(-1)
        published={}
        self.past=[]
        for f in self.steps:
            if f.reset:
                published.clear()
            for w in f.writes:
                for a in w.items:
                    assert a.index<=f.index and a.cap<=w.cutoff<=w.published<=f.deadline
                    if a.source==4:
                        published[a.index]=w.published
            published={k:t for k,t in published.items()
                       if f.cap-self.steps[k].cap<=self.cfg['memory_us']}
            self.past.append(tuple(k for k,t in published.items()
                                   if k<f.index and t<=f.deadline and self.rows[k]['valid']))
        self.source=lru_cache(18)(self.reference)

    def reference(self,k):
        state,_p,_c=self.supervision.project(k,k,0)
        state=corrected(state,self.rows[k])
        ids=np.flatnonzero((state==1)|(state==2))
        return ids,state[ids]

    def history(self,start,end,labels):
        # No reference, support mask, late indicator or sample weight is fed
        # to the model. All these tensors travel only in the supervision dict.
        size=(end-start,len(CELLS))
        support=np.zeros(size,np.float32)
        state=np.zeros(size,np.uint8)
        verified_pos=np.zeros(size,np.bool_)
        late=np.zeros(end-start,np.bool_)
        for j,f in enumerate(self.steps[start:end]):
            i=f.index
            late[j]=current_scan(f) is None
            assert late[j]!=bool(f.live[4])
            if not late[j] or not self.rows[i]['valid'] or not self.cfg['auxiliary']:
                continue
            target=corrected(labels['state'][j,0].numpy(),self.rows[i])
            state[j]=target
            for cell in self.rows[i]['cells']:
                if cell.get('raised'):
                    verified_pos[j,cell['k']]=True
            # Historical supervision in the prior read coordinate system,
            # moved using measured relative odometry, including across windows.
            evidence=np.zeros((2,len(CELLS)),np.float32)
            for k in self.past[i]:
                old=self.steps[k]
                assert 0<f.cap-old.cap<=self.cfg['memory_us']
                ids,values=self.source(k)
                splat(evidence,ids,values,relative(f.pose,old.pose),
                      f.cap-old.cap,self.cfg['decay_us'])
            # Censor unknown cells and stale conflicts (including moving objects).
            # Match the observed class on both sides; never fill unlabelled space.
            for m in (1,2):
                hit=target==m
                support[j,hit]=evidence[m-1,hit]
        return {k:torch.from_numpy(v) for k,v in
                dict(past=support,observed_class=state,raised=verified_pos,late=late,
                     original_late=np.logical_not(self.before[start:end])).items()}

    def training_window(self,a,b):
        raw,_,_,_,labels=self.window(a,b,False)
        labels.update(self.history(a,b,labels))
        return raw,None,None,None,labels


def memory_loss(out,labels):
    dev=out['occ'].device
    valid=labels['valid'][:,0].to(dev)&out['available']&labels['late'].to(dev)
    mask=valid[:,None]&labels['maps'][:,:,0].to(dev).bool()
    w=labels['past'].to(dev)*mask
    value=labels['observed_class'].to(dev)
    pos,neg=value==2,value==1
    high=labels['raised'].to(dev)&pos
    def bce(key,target):
        return F.binary_cross_entropy_with_logits(out[key].float(),target.float(),reduction='none')
    cost=.65*bce('occ',pos)+.35*bce('free',neg)
    def mean(m,floor):
        scale=w*m
        return (scale*cost).sum()/scale.sum().clamp_min(floor)
    loss=.5*mean(pos,8)+.25*mean(neg,8)+.25*mean(high,1)
    seen=w>0
    counts=dict(late=int(valid.sum()),original_late=int((labels['original_late']&labels['valid'][:,0]).sum()),
                hist_frames=int(seen.any(1).sum()),hist_occupied=int((pos&seen).sum()),
                hist_free=int((neg&seen).sum()),hist_raised=int((high&seen).sum()))
    return loss,counts


def loss_for(e,raw,out,labels):
    base,terms,counts=supervise(e,raw,out,labels)
    aux,support=memory_loss(out,labels)
    return base+CONFIG['weight']*aux,dict(terms,history=aux),dict(counts,**support)


def generate(tasks,queue):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # One bounded cache per worker. Sensor tensors are reconstructed by index;
    # no trainable state or predicted feature cache is shared between workers.
    @lru_cache(16)
    def fetch(key,epoch):
        return DelayStream(entries[key],epoch)
    entries={}
    while True:
        job=tasks.get()
        if job is None:return
        k,e,epoch,a,b=job
        try:
            entries[e['sha']]=e
            clip=fetch(e['sha'],epoch)
            data=clip.training_window(a,b)
            meta=SimpleNamespace(e=e,hold=clip.hold,resets=clip.resets)
            payload=io.BytesIO()
            torch.save((meta,data),payload)
            buf=torch.frombuffer(payload.getbuffer(),dtype=torch.uint8).clone()
            queue.put((k,a,b,buf,None))
        except Exception:
            queue.put((k,a,b,None,traceback.format_exc()))
            return


def prefetch(steps,workers=5):
    # Reuse V1.6 CPU producers but submit pairs in the scheduled order.
    ctx=torch.multiprocessing.get_context('spawn')
    queues=[(ctx.Queue(),ctx.Queue(3)) for _ in range(workers)]
    procs=[]
    pending=deque()
    it=iter(item for pair in steps for item in pair)

    def submit(i):
        job=next(it,None)
        if job is not None:
            queues[i][0].put(job)
            pending.append((i,job))

    try:
        for q,r in queues:
            proc=ctx.Process(target=generate,args=(q,r),daemon=True)
            proc.start()
            procs.append(proc)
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
            meta,batch=torch.load(io.BytesIO(memoryview(buf.numpy())),map_location='cpu',weights_only=False)
            del buf
            assert meta.e['sha']==job[1]['sha']
            raw,aux,y,valid,labels=batch
            yield meta,a,b,(raw,aux,y,valid,{k:v.pin_memory() for k,v in labels.items()}),time.monotonic()-start
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=4)
        for q,r in queues:
            for stream in (q,r):
                stream.cancel_join_thread()
                stream.close()


def step(net,opt,bank,pair,stream,device,check=False):
    opt.zero_grad(set_to_none=True)
    result=[]
    wait=0.
    for k,e,epoch,a,b in pair:
        clip,x,y,batch,stall=next(stream)
        assert (a,b,e['sha'])==(x,y,clip.e['sha'])
        wait+=stall
        raw,_,_,_,labels=batch
        attach_packet(e,raw)
        with amp(device):
            out=net(raw,bank.before(clip,a))
            loss,terms,counts=loss_for(e,raw,out,labels)
        bank.after(clip,b,out['state'])
        d=dict(loss=None,terms={},counts=counts,routing=out['support'].tolist())
        if counts['valid']:
            if not torch.isfinite(loss):raise FloatingPointError(e['tag'])
            loss.backward()
            d.update(loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()})
        result.append(d)
        del out,batch,terms,loss,labels,raw
    n=sum(d['loss'] is not None for d in result)
    if not n:return result,None,wait
    if check:
        from test_acs_v113 import audit
        info=audit(net)
        assert min(info['blocks'])>0 and all(info['grads'][k]>0 for k in ('point','local','writer','detail','fusion','evidence'))
        result[-1]['audit']=info
    norm=[]
    for group in opt.param_groups:
        params=[p for p in group['params'] if p.grad is not None]
        if not params:continue
        torch._foreach_div_([p.grad for p in params],n)
        norm.append(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    opt.step()
    return result,float(torch.stack(norm).norm()),wait
