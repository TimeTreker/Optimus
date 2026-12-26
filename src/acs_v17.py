"""V1.7 changes the order and effective batch, not the model or its labels."""
from collections import defaultdict, deque
from functools import lru_cache
import io
import random
import time
import torch
from acs_v12_loader import windows, generate
from acs_v16_loss import (weights, sensor_batch, amp, encode_images, previous_terms,
                          supervision, SOURCES, magnitude, v12)
from acs_v15 import cached, READ_US
from train_acs_native import serialize, restore

RATES={'shared':1.e-4, 'encoder':1.e-5, 'lane':4.e-4, 'geometry':1.e-4}
GEOMETRY=('bearing','sampling','query','length','endpoints','curve','logdev')


def optimizer(net,device):
    params=defaultdict(list)
    for name,p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('lanes.'):
            key='geometry' if name.split('.')[1] in GEOMETRY else 'lane'
        else:
            key='encoder' if name.startswith(('visual.','lidar.')) else 'shared'
        params[key].append(p)
    assert set(params)==set(RATES)
    return torch.optim.AdamW([dict(params=params[k],name=k,lr=lr) for k,lr in RATES.items()],
                             weight_decay=.01,fused=device=='cuda')


def route(e):
    return e['name'],str(e.get('path',e['route']))


def schedule(jobs,seed):
    # Slots on opposite halves of the same circle cannot share a route
    # when every route occupies at most a semicircle. Shuffle actual pairs
    # further, then give each clip its original temporal order.
    queues=defaultdict(deque)
    by_route=defaultdict(list)
    for task in windows(jobs,1,0,0):
        k,e,_,a,b=task
        queues[k].append(task)
        by_route[route(e)].append(k)
    rng=random.Random(seed)
    blocks=list(by_route.values())
    rng.shuffle(blocks)
    ids=[x for block in blocks for x in block]
    n=len(ids)//2
    assert len(ids)==2*n and max(map(len,blocks))<=n
    left,right=ids[:n],ids[n:]
    for i in range(n):
        j=rng.randrange(n)
        if (route(jobs[left[i]])!=route(jobs[right[j]]) and
                route(jobs[left[j]])!=route(jobs[right[i]])):
            right[i],right[j]=right[j],right[i]
    pairs=list(zip(left,right))
    rng.shuffle(pairs)
    result=[]
    for u,v in pairs:
        assert route(jobs[u])!=route(jobs[v]) and jobs[u]['sha']!=jobs[v]['sha']
        result.append((queues[u].popleft(),queues[v].popleft()))
    assert not any(queues.values())
    return result


class Memories:
    def __init__(self,device,saved=None):
        self.items={k:(b,restore(x,device)) for k,(b,x) in (saved or {}).items()}

    def before(self,clip,a):
        key=clip.e['sha']
        pos,state=self.items.get(key,(0,None))
        assert pos==a
        return None if a in clip.resets else state

    def after(self,clip,b,state):
        key=clip.e['sha']
        if b==clip.e['n']:
            self.items.pop(key,None)
        else:
            self.items[key]=(b,state.detach() if state is not None else None)

    def save(self):
        return {k:(b,serialize(x)) for k,(b,x) in self.items.items()}


# Frozen input packets are indexed by clip, sha. Interleaving exceeds the
# standard six-item cache. No recurrent activations are cached here.
@lru_cache(48)
def packet(tag,sha):
    return cached(tag,sha)


def attach_packet(e,raw):
    frames,caps,prior=packet(e['tag'],e['sha'])
    for f in raw[0]:
        i=f.index
        assert frames[i]==f.frame and caps[i]==f.cap and f.deadline==f.cap+READ_US
        assert not f.reset or prior[i] is None
        f.local_prior=prior[i]


def prefetch(steps,workers=3):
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


def finish(net,opt,count):
    # Average only windows with a supervised loss. Clip ONCE after averaging.
    if not count:
        return None
    grads=[p.grad for p in net.parameters() if p.grad is not None]
    torch._foreach_div_(grads,count)
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(norm)


def backward(models,clip,batch,state,device,stage=1,audit=False):
    assert stage==1
    net,teacher,points=models
    raw,aux,y,ok,labels=sensor_batch(batch,stage)
    assert not ok.any()
    burst=len(raw[1])>40 or sum(len(f.writes) for f in raw[0])>46
    if device=='cuda':
        spare=torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
        burst=burst or spare<27*2**30
    net.visual.set_grad_checkpointing(burst)
    net.writer.checkpoint_writes=burst
    net.writer.fast=device=='cuda'
    with torch.no_grad(),amp(device):
        dense=encode_images(teacher,aux[0],device)
    w=weights()
    with amp(device):
        out=net(raw,state,auxiliary=True)
        # Focal targets describe existence. Quality has a separate loss.
        presence=dict(out,score=net.lanes.publish(out['tile'],False))
        terms,counts,_=previous_terms(net,presence,raw,aux,y,ok,False,clip.hold,teacher,points,labels,dense)
        assert not counts.get('plan') and not counts.get('vehicle')
        counts={k:v for k,v in counts.items() if k in w}
        extra,nums=supervision(net.lanes,out['tile'],labels,out['available'])
        terms.update(extra)
        counts.update(nums)
        assert set(terms)<=set(w)
        loss=sum(w[k]*v for k,v in terms.items()) if terms else None
    del dense
    result=dict(counts=counts,terms={k:float(v.detach()) for k,v in terms.items()},
                available=int(out['available'].sum()),loss=None)
    n=(out['support']>0).sum(0)
    result['routing']=dict(sources=list(SOURCES),support=n.tolist(),
                            gates=(out['gates'].float().sum(1)/n.clamp_min(1)).tolist())
    if loss is not None:
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite loss')
        loss.backward()
        if audit:
            result['blocks']=[magnitude(b) for b in net.visual.blocks]
            result['routers']=[magnitude(x.gate) for x in net.fusion.blocks]
            result['grads']={k:magnitude(getattr(net,k)) for k in v12.MODULES}
            for name in ('length','endpoints','curve','quality','exist','link','sampling'):
                result['grads'][name]=magnitude(getattr(net.lanes,name))
            result['missing']=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
            assert all(p.grad is None for t in (teacher,points) for p in t.parameters())
        result['loss']=float(loss.detach())
    if device=='cuda':
        torch.cuda.synchronize()
    return out['state'].detach() if out['state'] else None,result
