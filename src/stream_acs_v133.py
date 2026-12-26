"""Bounded CPU preprocessing and two-window gradient accumulation."""
from collections import deque
from functools import lru_cache
from types import SimpleNamespace
import io,time,traceback
import cv2
import torch
from acs_v17 import attach_packet
from train_acs_native import amp
from targets_acs_v133 import Training,loss_for

def audit(net):
    from test_acs_v113 import magnitude

    modules=dict(visual=net.net.visual,point=net.net.lidar.point,writer=net.net.writer,
                 detail=net.net.detail,fusion=net.net.fusion,local=net.local,evidence=net.net.evidence,
                 memory=net.memory,axis=net.memory.axis,aux=net.memory.aux,depth=net.net.depth,**net.heads)
    modules.update({f'kv{i}':m for i,m in enumerate(net.local.kv)})
    d={k:magnitude(m) for k,m in modules.items()}
    missing=[k for k,p in net.named_parameters() if p.requires_grad and p.grad is None]
    blocks=[magnitude(m) for m in net.net.visual.blocks]
    print('GRAD',d,'blocks',blocks,'unreached',missing,flush=True)
    assert not any(p.grad is not None for p in net.net.lanes.parameters())
    return dict(grads=d,blocks=blocks,missing=missing)


def generate(tasks,queue):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # One bounded cache per worker. Sensor tensors are reconstructed by index;
    # no trainable state or predicted feature cache is shared between workers.
    @lru_cache(16)
    def fetch(key,epoch):
        return Training(entries[key],epoch)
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


def prefetch(steps,workers=7):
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
