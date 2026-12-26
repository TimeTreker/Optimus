"""Single optimizer, two existing route windows on one GPU in independent interpreters."""
from pathlib import Path
import io
import time
import traceback
import cv2
import torch
from acs_v17 import attach_packet, serialize, restore
from metis_memory_v133 import setup
from train_acs_native import amp
from targets_acs_v133 import loss_for


def configure(net, mode):
    net.net.writer.checkpoint_writes=mode not in ('writer','retain','pair-writer')
    net.net.visual.set_grad_checkpointing(mode not in ('retain','visual'))
    return net


def variables(net):
    return [p for p in net.parameters() if p.requires_grad]


def flat(params, grads=False):
    def tensor(p):
        if not grads:return p.detach()
        if p.grad is None:return torch.zeros_like(p)
        return p.grad.detach()
    return torch.cat([tensor(p).reshape(-1) for p in params])


@torch.no_grad()
def distribute(params,src,grad_mask=None):
    chunks=src.split([p.numel() for p in params])
    for i,(p,v) in enumerate(zip(params,chunks,strict=True)):
        x=v.view_as(p)
        if grad_mask is None:p.copy_(x)
        elif grad_mask[i]:
            if p.grad is None:p.grad=x.clone()
            else:p.grad.add_(x)


def window(net,e,raw,labels,state):
    attach_packet(e,raw)
    with amp('cuda'):
        out=net(raw,state)
        loss,terms,counts=loss_for(e,raw,out,labels)
    d=dict(loss=None,terms={},counts=counts,routing=out['support'].tolist())
    if counts['valid']:
        if not torch.isfinite(loss):raise FloatingPointError(e['tag'])
        loss.backward()
        d.update(loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()})
    return d,out['state']


def encode(obj):
    result=io.BytesIO()
    torch.save(obj,result)
    return result.getvalue()


def decode(buf):
    return torch.load(io.BytesIO(buf),map_location='cpu',weights_only=False)


def partner(pipe,shared,mode):
    try:
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        torch.cuda.set_per_process_memory_fraction(.435)
        net=configure(setup('cuda'),mode)
        params=variables(net)
        assert shared.numel()==sum(p.numel() for p in params)
        pipe.send((True,'ready'))
        while True:
            buf=pipe.recv_bytes()
            if not buf:return
            e,raw,labels,prior=decode(buf)
            del buf
            net.zero_grad(set_to_none=True)
            distribute(params,shared.to('cuda'))
            d,state=window(net,e,raw,labels,restore(prior,'cuda'))
            shared.copy_(flat(params,True))
            mask=[p.grad is not None for p in params]
            pipe.send((True,encode((d,serialize(state),mask,torch.cuda.max_memory_allocated()//2**20))))
            del raw,labels,state,prior
    except Exception:
        pipe.send((False,traceback.format_exc()[-1400:]))
    finally:
        pipe.close()


class Twin:
    def __init__(self,mode):
        self.mode=mode
        self.proc=None
        self.peak=0

    def receive(self,seconds=150):
        if not self.pipe.poll(seconds):raise TimeoutError('peer')
        ok,msg=self.pipe.recv()
        if not ok:raise RuntimeError(msg)
        return msg

    def start(self,net):
        ctx=torch.multiprocessing.get_context('spawn')
        self.shared=torch.empty(sum(p.numel() for p in variables(net))).share_memory_()
        self.pipe,end=ctx.Pipe()
        self.proc=ctx.Process(target=partner,args=(end,self.shared,self.mode),daemon=True)
        self.proc.start()
        end.close()
        assert self.receive()=='ready'

    def close(self):
        if self.proc is None:return
        try:
            if self.proc.is_alive():
                self.pipe.send_bytes(b'')
                self.proc.join(timeout=7)
        except (OSError,EOFError):pass
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=5)
        self.pipe.close()
        self.proc=None

    def step(self,net,opt,bank,pair,stream,device,check=False):
        from stream_acs_v133 import step
        if len(pair)!=2 or check:
            return step(net,opt,bank,pair,stream,device,check)
        assert device=='cuda' and pair[0][1]['sha']!=pair[1][1]['sha']
        if self.proc is None:self.start(net)
        opt.zero_grad(set_to_none=True)
        vars0=variables(net)
        pending=[]
        wait=0.
        for _,e,_,a,b in pair:
            clip,x,y,batch,stall=next(stream)
            assert (a,b,e['sha'])==(x,y,clip.e['sha'])
            wait+=stall
            raw,_,_,_,labels=batch
            pending.append((clip,e,b,raw,labels,bank.before(clip,a)))
        clip,e,b,raw,labels,prior=pending[1]
        self.shared.copy_(flat(vars0))
        self.pipe.send_bytes(encode((e,raw,labels,serialize(prior))))
        clip,e,b,raw,labels,prior=pending[0]
        first,state=window(net,e,raw,labels,prior)
        bank.after(clip,b,state)
        other,next_state,mask,peak=decode(self.receive())
        self.peak=max(self.peak,peak)
        bank.after(pending[1][0],pending[1][2],restore(next_state,'cpu'))
        distribute(vars0,self.shared.to(device),mask)
        result=[first,other]
        n=sum(d['loss'] is not None for d in result)
        if not n:return result,None,wait
        norm=[]
        for group in opt.param_groups:
            params=[p for p in group['params'] if p.grad is not None]
            if params:
                torch._foreach_div_([p.grad for p in params],n)
                norm.append(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        opt.step()
        return result,float(torch.stack(norm).norm()),wait
