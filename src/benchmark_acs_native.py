"""Benchmark a copy of a training checkpoint. No updates to the training run."""
import gc
import resource
import sys
import time
import torch
import train_acs_native as train
from acs_native_data import ROOT, read, save, digest
from acs_native_stream import Clip


def window(threads, size, accelerated):
    # Reload optimizer tensors as well as model parameters for every trial.
    saved=torch.load('/snapshot/latest.pt',map_location='cpu',weights_only=True)
    assert saved['arch']==train.VERSION
    assert digest((ROOT/'manifest.json').read_bytes())==saved['digest']
    s=saved['progress']
    assert s['slot']<len(train.manifest['train'])
    clip=Clip(train.order(s['epoch'])[s['slot']],s['epoch'])
    train.FAST=accelerated
    net,teacher=train.setup('cpu')
    torch.set_num_threads(threads)
    net.load_state_dict(saved['model'])
    state=train.restore(saved['memory'],'cpu')
    opt=train.optimizer(net,'cpu')
    for group in saved['optimizer']['param_groups']:
        group['fused']=False
    opt.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['rng'])
    offset=s['offset']
    begin=time.perf_counter()
    a,b,batch=next(clip.batches(offset=offset,n=size))
    loaded=time.perf_counter()
    state,diag=train.update(net,teacher,opt,batch,state,clip,'cpu')
    elapsed=time.perf_counter()-begin
    grad=torch.cat([p.grad.detach().float().flatten() for p in net.parameters() if p.grad is not None])
    stats=dict(fast=accelerated,threads=threads,tag=clip.e['tag'],offset=a,frames=b-a,
               loss=diag['loss'],counts=diag['counts'],load_seconds=loaded-begin,
               seconds=elapsed,fps=(b-a)/elapsed,peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return stats,grad,state


def main():
    train.manifest=read(ROOT/'manifest.json')
    path=ROOT/'bench.json'
    if path.exists():
        raise FileExistsError(path)
    n=int(sys.argv[1])
    trials=[int(k) for k in sys.argv[2:]]
    assert 1<=n<=10 and trials and all(1<=k<=48 for k in trials)
    base,grad,ref=window(8,n,False)
    results=[base]
    print(base,flush=True)
    for k in trials:
        gc.collect()
        data,g,out=window(k,n,True)
        assert data['counts']==base['counts']
        assert torch.equal(out.stamp,ref.stamp)
        data.update(speedup=data['fps']/base['fps'],
                    state_max=float((out.value-ref.value).abs().max()),
                    grad_cosine=float(torch.cosine_similarity(grad.double(),g.double(),dim=0)),
                    grad_delta=float((grad-g).norm()))
        results.append(data)
        print(data,flush=True)
        save(path,results)


if __name__=='__main__':
    main()
