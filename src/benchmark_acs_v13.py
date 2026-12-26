"""Measure just the two readouts on the same real sensor snapshot, inside CPU Docker."""
import time
import numpy as np
import torch

import cache_acs_v13 as cache
from acs_v12 import ResidualPlan, Options
from acs_v12_labels import Stream
from acs_v13 import SpatialPlan


def example():
    cache.initialize(2)
    entry = cache.entries()[0]
    c = Stream(entry,0,supervise=False,hold=-1,drop=False)
    raw,_,y,ok,_ = c.window(0,4,False)
    saved = []
    handle = cache.model.planner.register_forward_pre_hook(lambda _,args: saved.append(args))
    try:
        with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16):
            result = cache.model(raw)
    finally:
        handle.remove()
    i = int(torch.where(result['available'] & ok.all(-1))[0][-1])
    v,a,p,car,g,env,_ = saved[0]
    v,a,car,g,env = (x[i:i+1].float().contiguous() for x in (v,a,car,g,env))
    x,r,z = cache.pool_inputs(v,a,env)
    return dict(tag=entry['tag'],frame=int(raw[0][i].frame)), (
        (v,a,p,car,g,env), (x,r,cache.grid(),car,g,z)), y[i:i+1]


def bench(features, target, batch, train):
    args = tuple(x if i==2 else x.expand(batch,*x.shape[1:]).contiguous()
                 for i,x in enumerate(features))
    y = target.expand(batch,6,2).contiguous()
    options = Options(turn=True)
    arms = {}
    for method,cls in [('single_turn',ResidualPlan),('six_turn',SpatialPlan)]:
        torch.manual_seed(1701)
        model = cls().train(train)
        model.vehicle.requires_grad_(False)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0005)
        arms[method] = (model,optimizer,[])
    # Alternate order and omit the warm-up, including Adam initialization.
    for rep in range(40):
        for name in list(arms)[::(-1 if rep%2 else 1)]:
            model,opt,samples = arms[name]
            with torch.set_grad_enabled(train):
                t = time.perf_counter()
                if train:
                    opt.zero_grad(set_to_none=True)
                pred = model(*args,options)[0]
                if train:
                    torch.nn.functional.huber_loss(pred,y).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                elapsed = 1000*(time.perf_counter()-t)
            if rep>=8:
                samples.append(elapsed)
            assert torch.isfinite(pred).all()
    return {name:dict(trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                      p50_ms=float(np.median(vals)),p90_ms=float(np.quantile(vals,.9)),
                      batch=batch,tokens=args[0].shape[1],steps=len(vals))
            for name,(m,_,vals) in arms.items()}


if __name__=='__main__':
    path = cache.OUT/'profile.json'
    if path.exists():
        raise FileExistsError(path)
    meta,(full,small),label = example()
    out = dict(**meta,threads=torch.get_num_threads(),precision='float32',device='cpu',
               protocol='readout only, repeated input, warmup 8, 32 alternating measures')
    for key,feat,b,train in [('full_infer',full,1,False),('pooled_infer',small,1,False),
                             ('pooled_fit',small,48,True)]:
        out[key] = bench(feat,label,b,train)
        print(key,out[key])
    cache.atomic(path,out)
