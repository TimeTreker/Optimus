"""Joint raw sensor training with four explicitly measured trajectory losses."""
import sys
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from acs_v153 import ARCH
from data_acs_v156 import OUT, OLD, WEB, N, WINDOW, ANCHOR, starts, bends, fresh, burst
from acs_native import Snapshot
from train_acs_v153 import network, examples, windows, depth_loss, atomic

SEED=156
JOINT=2
WEIGHTS={'speed':.32,'lateral':.8,'heading':.28,'curvature':.12}


def segments(x):
    return x.diff(dim=1,prepend=torch.zeros_like(x[:,:1]))


def curvature(delta):
    """Signed inverse circumradius of successive local triples. The floor
    regularizes gradients for stationary and collapsed predicted segments."""
    a,b=delta[:,:-1],delta[:,1:]
    scale=a.norm(dim=-1)*b.norm(dim=-1)*(a+b).norm(dim=-1)
    return 2*(a[...,0]*b[...,1]-a[...,1]*b[...,0])/scale.clamp_min(.125)


def loss_terms(x,y,valid):
    x,y=x.float(),y.float()
    dx,dy=segments(x),segments(y)
    good=valid & F.pad(valid[:,:-1],(1,0),value=True)
    w=y.new_tensor([1.6,1.8,1.2,1.,.85,.7])
    length=dy.norm(dim=-1)
    # At rest target direction is undefined. Use only label displacement
    # for reliability, so a prediction cannot switch off its own supervision.
    r=length.square()/(length.square()+.25**2)*good
    def avg(z,v):
        return (z*v).sum()/v.sum().clamp_min(1)
    def huber(a,b,beta):
        return F.smooth_l1_loss(a,b,beta=beta,reduction='none')
    def unit(d):
        return d/d.norm(dim=-1,keepdim=True).clamp_min(.20)
    return dict(speed=avg(huber(2*dx[...,0],2*dy[...,0],.4),good*w),
                lateral=avg(huber(x[...,1],y[...,1],.20),valid*w),
                heading=avg(huber(unit(dx),unit(dy),.12).sum(-1),r*w),
                curvature=avg(huber(curvature(dx),curvature(dy),.065),r[:,:-1]*r[:,1:]*w[1:]))


def save(net,filename,**stats):
    assert not (OUT/filename).exists()
    tmp=OUT/(filename+'.part')
    torch.save(dict(arch=ARCH,model=net.state_dict(),stats=dict(release='V1.56',**stats)),tmp)
    tmp.replace(OUT/filename)


def samples(pilot):
    with np.load(OLD/'packets.npz') as packets:
        replay=list(examples('train',packets))
    previous=list(bends('rgb','train'))
    if pilot:
        c=previous[0]
        c.continuous=True
        return [[(replay[0],0),(c,0),(c,WINDOW)]]
    short=list(starts('rgb','train'))
    extra=list(fresh('train'))
    assert len(extra)>=16 and len(short)==30 and len(replay)==28 and len(previous)==12
    groups=[[],[]]
    rng=np.random.default_rng(SEED)
    for source in (previous,extra):
        for variant in ('launch','recover'):
            for kind in ('left','right','ordinary'):
                subset=[c for c in source if c.stats['variant']==variant and c.stats['kind']==kind]
                rng.shuffle(subset)
                for i,c in enumerate(subset):
                    c.continuous=True
                    groups[i%2].append(c)
    result=[]
    for epoch in range(JOINT):
        regular=[]
        for c in replay:
            _,bend,late=windows(c)
            edges=np.linspace(8,len(c.steps)-43,10).astype(int)
            span=[int(rng.integers(a,b)) for a,b in zip(edges,edges[1:])]
            regular.extend((c,k) for k in (0,*span,bend,late))
        for c in short:
            regular.extend((c,k) for k in [0,6+epoch*6])
        rng.shuffle(regular)
        rng.shuffle(groups[epoch])
        runs=[(c,k) for c in groups[epoch] for k in range(0,N,WINDOW)]
        order=[]
        for i,item in enumerate(runs):
            first=i*len(regular)//len(runs)
            end=(i+1)*len(regular)//len(runs)
            order.extend(regular[first:end])
            order.append(item)
        result.append(order)
    return result


def prefetch(cases):
    # One serial reader protects each clip's packet cache. Two windows at most
    # are staged while the GPU works, with deterministic update order.
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as io:
        pending=deque()
        for c,k in cases:
            pending.append((c,k,io.submit(burst,c,k,WINDOW)))
            if len(pending)>2:
                clip,index,future=pending.popleft()
                yield clip,index,future.result()
        for clip,index,future in pending:
            yield clip,index,future.result()


def train(device,pilot):
    stage='pilot' if pilot else 'joint'
    if not pilot:
        assert not (OUT/'model.pt').exists()
    net=network(device,path=ANCHOR/'model.pt').train()
    # Fused BF16 SDPA in training only. Keep paired evaluation and live precision unchanged.
    net.writer.fast=device=='cuda'
    groups={'shared':[], 'planner':[], 'trunk':[]}
    for k,p in net.named_parameters():
        groups[k.split('.')[0] if k.split('.')[0] in ('shared','planner') else 'trunk'].append(p)
    opt=torch.optim.AdamW([dict(params=groups[k],lr=lr)
                           for k,lr in zip(groups,[.000022,.000006,.00000065])],weight_decay=.01)
    program=samples(pilot)
    sizes=[len(a) for a in program]
    carry=None
    position=None
    epochs=1 if pilot else JOINT
    steps=[]
    averages=[]
    recovery=OUT/'optimizer.pt'
    if not pilot and recovery.exists():
        cp=torch.load(recovery,map_location='cpu',weights_only=True)
        net.load_state_dict(cp['model'],strict=True)
        opt.load_state_dict(cp['opt'])
        torch.set_rng_state(cp['rng'])
        steps,averages,grads=cp['steps'],cp['losses'],cp['grads']
        assert cp['seed']==SEED and cp['sizes']==sizes
        if cp['carry'] is not None:
            value,stamp,pose,version,published=cp['carry']
            carry=Snapshot(value.to(device),stamp.to(device),pose,version,published)
            position=cp['position']
        del cp
        print('resume',len(steps),device)
    start=time.monotonic()-(steps[-1]['elapsed'] if steps else 0.)
    for epoch in range(1,epochs+1):
        cases=program[epoch-1]
        opt.zero_grad(set_to_none=True)
        begin=sum(sizes[:epoch-1])
        skip=min(len(cases),len(steps)-begin)
        assert skip>=0 and (skip%3==0 or skip==len(cases))
        assert [(s['clip'],s['start']) for s in steps[begin:begin+skip]]==[(c.e['tag'],k) for c,k in cases[:skip]]
        for j,(c,k,(raw,y,v)) in enumerate(prefetch(cases[skip:]),skip):
            continuous=getattr(c,'continuous',False)
            if continuous and k:
                assert position==(c.e['tag'],k) and carry is not None
            with torch.autocast(device,dtype=torch.bfloat16):
                out=net(raw,carry if continuous and k else None)
                if continuous:
                    carry=out['state'].detach() if k+WINDOW<N else None
                    position=(c.e['tag'],k+WINDOW) if carry else None
                assert out['available'].all()
                terms=loss_terms(out['xy'],y.to(device),v.to(device))
                plan=sum(WEIGHTS[key]*z for key,z in terms.items())
                depth=depth_loss(out,raw) if raw[1] else plan.new_zeros(())
                loss=plan+.02*depth
            (loss/min(3,len(cases)-3*(j//3))).backward()
            if not steps:
                grads={name:float(torch.stack([p.grad.detach().float().square().sum() for p in m.parameters()
                                                if p.grad is not None]).sum().sqrt())
                       for name,m in [(k,getattr(net,k)) for k in
                                      ('visual','lidar','writer','spatial','shared','planner')]}
                print('gradient',grads)
                assert all(np.isfinite(z) and z>0 for z in grads.values())
            if (j+1)%3==0 or j+1==len(cases):
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            row=dict(device=device,continuous=continuous,epoch=epoch,clip=c.e['tag'],start=k,loss=float(loss.detach()),plan=float(plan.detach()),
                     parts={name:float(z.detach()) for name,z in terms.items()},
                     depth=float(depth.detach()),elapsed=time.monotonic()-start)
            steps.append(row)
            print(stage,len(steps),row)
            if j+1==len(cases):
                averages.append(float(np.mean([p['loss'] for p in steps[begin:]])))
            if pilot or len(steps)%5==0 or j+1==len(cases):
                atomic(WEB/(stage+'.json'),dict(device=device,bursts=sum(sizes),frames=WINDOW*sum(sizes),
                   epochs=epochs,steps=steps,weights=WEIGHTS,grads=grads,losses=averages,
                   peak_mb=torch.cuda.max_memory_allocated()//1048576 if device=='cuda' else 0))
            del raw,out,loss,plan,depth,terms
            if not pilot and ((j+1)%3==0 or j+1==len(cases)):
                transfer=device=='cpu' and (OUT/'request-cuda').exists()
                if transfer or (j+1)%60==0 or j+1==len(cases):
                    temp=recovery.with_suffix('.part')
                    torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),seed=SEED,sizes=sizes,
                              carry=(carry.value,carry.stamp,tuple(map(float,carry.pose)),int(carry.version),
                                     int(carry.published)) if carry else None,position=position,
                              steps=steps,grads=grads,losses=averages,rng=torch.get_rng_state()),temp)
                    temp.replace(recovery)
                if transfer:
                    print('handoff',len(steps))
                    return
    if not pilot:
        save(net,'model.pt',epoch=epochs,frames=len(steps)*WINDOW,stage='joint')


if __name__=='__main__':
    stage,device=sys.argv[1:]
    torch.manual_seed(SEED)
    torch.set_num_threads(12)
    cv2.setNumThreads(1)
    if stage=='eval':
        from evaluate_acs_v156 import evaluate
        evaluate(device)
    else:
        assert stage in ('joint','pilot')
        train(device,stage=='pilot')
