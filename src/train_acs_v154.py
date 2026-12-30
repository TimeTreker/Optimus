"""V1.54. Same inference graph and road interface. Rebalance driving demonstrations."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from acs_v153 import ARCH
from acs_native_data import read
from data_acs_v154 import OUT, OLD, WEB, clips, burst
from train_acs_v153 import (network, examples, windows, report, objective, FIELDS,
                            depth_loss, atomic)

SEED=154
WARM=6
JOINT=2


def imitation(x,y,v,ego):
    # No tracker commands or manually translated trajectories as targets.
    # Compare local travel and signed geometric curvature on the driven path.
    travel=y.norm(dim=-1)
    def kappa(p):
        return 2*p[...,1]/p.square().sum(-1).clamp_min(3.)
    near=torch.exp(-.5*((travel-3.0)/1.35)**2)*v*(travel>.65)
    steer=F.smooth_l1_loss(kappa(x),kappa(y),beta=.045,reduction='none')
    first=F.smooth_l1_loss(x[:,1,0],y[:,1,0],beta=.18,reduction='none')
    return (objective(x,y,v,ego)+.32*(steer*near).sum()/near.sum().clamp_min(1.)+
            .4*(first*v[:,1]).sum()/v[:,1].sum().clamp_min(1.))


def save(net,filename,**stats):
    assert not (OUT/filename).exists()
    tmp=OUT/(filename+'.part')
    torch.save(dict(arch=ARCH,model=net.state_dict(),stats=dict(release='V1.54',**stats)),tmp)
    tmp.replace(OUT/filename)


def old_data():
    with np.load(OLD/'packets.npz') as routes:
        for desc in read(OLD/'routes.json')['train']:
            key='train_'+desc['tag']
            with np.load('/cache/'+desc['tag']+'.npz') as z:
                assert str(z['sha'])==desc['sha']
                np.testing.assert_array_equal(routes[key+'_frame'],z['frame'])
                a={k:torch.from_numpy(z[k]) for k in (*FIELDS,'y','valid','active') if k!='route'}
                a['route']=torch.from_numpy(routes[key])
                yield {k:v[a['active']] for k,v in a.items() if k!='active'}


def warm(device):
    # Rehearse the same V1.53 training cache, mixed with new V1.53 reads.
    net=network(device,path=OLD/'model.pt')
    parts=list(old_data())
    old=sum(len(a['y']) for a in parts)
    source=[torch.zeros(len(a['y']),dtype=torch.long) for a in parts]
    for mode in ('laser','rgb'):
        for c in clips(mode,'train'):
            with np.load(OUT/'features'/(c.e['tag']+'.npz')) as z:
                a={k:torch.from_numpy(z[k]) for k in (*FIELDS,'y','valid')}
                n=len(a['y'])
                np.testing.assert_array_equal(c.labels[:n],a['y'].numpy())
                p=torch.ones(n,dtype=torch.long)
                if c.stats['variant']=='launch':
                    p[:6]=2
                else:
                    p[:14]=3
                parts.append(a)
                source.append(p)
    data={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    source=torch.cat(source)
    del parts
    ids=[torch.where((source==k)&data['valid'][:,1])[0] for k in range(4)]
    print('strata',old,[len(a) for a in ids])
    opt=torch.optim.AdamW([dict(params=net.shared.parameters(),lr=.00065),
                           dict(params=net.planner.parameters(),lr=.00007)],weight_decay=.01)
    def predict(ix):
        return net.cached(*(data[k][ix].to(device,dtype=torch.float32) for k in FIELDS))
    history=[]
    start=time.monotonic()
    for epoch in range(1,WARM+1):
        net.train()
        losses=[]
        for base in ids[0][torch.randperm(len(ids[0]))].split(80):
            ix=torch.cat([base]+[a[torch.randint(len(a),(n,))] for a,n in zip(ids[1:],[14,14,20])])
            opt.zero_grad(set_to_none=True)
            loss=imitation(predict(ix),*(data[k][ix].to(device) for k in ('y','valid','ego')))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            net.eval()
            ix=ids[2]
            pred=torch.cat([predict(idx).cpu() for idx in ix.split(128)])
            row=report(pred,*(data[k][ix] for k in ('y','valid','ego')))
        row['train']=float(np.mean(losses))
        history.append(row)
        atomic(WEB/'warm.json',dict(epoch=epoch,epochs=WARM,seconds=time.monotonic()-start,device=device,
                                    history=history,frames=len(data['y']),old=old,strata=list(map(len,ids))))
        print('warm',epoch,row,round(time.monotonic()-start,1))
    save(net,'warm.pt',epoch=WARM,frames=len(data['y']),stage='warm')


def samples(pilot):
    with np.load(OLD/'packets.npz') as packets:
        replay=list(examples('train',packets))
    if pilot:
        return [(replay[0],0),(next(clips('laser','train',False)),0)]
    pairs=[]
    for c in clips('rgb','train'):
        pairs.extend((c,k) for k in ([0,3,10] if c.stats['variant']=='launch' else [0,5,13]))
    for c in replay:
        # Keep both departures and the end of a trip, and the largest bends.
        pairs.extend((c,k) for k in windows(c))
    return pairs


def prefetch(cases):
    # One serial reader protects each clip's packet cache. Two windows at most
    # are staged while the GPU works, with deterministic update order.
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as io:
        pending=deque()
        for c,k in cases:
            pending.append((c,k,io.submit(burst,c,k,3)))
            if len(pending)>2:
                clip,index,future=pending.popleft()
                yield clip,index,future.result()
        for clip,index,future in pending:
            yield clip,index,future.result()


def train(device,pilot):
    stage='pilot' if pilot else 'joint'
    if not pilot:
        assert not (OUT/'model.pt').exists()
    net=network(device,path=OLD/'model.pt' if pilot else OUT/'warm.pt').train()
    # Fused BF16 SDPA in training only. Keep paired evaluation and live precision unchanged.
    net.writer.fast=device=='cuda'
    groups={'shared':[], 'planner':[], 'trunk':[]}
    for k,p in net.named_parameters():
        groups[k.split('.')[0] if k.split('.')[0] in ('shared','planner') else 'trunk'].append(p)
    opt=torch.optim.AdamW([dict(params=groups[k],lr=lr)
                           for k,lr in zip(groups,[.00016,.000021,.0000018])],weight_decay=.01)
    cases=samples(pilot)
    rng=np.random.default_rng(SEED)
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
        assert cp['seed']==SEED and cp['cases']==len(cases)
        del cp
        print('resume',len(steps),device)
    start=time.monotonic()-(steps[-1]['elapsed'] if steps else 0.)
    for epoch in range(1,epochs+1):
        if not pilot:
            rng.shuffle(cases)
        opt.zero_grad(set_to_none=True)
        begin=(epoch-1)*len(cases)
        skip=min(len(cases),len(steps)-begin)
        assert skip>=0 and (skip%3==0 or skip==len(cases))
        assert [(s['clip'],s['start']) for s in steps[begin:begin+skip]]==[(c.e['tag'],k) for c,k in cases[:skip]]
        for j,(c,k,(raw,y,v)) in enumerate(prefetch(cases[skip:]),skip):
            with torch.autocast(device,dtype=torch.bfloat16):
                out=net(raw)
                assert out['available'].all()
                plan=imitation(out['xy'],y.to(device),v.to(device),out['ego'])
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
            row=dict(device=device,epoch=epoch,clip=c.e['tag'],start=k,loss=float(loss.detach()),plan=float(plan.detach()),
                     depth=float(depth.detach()),elapsed=time.monotonic()-start)
            steps.append(row)
            print(stage,len(steps),row)
            if j+1==len(cases):
                averages.append(float(np.mean([p['loss'] for p in steps[begin:]])))
            atomic(WEB/(stage+'.json'),dict(device=device,bursts=epochs*len(cases),frames=3*len(cases),
                   epochs=epochs,steps=steps,grads=grads,losses=averages,
                   peak_mb=torch.cuda.max_memory_allocated()//1048576 if device=='cuda' else 0))
            del raw,out,loss,plan,depth
            if not pilot and ((j+1)%3==0 or j+1==len(cases)):
                transfer=device=='cpu' and (OUT/'request-cuda').exists()
                if transfer or (j+1)%60==0 or j+1==len(cases):
                    temp=recovery.with_suffix('.part')
                    torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),seed=SEED,cases=len(cases),
                              steps=steps,grads=grads,losses=averages,rng=torch.get_rng_state()),temp)
                    temp.replace(recovery)
                if transfer:
                    print('handoff',len(steps))
                    return
    if not pilot:
        save(net,'model.pt',epoch=WARM+epochs,frames=len(steps)*3,stage='joint')


def pair_report(x,y,v,e):
    result=report(x,y,v,e)
    low=(e[:,0]*12<.05)&v[:,1]
    blocked=(x[:,1,0]<.35)|~(x[...,0]>.65).any(1)
    result.update(zero=int(low.sum()),braking=int((low&blocked).sum()),
                  lat1=float((x[v[:,1],1,1]-y[v[:,1],1,1]).abs().mean()))
    return result


@torch.no_grad()
def evaluate(device):
    net=network(device,path=OUT/'model.pt').eval()
    target=OUT/'offline'
    target.mkdir(exist_ok=True)
    res=dict(device=device,clips=0,hold={})
    # Match the original 43 trips, 86 cold starts, 258 frames byte-for-byte.
    cp=dict(np.load(OLD/'cuda/dev.npz'))
    assert cp['device'].item()==device
    frames=[]
    with np.load(OLD/'packets.npz') as packets:
        for c in examples('dev',packets):
            for category,k in zip(('start','road'),windows(c)[:2]):
                raw,y,v=burst(c,k,3)
                with torch.autocast(device,dtype=torch.bfloat16):
                    o=net(raw)
                    assert o['available'].all()
                    ego=o['ego'].float().cpu()
                    pred=o['xy'].float().cpu()
                    del o
                i=len(frames)
                for name,val in dict(tag=c.e['tag'],index=k,category=category,y=y,valid=v,ego=ego).items():
                    np.testing.assert_array_equal(cp[name][i],np.asarray(val))
                frames.append(pred.numpy())
            res['clips']=len(frames)//2
            cp['v154']=np.stack(frames)
            for key,idx in [('all',slice(len(frames))),('start',slice(0,len(frames),2)),('road',slice(1,len(frames),2))]:
                def take(name):
                    return torch.from_numpy(cp[name][idx]).flatten(0,1)
                res[key]={a:pair_report(take(a),take('y'),take('valid'),take('ego'))
                          for a in ('v12','v153','v154')}
            atomic(WEB/'eval.json',res)
            print('dev',res['clips'],res['all']['v154'])
    assert len(frames)==86
    np.savez(target/'dev.npz',**cp)
    # New rollouts follow their measured states, not model actions. V1.53 and
    # V1.54 use exactly the same reads, including time-zero history reset.
    pairs={}
    for c in clips('rgb','hold'):
        tag=c.e['tag']
        pack=dict(np.load(OUT/'features'/(tag+'.npz')))
        state=None
        seq=[]
        for k in range(0,36,6):
            raw,y,v=burst(c,k,6)
            with torch.autocast(device,dtype=torch.bfloat16):
                out=net(raw,state)
                state=out['state']
                assert out['available'].all()
                for name,val in dict(ego=out['ego'].float().cpu(),y=y,valid=v).items():
                    np.testing.assert_array_equal(pack[name][k:k+6],np.asarray(val))
                seq.append(out['xy'].float().cpu())
                del out
        pack['v154']=torch.cat(seq).numpy()
        keys=('v153','v154','y','valid','ego')
        np.savez(target/(tag+'.npz'),**{key:pack[key] for key in keys})
        for name,take in ([('first',slice(1)),('launch',slice(6)),('accelerate',slice(6,25))]
                          if c.stats['variant']=='launch' else [('recover',slice(16))]):
            pairs.setdefault(name,[]).append([torch.from_numpy(pack[key][take]) for key in keys])
    for name,entries in pairs.items():
        a,b,y,v,ego=(torch.cat(z) for z in zip(*entries))
        res['hold'][name]={k:pair_report(z,y,v,ego) for k,z in [('v153',a),('v154',b)]}
    res['complete']=True
    atomic(WEB/'eval.json',res)
    print('held',res['hold'])


def main():
    stage,device=sys.argv[1:]
    torch.manual_seed(SEED)
    torch.set_num_threads(8 if stage in ('eval','warm') else 12)
    cv2.setNumThreads(1)
    if stage=='warm':
        warm(device)
    elif stage in ('joint','pilot'):
        train(device,stage=='pilot')
    elif stage=='eval':
        evaluate(device)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    main()
