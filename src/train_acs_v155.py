"""V1.55. Joint training with interleaved long drives and ordinary road replay."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from acs_v153 import ARCH
from acs_native_data import read
from data_acs_v155 import OUT, OLD, PREV, WEB, N, clips, starts, burst
from acs_native import Snapshot
from train_acs_v154 import old_data, imitation, pair_report
from train_acs_v153 import (network, examples, windows, report, objective, FIELDS,
                            depth_loss, atomic)

SEED=155
WINDOW=6
WARM=4
JOINT=2


def save(net,filename,**stats):
    assert not (OUT/filename).exists()
    tmp=OUT/(filename+'.part')
    torch.save(dict(arch=ARCH,model=net.state_dict(),stats=dict(release='V1.55',**stats)),tmp)
    tmp.replace(OUT/filename)


def loss_fn(x,y,v,ego):
    # Compare the direction of the future measured displacement at all valid
    # horizons. Normalize by label distance to avoid division by predicted speed.
    length=y.norm(dim=2)
    direction=F.smooth_l1_loss((x-y)/length.clamp_min(1.)[...,None],
                               torch.zeros_like(x),beta=.055,reduction='none')
    weight=v*length.clamp(max=1.)
    return imitation(x,y,v,ego)+.24*(direction.sum(2)*weight).sum()/weight.sum().clamp_min(1.)


def warm(device,initial=False):
    net=network(device,path=PREV/'model.pt')
    parts=list(old_data())
    old=sum(len(a['y']) for a in parts)
    source=[torch.zeros(len(a['y']),dtype=torch.long) for a in parts]
    for mode in ('laser','rgb'):
        for collection,root in [(starts,PREV),(clips,OUT)]:
            if initial and root==OUT and mode=='rgb':
                continue
            for c in collection(mode,'train'):
                with np.load(root/'features'/(c.e['tag']+'.npz')) as z:
                    a={k:torch.from_numpy(z[k]) for k in (*FIELDS,'y','valid')}
                    n=len(a['y'])
                    np.testing.assert_array_equal(c.labels[:n],a['y'].numpy())
                    p=torch.ones(n,dtype=torch.long)
                    if root==PREV:
                        if c.stats['variant']=='launch':
                            p[:6]=2
                    else:
                        assert n==N
                        p[:]=4
                        p[:24]=3
                    parts.append(a)
                    source.append(p)
    data={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    source=torch.cat(source)
    del parts
    ids=[torch.where((source==k)&data['valid'][:,1])[0] for k in range(5)]
    print('strata',old,[len(a) for a in ids])
    opt=torch.optim.AdamW([dict(params=net.shared.parameters(),lr=.00027),
                           dict(params=net.planner.parameters(),lr=.000032)],weight_decay=.01)
    def predict(ix):
        return net.cached(*(data[k][ix].to(device,dtype=torch.float32) for k in FIELDS))
    history=[]
    partial=OUT/'part-warm.pt'
    elapsed=0.
    if not initial:
        cp=torch.load(partial,map_location='cpu',weights_only=True)
        net.load_state_dict(cp['model'])
        opt.load_state_dict(cp['opt'])
        torch.set_rng_state(cp['rng'])
        history=cp['history']
        assert len(history)==2
        elapsed=cp['elapsed']
        del cp
    else:
        assert not partial.exists()
    start=time.monotonic()-elapsed
    for epoch in range(len(history)+1,3 if initial else WARM+1):
        net.train()
        losses=[]
        for base in ids[0][torch.randperm(len(ids[0]))].split(96):
            ix=torch.cat([base]+[a[torch.randint(len(a),(n,))] for a,n in zip(ids[1:],[4,6,9,13])])
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(predict(ix),*(data[k][ix].to(device) for k in ('y','valid','ego')))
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
        row['pool']=len(data['y'])
        history.append(row)
        atomic(WEB/'warm.json',dict(epoch=epoch,epochs=WARM,seconds=time.monotonic()-start,device=device,
                                    history=history,frames=len(data['y']),old=old,strata=list(map(len,ids))))
        print('warm',epoch,row,round(time.monotonic()-start,1))
    if initial:
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                        history=history,elapsed=time.monotonic()-start),partial.with_suffix('.tmp'))
        partial.with_suffix('.tmp').replace(partial)
        return
    save(net,'warm.pt',epoch=WARM,frames=len(data['y']),stage='warm')


def samples(pilot):
    with np.load(OLD/'packets.npz') as packets:
        replay=list(examples('train',packets))
    if pilot:
        c=next(clips('laser','train',False))
        c.continuous=True
        return [[(replay[0],0),(c,0),(c,WINDOW)]]
    short=list(starts('rgb','train'))
    long=list(clips('rgb','train'))
    assert len(long)>=8 and len(short)==30 and len(replay)==28
    # Each long drive is rolled in order from its first observation. Spread
    # complete drives across epochs, retaining only one truncated state at once.
    rng=np.random.default_rng(SEED)
    groups=[[],[]]
    for kind in ('left','right','ordinary'):
        subset=[c for c in long if c.stats['kind']==kind]
        rng.shuffle(subset)
        for i,c in enumerate(subset):
            c.continuous=True
            groups[i%2].append(c)
    result=[]
    for epoch in range(JOINT):
        regular=[]
        for c in replay:
            _,bend,late=windows(c)
            # One departure, five ordinary stretches, bend and final approach.
            uniform=np.linspace(8,len(c.steps)-43,6).astype(int)
            span=[int(rng.integers(a,b)) for a,b in zip(uniform,uniform[1:])]
            regular.extend((c,k) for k in (0,*span,bend,late))
        for c in short:
            regular.append((c,0 if c.stats['variant']=='launch' else 6*epoch))
        rng.shuffle(regular)
        rng.shuffle(groups[epoch])
        runs=[(c,k) for c in groups[epoch] for k in range(0,N,WINDOW)]
        # Interleave independent contexts. Each of the original recordings
        # contributes the same number of windows regardless of clip length.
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
    net=network(device,path=PREV/'model.pt' if pilot else OUT/'warm.pt').train()
    # Fused BF16 SDPA in training only. Keep paired evaluation and live precision unchanged.
    net.writer.fast=device=='cuda'
    groups={'shared':[], 'planner':[], 'trunk':[]}
    for k,p in net.named_parameters():
        groups[k.split('.')[0] if k.split('.')[0] in ('shared','planner') else 'trunk'].append(p)
    opt=torch.optim.AdamW([dict(params=groups[k],lr=lr)
                           for k,lr in zip(groups,[.000082,.000012,.0000012])],weight_decay=.01)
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
                plan=loss_fn(out['xy'],y.to(device),v.to(device),out['ego'])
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
                     depth=float(depth.detach()),elapsed=time.monotonic()-start)
            steps.append(row)
            print(stage,len(steps),row)
            if j+1==len(cases):
                averages.append(float(np.mean([p['loss'] for p in steps[begin:]])))
            atomic(WEB/(stage+'.json'),dict(device=device,bursts=sum(sizes),frames=WINDOW*sum(sizes),
                   epochs=epochs,steps=steps,grads=grads,losses=averages,
                   peak_mb=torch.cuda.max_memory_allocated()//1048576 if device=='cuda' else 0))
            del raw,out,loss,plan,depth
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
        save(net,'model.pt',epoch=WARM+epochs,frames=len(steps)*WINDOW,stage='joint')


def errors(x,y,v,ego):
    result=pair_report(x,y,v,ego)
    # Native y is left-positive. In the viewer present right-positive bias.
    dy=(y[v[:,1],1,1]-x[v[:,1],1,1]).float()
    result.update(right_bias=float(dy.mean()),lat1_p95=float(dy.abs().quantile(.95)))
    return result


@torch.no_grad()
def evaluate(device):
    net=network(device,path=OUT/'model.pt').eval()
    target=OUT/'offline'
    target.mkdir(exist_ok=True)
    res=dict(device=device,clips=0,hold={})
    # Match the original 43 trips, 86 cold starts, 258 frames byte-for-byte.
    cp=dict(np.load(PREV/'offline/dev.npz'))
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
            cp['v155']=np.stack(frames)
            for key,idx in [('all',slice(len(frames))),('start',slice(0,len(frames),2)),('road',slice(1,len(frames),2))]:
                def take(name):
                    return torch.from_numpy(cp[name][idx]).flatten(0,1)
                res[key]={a:errors(take(a),take('y'),take('valid'),take('ego'))
                          for a in ('v153','v154','v155')}
            atomic(WEB/'eval.json',res)
            print('dev',res['clips'],res['all']['v155'])
    assert len(frames)==86
    np.savez(target/'dev.npz',**cp)
    # Compare identical causal RGB / point cloud sequences without importing
    # any other model's memory. Only reuse timestamp-matched reference outputs.
    original=network(device,path=OLD/'model.pt').eval()
    pairs={}
    for kind,group,n in [('prior',starts,36),('long',clips,N)]:
        for c in group('rgb','hold'):
            tag=c.e['tag']
            storage=PREV/'offline' if kind=='prior' else OUT/'features'
            pack=dict(np.load(storage/(tag+'.npz')))
            nets={'v155':net}
            if kind=='long':
                nets['v153']=original
            states={name:None for name in nets}
            seq={name:[] for name in nets}
            for k in range(0,n,6):
                raw,y,v=burst(c,k,6)
                for name,model in nets.items():
                    with torch.autocast(device,dtype=torch.bfloat16):
                        out=model(raw,states[name])
                        states[name]=out['state']
                        assert out['available'].all()
                        for field,val in dict(ego=out['ego'].float().cpu(),y=y,valid=v).items():
                            np.testing.assert_array_equal(pack[field][k:k+6],np.asarray(val))
                        seq[name].append(out['xy'].float().cpu())
                        del out
            for name in nets:
                pack[name]=torch.cat(seq[name]).numpy()
            keys=('v153','v154','v155','y','valid','ego')
            np.savez(target/(kind+'-'+tag+'.npz'),**{key:pack[key] for key in keys})
            if kind=='prior':
                slices=([('launch',slice(6))] if c.stats['variant']=='launch' else [('recover',slice(16))])
            else:
                slices=[('long',slice(n)),('offset',slice(24))]
                if c.stats['kind']=='ordinary':
                    slices.append(('ordinary',slice(n)))
                else:
                    slices.extend([('bend',slice(n)),('late',slice(60,n))])
            for name,s in slices:
                pairs.setdefault(name,[]).append([torch.from_numpy(pack[key][s]) for key in keys])
            print('paired',kind,tag,n)
    for name,entries in pairs.items():
        a,b,d,y,v,ego=(torch.cat(z) for z in zip(*entries))
        res['hold'][name]={k:errors(z,y,v,ego) for k,z in [('v153',a),('v154',b),('v155',d)]}
    res['complete']=True
    atomic(WEB/'eval.json',res)
    print('held',res['hold'])


def main():
    stage,device=sys.argv[1:]
    torch.manual_seed(SEED)
    torch.set_num_threads(8 if stage in ('eval','warm','initial') else 12)
    cv2.setNumThreads(1)
    if stage in ('initial','warm'):
        warm(device,stage=='initial')
    elif stage in ('joint','pilot'):
        train(device,stage=='pilot')
    elif stage=='eval':
        evaluate(device)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    main()
