"""V1.53 road intent. Cached warm-up followed by joint tuning on raw packets."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from acs_v153 import ACS153, ACS12, ARCH
from acs_native_data import ROOT, read, digest
from acs_v12_labels import Stream
from route_acs_v153 import OUT, atomic

BASE=ROOT/'epoch-004.pt'
WEB=OUT/'web'
WARM=8
SEED=153
FIELDS=('value','ages','ego','route','context')


def network(device,old=False,path=None):
    net=ACS12() if old else ACS153()
    cp=torch.load(path or BASE,map_location='cpu',weights_only=True)
    if not path:
        assert cp['stats']['epoch']==4 and cp['arch']=='ACS-BEV-V1.2-native'
    missing,extra=net.load_state_dict(cp['model'],strict=old or bool(path))
    assert not extra and all(k.startswith('shared.') for k in missing)
    net.visual.set_grad_checkpointing(False)
    net.writer.checkpoint_writes=False
    return net.to(device)


def objective(xy,y,valid,ego):
    # Labels are trajectories driven in the recordings, never the navigation curve.
    per=F.smooth_l1_loss(xy,y,beta=.25,reduction='none')
    weights=xy.new_tensor([2.,3.,1.,.8,.7,.6])
    w=valid.float()*weights*(1.+3.*torch.exp(-ego[:,0:1].abs()*8.))
    vel=(xy-y).diff(dim=1,prepend=torch.zeros_like(xy[:,:1]))*2
    step=F.smooth_l1_loss(vel,torch.zeros_like(vel),beta=.4,reduction='none')
    return ((per+.24*step)*w[...,None]).sum()/(2*w.sum().clamp_min(1))


def report(x,y,v,ego):
    full=v.all(1)
    low=(ego[:,0].abs()*12<.45)&v[:,1]
    def avg(t):
        return round(t.float().mean().item(),5) if t.numel() else None
    err=(x-y).norm(dim=-1)
    return dict(n=len(x),full=int(full.sum()),ade=avg(err[full]),fde=avg(err[full,-1]),
                one=avg(err[v[:,1],1]),slow=int(low.sum()),low_x=avg(x[low,1,0]),
                low_truth=avg(y[low,1,0]),low_error=avg(err[low,1]),
                loss=round(float(objective(x,y,v,ego)),6))


def save_weights(net,filename,**stats):
    tmp=OUT/(filename+'.part')
    torch.save(dict(arch=ARCH,model=net.state_dict(),stats=stats),tmp)
    tmp.replace(OUT/filename)


def warm(device):
    assert not (OUT/'warm.pt').exists()
    net=network(device)
    desc=read(OUT/'routes.json')['train']
    parts=[]
    cache=read(Path('/cache/cache.json'))
    assert cache['checkpoint']==digest((ROOT/'epoch-002.pt').read_bytes())
    with np.load(OUT/'packets.npz') as routes:
        for e in desc:
            key='train_'+e['tag']
            with np.load('/cache/'+e['tag']+'.npz') as z:
                assert str(z['sha'])==e['sha']
                np.testing.assert_array_equal(routes[key+'_frame'],z['frame'])
                a={k:torch.from_numpy(z[k]) for k in (*FIELDS,'y','valid','active') if k!='route'}
                a['route']=torch.from_numpy(routes[key])
                parts.append(a)
    data={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    del parts
    ids=torch.where(data['valid'].any(1)&data['active'])[0]
    assert len(data['y'])==7073
    lr=1.3e-3
    opt=torch.optim.AdamW([dict(params=net.shared.parameters(),lr=lr),
                           dict(params=net.planner.parameters(),lr=1.2e-4)],weight_decay=.01)
    def predict(ix):
        return net.cached(*(data[k][ix].to(device,dtype=torch.float32) for k in FIELDS))
    history=[]
    start=time.monotonic()
    for epoch in range(1,WARM+1):
        net.train()
        for idx in ids[torch.randperm(len(ids))].split(96):
            opt.zero_grad(set_to_none=True)
            x=predict(idx)
            loss=objective(x,*(data[k][idx].to(device) for k in ('y','valid','ego')))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            net.eval()
            pred=torch.cat([predict(ix).cpu() for ix in ids.split(128)])
            row=report(pred,*(data[k][ids] for k in ('y','valid','ego')))
        history.append(row)
        atomic(WEB/'warm.json',dict(epoch=epoch,epochs=WARM,seconds=time.monotonic()-start,
                                    device=device,history=history,clips=len(desc),frames=len(data['y'])))
        print('warm',epoch,row,round(time.monotonic()-start,1))
    save_weights(net,'warm.pt',epoch=WARM,frames=len(data['y']),stage='warm')


def examples(split, routes):
    info=read(OUT/'routes.json')[split]
    manifest=read(ROOT/'manifest.json')[split]
    assert len(info)==(28 if split=='train' else 43)
    for desc in info:
        e=next(a for a in manifest if a['sha']==desc['sha'])
        clip=Stream(e,0,mode='ideal',supervise=False,hold=-1,drop=False)
        key=split+'_'+e['tag']
        arr=routes[key]
        frames=routes[key+'_frame']
        assert len(clip.steps)==len(arr)
        for f,road,frame in zip(clip.steps,arr,frames,strict=True):
            assert f.frame==frame
            f.road=road
        yield clip


def windows(clip):
    # Fixed disjoint bursts at the start, strongest local bend and late approach.
    n=len(clip.steps)
    score=[np.abs(s.road[2:11,3]).max() for s in clip.steps]
    k=int(np.argmax(score[12:n-40]))+12
    return [0,k if score[k]>.08 else n//2,n-24]


def depth_loss(out,raw):
    from acs_v12_loss import depth_pairs
    geom,depth,mask=depth_pairs(out,raw)
    e=geom[:,0][mask]+2.5-depth[mask].log()
    return F.smooth_l1_loss(e,torch.zeros_like(e),beta=.2)+.2*F.binary_cross_entropy_with_logits(
        geom[:,1][mask],torch.exp(-e.detach().abs()/.22))


def execute(stage,device):
    if stage in ('eval','baseline','warmdev'):
        return evaluate(device,stage=='baseline',stage=='warmdev')
    pilot=stage=='pilot'
    if not pilot:
        assert not (OUT/'model.pt').exists()
    net=network(device,path=None if pilot else OUT/'warm.pt').train()
    groups={'shared':[], 'planner':[], 'trunk':[]}
    for k,p in net.named_parameters():
        groups[k.split('.')[0] if k.split('.')[0] in ('shared','planner') else 'trunk'].append(p)
    opt=torch.optim.AdamW([dict(params=groups[k],lr=lr)
                           for k,lr in zip(groups,[.00015,.000018,.000002])],weight_decay=.01)
    with np.load(OUT/'packets.npz') as packets:
        clips=list(examples('train',packets))
    cases=[(c,k) for c in clips for k in windows(c)]
    np.random.default_rng(SEED).shuffle(cases)
    if pilot:
        cases=cases[:1]
    steps=[]
    start=time.monotonic()
    opt.zero_grad(set_to_none=True)
    for j,(c,k) in enumerate(cases):
        raw,_,y,v,_=c.window(k,k+3,False)
        # No implicit prior between bursts.
        for f in raw[0]:
            f.goal=()
        with torch.autocast(device,dtype=torch.bfloat16):
            out=net(raw)
            assert out['available'].all()
            plan=objective(out['xy'],y.to(device),v.to(device),out['ego'])
            depth=depth_loss(out,raw)
            loss=plan+.02*depth
        (loss/(1 if pilot else 3)).backward()
        if j==0:
            grads={name:sum(float(p.grad.detach().float().square().sum()) for p in module.parameters()
                            if p.grad is not None)**.5 for name,module in
                   [(k,getattr(net,k)) for k in ('visual','lidar','writer','spatial','shared','planner')]}
            print('gradient',grads)
            assert all(np.isfinite(v) and v>0 for v in grads.values())
        if (j+1)%3==0 or j+1==len(cases):
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        row=dict(clip=c.e['tag'],start=k,loss=float(loss.detach()),plan=float(plan.detach()),
                 depth=float(depth.detach()),elapsed=time.monotonic()-start)
        steps.append(row)
        print(stage,j+1,row)
        atomic(WEB/(stage+'.json'),dict(device=device,bursts=len(cases),frames=3*len(cases),
                                     steps=steps,grads=grads))
        del raw,out,loss,plan,depth
    if not pilot:
        save_weights(net,'model.pt',epoch=WARM+1,frames=len(steps)*3,stage='joint')


@torch.no_grad()
def evaluate(device,baseline=False,warmdev=False):
    net=network(device,old=baseline,path=None if baseline else OUT/('warm.pt' if warmdev else 'model.pt')).eval()
    collected=[]
    ablation=[]
    start=time.monotonic()
    target=OUT if device=='cpu' else OUT/'cuda'
    target.mkdir(exist_ok=True)
    if not baseline:
        cp=np.load(target/'v12dev.npz')
        assert cp['device'].item()==device
    with np.load(OUT/'packets.npz') as packets:
        for c in examples('dev',packets):
            for category,k in zip(('start','road'),windows(c)[:2]):
                raw,_,y,v,_=c.window(k,k+3,False)
                if not baseline:
                    for f in raw[0]:
                        f.goal=()
                with torch.autocast(device,dtype=torch.bfloat16):
                    o=net(raw) if baseline else net(raw,expose_read=True)
                    pred=o['xy'].float().cpu()
                    assert o['available'].all()
                    ego=o['ego'].float().cpu()
                    if not baseline:
                        # Offline control only. Same sensor state, arc lengths,
                        # end flag and mask. Remove direction and bend information.
                        X,ages,stamp,car,route=o['read']
                        flat=route.clone()
                        flat[...,0]=route[...,4]
                        flat[...,1]=0.
                        flat[...,2]=route[...,8]
                        flat[...,3]=0.
                        flat[...,5:7]=0.
                        other=net.readout(X,ages,stamp,car,flat)[0].float().cpu()
                        ablation.append((other,route.cpu()))
                        del X,ages,stamp,car,route,flat
                    del o
                tag=c.e['tag']
                if baseline:
                    a,b=pred,pred
                else:
                    i=len(collected)
                    for field,val in dict(tag=tag,index=k,category=category,y=y,valid=v,ego=ego).items():
                        np.testing.assert_array_equal(cp[field][i],np.asarray(val))
                    a,b=torch.from_numpy(cp['v12'][i]),pred
                collected.append((a,b,y,v,ego,tag,category,k))
            print('dev',c.e['tag'],len(collected)*3,round(time.monotonic()-start,1))
            def score(items):
                a,b,y,v,ego=(torch.cat(col) for col in list(zip(*items))[:5])
                scores={'v12':report(a,y,v,ego)}
                if not baseline:
                    scores['v153']=report(b,y,v,ego)
                return scores
            atomic((target if device=='cuda' and baseline else WEB)/('baseline.json' if baseline else 'warmdev.json' if warmdev else 'eval.json'),dict(device=device,clips=len(collected)//2,
                    all=score(collected),start=score(collected[::2]),road=score(collected[1::2])))
    fname='v12dev.npz' if baseline else 'warmdev.npz' if warmdev else 'dev.npz'
    np.savez(target/fname,device=device,**{k:np.array(v) for k,v in
             zip(('v12','v153','y','valid','ego','tag','category','index'),zip(*collected))
             if not baseline or k!='v153'})
    if not baseline:
        other,packets=(torch.cat(col) for col in zip(*ablation))
        _,b,y,v,ego=(torch.cat(col) for col in list(zip(*collected))[:5])
        np.savez(target/('warm-ablation.npz' if warmdev else 'ablation.npz'),straight=other.numpy(),packet=packets.numpy())
        def contrast(mask):
            if not mask.any():
                return None
            w=(b-other)[mask,-1].norm(dim=1)
            def subset(x):
                return report(x[mask],y[mask],v[mask],ego[mask])
            return dict(local=subset(b),straight=subset(other),change3=float(w.mean()))
        res=dict(all=contrast(v.all(1)),turn=contrast((packets[:,:,5:7]>0).any((1,2))&v.all(1)))
        atomic(WEB/('warm-sensitivity.json' if warmdev else 'sensitivity.json'),res)
    print('comparison',score(collected))


def main():
    stage,device=sys.argv[1:]
    torch.manual_seed(SEED)
    torch.set_num_threads(6 if stage in ('baseline','eval') else 8 if stage=='warm' else 14)
    cv2.setNumThreads(1)
    if stage=='warm':
        warm(device)
    else:
        execute(stage,device)


if __name__=='__main__':
    main()
