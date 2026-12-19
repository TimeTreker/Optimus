"""F. Read a frozen V6 local graph together with motion-aligned, pre-threshold D queries."""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_metis_head_b import WEB,OUT,SIX,save,read,digest,atomic_json
from metis_map_v5 import LOW,HIGH

ROOT=OUT/'graph'
FIT=OUT/'fusion'
SEED=21220
EPOCHS=2


class MapMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,64))
        self.message=nn.Sequential(nn.Linear(64+24+3,96),nn.SiLU(),nn.Linear(96,65))
        self.node=nn.Sequential(nn.Linear(64+24+4,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.refine=nn.Sequential(nn.Linear(96*3,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,25))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self,q,e,age,idx,dx,center,presence,query):
        x,y,yaw,dt=dx.unbind(-1)
        # Anchor features are projected to target coordinates, including when t is masked.
        cs,sn=yaw.cos(),yaw.sin()
        mat=torch.stack([cs,-sn,sn,cs],1).reshape(-1,2,2)
        old=((center-dx[:,None,None,:2])@mat[:,None])[idx]
        score=presence.sigmoid()[idx]
        gap=old-q[:,None]
        metric=torch.linalg.vector_norm(gap,dim=-1).mean(-1)
        direction=F.normalize(q[:,-1]-q[:,0],dim=-1)
        u=F.normalize(old[:,:,-1]-old[:,:,0],dim=-1)
        cos=(u*direction[:,None]).sum(-1)
        feasible=(cos>.70)&(score>.05)&(metric<=4.5)
        cost=(metric+.4*(1.-score)).masked_fill(~feasible,1.e4)
        d,col=cost.topk(3,dim=1,largest=False)
        row=torch.arange(len(q),device=q.device)[:,None]
        selected=gap[row,col].flatten(-2)
        meta=torch.stack([score[row,col],cos[row,col],metric[row,col]],2)
        donor=self.latent(query[idx[:,None],col])
        m=self.message(torch.cat([donor,selected/3.,meta],-1))
        z=m[...,64]-d
        w=torch.cat([z,torch.zeros_like(z[:,:1])],1).softmax(1)[:,:-1]
        context=(w[...,None]*m[...,:64]).sum(1)
        a,b=e.T
        weight=torch.ones_like(a,dtype=q.dtype)
        incoming=q.new_zeros(len(q)).index_add_(0,b,weight)
        outgoing=q.new_zeros(len(q)).index_add_(0,a,weight)
        v=torch.stack([age,dt[idx],incoming,outgoing],1)
        h=self.node(torch.cat([context,q.flatten(1)/16.,v],1))
        left=torch.zeros_like(h).index_add_(0,b,h[a])/incoming.clamp_min(1)[:,None]
        right=torch.zeros_like(h).index_add_(0,a,h[b])/outgoing.clamp_min(1)[:,None]
        update=self.refine(torch.cat([left,h,right],1))
        local=update[:,:24].reshape(-1,12,2).tanh()
        normal=torch.stack([-direction[:,1],direction[:,0]],1)
        correction=1.9*local[:,:,:1]*direction[:,None]+.9*local[:,:,1:]*normal[:,None]
        supported=d[:,:1]<100
        return correction*supported[...,None],update[:,24],supported[:,0]


def objective(out,target):
    offset,logit,supported=out
    y=target[:,:24].reshape(-1,12,2)
    distance,incident=target[:,24],target[:,25]
    valid=(distance<=3.5)&supported
    weight=valid.float()*(1.+incident)*(1.-.55*(distance>2.).float())
    residual=offset-y
    err=torch.linalg.vector_norm(residual,dim=-1)
    mean=err.mean(1)
    risk=(mean-1.).mul(6.).sigmoid()+.45*(mean-.5).mul(8.).sigmoid()
    geo=F.smooth_l1_loss(offset,y,beta=.35,reduction='none').mean((1,2))
    geometry=((geo+.20*err[:,[0,-1]].mean(1)+.13*risk)*weight).sum()/weight.sum().clamp_min(1)
    confidence=F.binary_cross_entropy_with_logits(logit,(distance<=1.).float())
    loss=geometry+.16*confidence
    return loss,torch.stack([loss,geometry,confidence]).detach()


def packet(data,device):
    fn=lambda a:torch.as_tensor(a,device=device)
    return (fn(data['q']).float(),fn(data['edge'][:,:2]).long(),fn(data['ages']).float(),
            fn(np.repeat(np.arange(len(data['delta'])),np.diff(data['offsets']))).long(),fn(data['delta']).float())


def load_examples(parts,smoke):
    tasks={}
    for k in (['scale'] if smoke else ['scale','expert','dev']):
        base=0
        tasks[k]=[]
        for e in (parts[k][:3] if smoke else parts[k]):
            prefix=k+'-'+str(e['index'])
            with np.load(ROOT/(prefix+'.npz')) as f:
                data={n:f[n] for n in ('q','edge','ages','counts','offsets','delta')}
            anchor=data['counts'][:,2]+base
            assert np.all(data['counts'][:,1]>=data['counts'][:,2])
            normal=data['counts'][:,0]==-1
            assert normal.sum()==e['end']-e['begin']
            base+=int(normal.sum())
            if k=='dev':
                # A supervised loss for presentation only. No training or matching decisions use it.
                from cache_metis_head_map import supervise
                from train_metis_head_b import source
                tables=tuple(source('dev')(n) for n in ('lane_count','lane_geometry','lane_links'))
                y=np.concatenate([supervise(data['q'][a:b],e['begin']+j,tables)
                                  for (_,j,_),a,b in zip(data['counts'],data['offsets'],data['offsets'][1:])])
            else:
                y=np.load(ROOT/(prefix+'-targets.npy'))
            tasks[k].append((packet(data,'cpu'),torch.as_tensor(y),torch.as_tensor(anchor).long()))
    return tasks


def step(net,example,cache,opt):
    device=next(net.parameters()).device
    p,y,anchor=example
    inputs=[v.to(device,non_blocking=True) for v in p]
    d=[cache[n][anchor].to(device,non_blocking=True).float() for n in ('center','presence','query')]
    output=net(*inputs,*d)
    loss,vals=objective(output,y.to(device))
    if opt:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return vals*len(y),len(y)


def train(parts,bank,smoke,device='cuda'):
    FIT.mkdir(exist_ok=True)
    teacher=digest(OUT/'expanded'/'ranked.json')
    info=read(ROOT/'info.json')
    assert info['audit']==digest(OUT/'audit.json') and info['upstream']==digest(SIX/'guard'/'policy.json')
    torch.manual_seed(SEED)
    net=MapMixer().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0011,weight_decay=.003,fused=device=='cuda')
    tasks=load_examples(parts,smoke)
    if smoke:
        for ex in tasks['scale']:
            val,n=step(net,ex,bank['scale'][0],opt)
        assert torch.isfinite(val).all() and net.latent[1].weight.grad.abs().sum()>0
        print('map pilot',n,(val/n).cpu().tolist())
        atomic_json(FIT/'pilot.json',dict(teacher=teacher))
        return
    assert read(FIT/'pilot.json')['teacher']==teacher
    assert not (FIT/'trained.json').exists()
    start=time.monotonic()
    stats=dict(teacher=teacher,epochs=EPOCHS,params=[sum(p.numel() for p in net.parameters())],seed=SEED,
               train=444877,dev=9598,curve=[],selected=[0])
    for ep in range(1,EPOCHS+1):
        row=dict(epoch=ep,lr=[opt.param_groups[0]['lr']])
        for phase,names in [('train',('scale','expert')),('dev',('dev',))]:
            update=phase=='train'
            net.train(update)
            order=[(k,i) for k in names for i in range(len(tasks[k]))]
            if update:
                np.random.default_rng(SEED+ep).shuffle(order)
            sums=torch.zeros(3,device=device)
            n=0
            seen=0
            with torch.set_grad_enabled(update):
                for j,(k,i) in enumerate(order):
                    batch=tasks[k][i]
                    v,m=step(net,batch,bank[k][0],opt if update else None)
                    sums+=v
                    n+=m
                    seen+=int((batch[0][4][:,3]==0).sum())
                    if j%200==0:
                        atomic_json(WEB/'fusion.json',dict(stats,current=ep,phase=phase,seen=seen))
            assert seen==stats[phase] and torch.isfinite(sums).all()
            row[phase]=[(sums/n).cpu().tolist()]
        row['seconds']=round(time.monotonic()-start,2)
        save(FIT/f'epoch-{ep}.pt',net.state_dict())
        stats['curve'].append(row)
        stats['selected']=[min(stats['curve'],key=lambda t:t['dev'][0][0])['epoch']]
        atomic_json(WEB/'fusion.json',stats)
        print('map correction',row)
        opt.param_groups[0]['lr']=.00035
    stats['sha']=[digest(FIT/f'epoch-{ep}.pt') for ep in (1,2)]
    atomic_json(FIT/'trained.json',stats)

def restore(epoch):
    info=read(FIT/'trained.json')
    assert info['teacher']==digest(OUT/'expanded'/'ranked.json')
    p=FIT/f'epoch-{epoch}.pt'
    assert info['sha'][epoch-1]==digest(p)
    net=MapMixer()
    net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'))
    return net.eval().requires_grad_(False)


def read_map(name,index):
    with np.load(ROOT/f'{name}-{index}.npz') as f:
        return {k:f[k] for k in f.files}


def infer(data,observations,model):
    cut,j,anchor=data['counts'].T
    assert (anchor<=j).all()
    h=4
    assert (j[cut==-1]==np.arange(len(observations['normal'][h]))).all()
    latest=observations['normal'][h,anchor].copy()
    queries=observations['latent'][anchor].copy()
    for start in (30,60):
        # Cold recovery has its own observation stream, never the intact one.
        recovery=(cut==start)&(j>=start+20)
        if recovery.any():
            offset=j[recovery]-start-20
            latest[recovery]=observations[str(start)][h,offset]
            queries[recovery]=observations['latent'+str(start)][offset]
    assert ((cut<=0)|(j>=cut+20)|(anchor==cut-1)).all()
    inputs=packet(data,'cpu')
    c=torch.tensor(latest['center'].copy())
    p=torch.tensor(latest['confidence'].copy()).logit(eps=1.e-6)
    d=torch.from_numpy(queries).float()
    move,confidence,valid=model(*inputs,c,p,d)
    return move.numpy(),confidence.sigmoid().numpy(),valid.numpy()


def frames(data,pred):
    from decode_metis_v6 import Output
    offsets=data['offsets']
    edges=data['edge']
    cuts=np.searchsorted(edges[:,0],offsets)
    for i,(cut,t,anchor) in enumerate(data['counts']):
        start,end=offsets[i:i+2]
        ix=slice(start,end)
        a,b,mem=edges[cuts[i]:cuts[i+1]].T
        a,b=a-start,b-start
        g=np.zeros((end-start,end-start),bool)
        hist=g.copy()
        g[a,b]=True
        hist[a,b]=mem
        out=Output(data['q'][ix],g,np.arange(len(g)),hist,data['origin'][ix],data['ages'][ix])
        yield int(cut),int(t),out,tuple(v[ix] for v in pred)


def adjust(view,estimate,gain,minimum):
    from decode_metis_v6 import Output
    delta,conf,support=estimate
    q=view.q.copy()
    if gain:
        q[support]=(view.q[support]+gain*delta[support]).clip(LOW,HIGH)
    keep=(conf>=minimum)|(~support)|view.links.any(0)|view.links.any(1)
    ij=np.ix_(keep,keep)
    return Output(q[keep],view.links[ij],view.sources[keep],view.memory[ij],view.origin[keep],view.age[keep])

# The zero-gain control must reproduce the published V6 guard totals exactly.
OPTIONS=((0.,0.),(.35,0.),(.75,0.),(1.25,0.),(.75,.12),(.75,.24),(1.25,.15))


def quality(c):
    return (.30*c['f1']+.25*c['half']/max(1,c['target_lanes'])+.35*c['successor_recall']
            +.10*c['edge_precision'])


@torch.inference_mode()
def validate(entry):
    from collections import Counter,defaultdict
    from decode_metis_v6 import LocalIDs
    from score_metis_v2 import measure
    assert entry['split']==2
    i=entry['index']
    graph=read_map('dev',i)
    with np.load(OUT/'predictions'/f'path-{i}.npz') as f:
        obs={k:f[k] for k in ('normal','latent','ids','pose')}
    stats=defaultdict(Counter)
    for ep,net in enumerate(models,1):
        pred=infer(graph,obs,net)
        trackers=[LocalIDs(.45) for _ in OPTIONS]
        previous=[None]*len(OPTIONS)
        for cut,at,view,estimate in frames(graph,pred):
            identifier=obs['ids'][at]
            assert identifier==entry['begin']+at
            pose=obs['pose'][at]
            n=int(count[identifier])
            y=geo[identifier,:n,0].astype('f4')
            known,links=adj[identifier,:,:n,:n].astype(bool)
            for k,(gain,minimum) in enumerate(OPTIONS):
                if cut==0 and minimum:
                    continue
                result=adjust(view,estimate,gain,minimum)
                ids=trackers[k].publish(result.q,pose) if cut<0 else np.arange(len(result.q))
                c,assoc=measure(result.q,result.links,ids,y,known,links&known,
                                previous[k] if cut<0 else None,pose)
                if cut<0:
                    previous[k]=assoc
                stats[ep,k,cut].update(c)
    return stats


def select():
    import multiprocessing as mp
    from collections import Counter,defaultdict
    from score_metis_v2 import report
    from train_metis_head_b import groups,source
    global models,count,geo,adj
    torch.set_num_threads(1)
    count,geo,adj=map(source('dev'),('lane_count','lane_geometry','lane_links'))
    models=[restore(i) for i in (1,2)]
    stats=defaultdict(Counter)
    with mp.get_context('fork').Pool(12) as pool:
        for result in pool.imap(validate,groups()['dev']):
            for key,v in result.items():
                stats[key].update(v)
    domain=read(SIX/'guard'/'policy.json')['chosen']
    for field in ('frames','half','true_edges','tp','fp_known','pred','repeated','switches'):
        assert report(stats[1,0,-1])[field]==domain[field],field
    out={}
    for phase,cut in [('observed',-1),('masked',0)]:
        scores=[dict(report(v),epoch=ep,option=k,config=OPTIONS[k])
                for (ep,k,mode),v in stats.items() if mode==cut]
        base=next(s for s in scores if s['option']==0)
        valid=[s for s in scores if s['f1']>=base['f1'] and s['half']>=base['half']
               and s['true_edges']>=base['true_edges'] and s['edge_precision']>=base['edge_precision']-.002
               and (not cut or s['stable_rate']>=base['stable_rate']-.001)]
        best=max(valid,key=quality)
        out[phase]=dict(selected=best,grid=scores)
        print('F',phase,best['epoch'],best['config'],best['f1'],best['true_edges'],best['half'])
    out['checkpoint']=digest(FIT/'trained.json')
    atomic_json(FIT/'selection.json',out)
    atomic_json(WEB/'selection.json',out)
    return out


def applications(name,index,obs,policy,networks):
    graph=read_map(name,index)
    forecasts={}
    marked={}
    for phase in ('observed','masked'):
        selected=policy[phase]['selected']
        ep=selected['epoch']
        if ep not in forecasts:
            forecasts[ep]=infer(graph,obs,networks[ep])
        for cut,t,view,estimate in frames(graph,forecasts[ep]):
            hidden=(cut==0 or (cut>0 and t<cut+20))
            if hidden!=(phase=='masked'):
                continue
            marked[cut,t]=(view,adjust(view,estimate,*selected['config']))
    return marked
