"""Fit the V1.17 sensor branch once in the V1.15 paired order. No images are re-encoded."""
from pathlib import Path
from collections import Counter,deque
from time import monotonic,time
import io,sys
import torch
import numpy as np
from acs_v117 import Pair,loss,WEIGHTS,VERSION,LR
from acs_v115_loss import protection
from train_acs_v110 import plans
from prepare_acs_v116 import CACHE,WEB,ROOT,save,read,digest
from train_acs_v16_full import LAST,EXIT,atomic,SNAP


def cache(tag,meta,train):
    raw=(CACHE/(tag+'.npz')).read_bytes()
    assert digest(raw)==meta['digest']
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        assert ('y' in z.files)==train and len(z['frame'])==meta['n']
        return {k:z[k] for k in z.files}


def append_labels(tag,sha,a):
    frames,prot=protection(tag,sha)
    assert np.array_equal(frames,a['frame'])
    i=np.repeat(np.arange(len(frames)),np.diff(a['offsets']))
    shoulder=(prot.numpy()[i,0,a['key']]==2)
    assert (a['y'][shoulder & (a['y'][:,0]>0),1]==1).all()
    return np.column_stack([a['y'],shoulder]).astype('f4')


def step(net,opt,batch,check=False):
    opt.zero_grad(set_to_none=True)
    sums=[]
    for x,y in batch:
        if not len(x) or not (y[:,0]>0).any():continue
        p,q=net(x)
        a,terms=loss(y,p)
        b,_=loss(y,q,False)
        (a+b).backward()
        sums.append(torch.stack([a,*terms.values(),b]).detach())
    if not sums:return None
    for group in opt.param_groups:
        pp=group['params']
        torch._foreach_div_([p.grad for p in pp],len(sums))
        norm=torch.nn.utils.clip_grad_norm_(pp,1.,error_if_nonfinite=True)
        if check:assert norm>0
    opt.step()
    return torch.stack(sums).mean(0).tolist()


def create(device):
    net=Pair().to(device)
    opt=torch.optim.AdamW([dict(params=list(m.parameters())) for m in (net.temporal,net.control)],
                           lr=LR,weight_decay=.01,fused=device=='cuda')
    return net,opt


def train(device):
    assert device in ('cpu','cuda')
    torch.set_num_threads(4)
    if device=='cuda':
        assert torch.cuda.device_count()==1
        torch.set_float32_matmul_precision('high')
    m,ix,groups,schedule=plans()
    assert read(WEB/'paired-test.json')['causal']
    index=read(CACHE/'index.json')
    assert index['manifest']==ix['manifest']
    for name,value in index['source'].items():assert digest(Path(name).read_bytes())==value
    version={name:digest(Path(name).read_bytes()) for name in ['acs_v117.py','train_acs_v117.py',str(ROOT/'protect/index.json'),str(CACHE/'index.json')]}
    items=index['items']
    names=['total',*WEIGHTS,'uniform']
    # No development item is loaded by this process.
    def load(e,epoch,g):
        z=items[e['tag']]
        assert z['group']==g>0 and z['sha']==e['sha'] and z['epoch']==epoch
        a=cache(e['tag'],z,True)
        return (a['offsets'],torch.from_numpy(a['x']).to(device),torch.from_numpy(append_labels(e['tag'],e['sha'],a)).to(device))
    def batch(pair,bank):
        for _,e,_,a,b in pair:
            offsets,x,y=bank[e['tag']]
            yield x[offsets[a]:offsets[b]],y[offsets[a]:offsets[b]]
    first=schedule[0][0]
    small={e['tag']:load(e,ep,1) for _,e,ep,a,b in first}
    net,opt=create(device)
    smoke=step(net,opt,batch(first,small),True)
    assert smoke and all(np.isfinite(smoke))
    save(WEB/'smoke.json',dict(frames=sum(b-a for _,_,_,a,b in first),device=device,status='passed',loss=smoke[0]))
    del small,net,opt
    net,opt=create(device)
    print('START',device,smoke,flush=True)
    SNAP.mkdir(exist_ok=True)
    if LAST.exists():
        ck=torch.load(LAST,map_location=device,weights_only=True)
        assert ck['version']==version
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        for group in opt.param_groups:
            group['fused']=device=='cuda'
            for p in group['params']:
                if p in opt.state:opt.state[p]['step']=opt.state[p]['step'].to(device)
        s=ck['progress']
    else:
        s=dict(steps=0,trained=0,frames=0,total=40000,closed=0,slot=0,scheme=VERSION,seconds=0.,
               n=0,sums=[0.]*len(names),curve=[],params=sum(p.numel() for p in net.temporal.parameters()),
               loss_weights=WEIGHTS,done=[],part=[0.]*len(names),pn=0,part_time=0.,counts={})
    s['device']=device
    def persist():
        atomic(LAST,dict(model=net.state_dict(),progress=s,optimizer=opt.state_dict(),version=version))
    def means(sums,n):return dict(zip(names,[v/max(n,1) for v in sums]))
    def publish(phase):
        i=min(s['closed'],3)
        save(WEB/'live.json',dict(s,phase=phase,group=dict(id=i+1,frames=s['frames']-10000*i,total=10000),
                                  means=means(s['sums'],s['n']),updated=time()))
    recent=deque(maxlen=40)
    while s['closed']<4:
        i=s['closed']
        plan=schedule[i]
        assert s['frames']==i*10000+sum(b-a for pair in plan[:s['slot']] for _,_,_,a,b in pair)
        publish('train')
        bank={}
        for pair in plan:
            for _,e,ep,a,b in pair:
                if not a:bank[e['tag']]=load(e,ep,i+1)
        assert len(bank)==groups[i]['clips']
        for pair in plan[s['slot']:]:
            if EXIT.exists():
                persist();publish('yield');raise SystemExit(75)
            t=monotonic()
            values=step(net,opt,batch(pair,bank))
            if values:
                s['steps']+=1;s['n']+=1;s['pn']+=1
                for name in ('sums','part'):s[name]=[v+w for v,w in zip(s[name],values)]
                s['curve']=(s['curve']+[[s['steps'],values[0]]])[-256:]
            n=sum(b-a for _,_,_,a,b in pair)
            s['trained']+=n;s['frames']+=n;s['slot']+=1
            dt=monotonic()-t
            s['seconds']+=dt;s['part_time']+=dt
            recent.append((n,dt))
            s['rate']=dict(fps=sum(p[0] for p in recent)/sum(p[1] for p in recent),
                peak_mib=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else 0)
            if s['slot']%64==0:persist()
            if s['slot']%16==0 or s['slot']==1:publish('train')
        assert s['frames']==(i+1)*10000
        total=Counter(s['counts'])
        for tag in bank:total.update(items[tag]['counts'])
        s['counts']=dict(total)
        assert total['frames']==s['frames'] and not total['protected_discount']
        del bank
        row=dict(group=i+1,trained=s['trained'],updates=s['pn'],means=means(s['part'],s['pn']),seconds=s['part_time'])
        s['done'].append(row)
        atomic(SNAP/f'group-{i+1:03d}.pt',dict(model=net.state_dict(),version=version,
              progress=dict(scheme=VERSION,trained=s['trained'],steps=s['steps'])))
        s.update(closed=i+1,slot=0,pn=0,part=[0.]*len(names),part_time=0.)
        persist()
        publish('train')
        print('GROUP',row,flush=True)
    assert s['trained']==40000 and s['counts']==index['counts']
    publish('trained')
    print('TRAINED',s['steps'],s['seconds'],s['counts'],flush=True)


if __name__=='__main__':train(sys.argv[1])
