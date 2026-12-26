"""V1.15 paired chronology. Checkpoints are atomic at optimizer boundaries."""
from collections import deque
from contextlib import closing
from pathlib import Path
import sys
import time
import torch
from acs_v17 import Memories,prefetch,attach_packet,route
from acs_v115 import setup,optimizer,RATES,START,PREVIOUS
from acs_v115_loss import supervise,WEIGHTS,weights as map_weights
from acs_v12_labels import Stream
from train_acs_native import amp
from test_acs_v115 import audit
from train_acs_v110 import plans,record
from train_acs_v16_full import (ROOT,WEB,signature,save,read,LAST,EXIT,
    digest,atomic,mark,means,summary,SNAP,RESULTS)

VERSION='ACS-BEV-V1.15'


def manifest():
    files=['acs_v114.py','acs_v114_loss.py',PREVIOUS,ROOT/'protect/index.json',WEB/'protection.json',
           'protect_acs_v115.py','acs_v115.py','acs_v115_loss.py','train_acs_v115.py','acs_v17.py',
           'acs_v111.py','acs_v110.py','acs_v110_evidence.py','acs_native.py','acs_v12.py',
           'train_acs_v110.py','train_acs_v16_full.py',WEB/'checks.json',START,'acs_v113.py','acs_v113_loss.py','acs_v112.py']
    return dict(signature(),**{str(p):digest(Path(p).read_bytes()) for p in files})


def checkpoint_check(s,bank,plans):
    assert s['scheme']=='V1.15' and s['arch']==VERSION and s['stage']==s['epoch']==1
    assert s['loss_weights']==WEIGHTS and s['rates']==RATES
    assert s['closed'] in range(5)
    progress={}
    done=10000*s['closed']
    slots=s['slot']
    assert 0<=slots<=(len(plans[s['closed']]) if s['closed']<4 else 0)
    for pair in (plans[s['closed']][:slots] if slots else []):
        for k,e,epoch,a,b in pair:
            assert progress.get(e['sha'],0)==a
            done+=b-a
            if b<e['n']:
                progress[e['sha']]=b
            else:
                progress.pop(e['sha'],None)
    assert progress=={k:b for k,(b,state) in bank.items.items()}
    assert s['trained']==s['frames']==done==sum(s['groups'].values())
    assert s['windows']==2*(sum(map(len,plans[:s['closed']]))+slots)



def cpu_stream(seq):
    from functools import lru_cache
    entries={e['sha']:e for pair in seq for _,e,_,_,_ in pair}
    @lru_cache(8)
    def fetch(key,epoch):
        return Stream(entries[key],epoch)
    for pair in seq:
        for _,e,epoch,a,b in pair:
            start=time.monotonic()
            clip=fetch(e['sha'],epoch)
            batch=clip.window(a,b,True)
            yield clip,a,b,batch,time.monotonic()-start


def stream_for(seq,device):
    return closing(prefetch(seq) if device=='cuda' else cpu_stream(seq))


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
            protection=map_weights(e,raw,out,labels)
            loss,terms,counts=supervise(e,raw,out,labels,protection_map=protection)
            other,_,_=supervise(e,raw,out['uniform'],labels,uniform=True,protection_map=protection)
        bank.after(clip,b,out['state'])
        d=dict(loss=None,terms={},counts=counts,routing=out['support'].tolist())
        if counts['valid']:
            if not torch.isfinite(loss+other):raise FloatingPointError(e['tag'])
            (loss+other).backward()
            terms['uniform']=other
            d.update(loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()})
        result.append(d)
        del out,batch,terms,loss,other,labels,raw
    n=sum(d['loss'] is not None for d in result)
    if not n:return result,None,wait
    if check:
        info=audit(net)
        assert info['grads']['occupancy']>0 and info['grads']['edge']>0
        result[-1]['audit']=info
    norm=[]
    for group in opt.param_groups:
        params=[p for p in group['params'] if p.grad is not None]
        if not params:continue
        torch._foreach_div_([p.grad for p in params],n)
        norm.append(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    opt.step()
    return result,float(torch.stack(norm).norm()),wait


def smoke(plan,dev,spec,device):
    net=setup(device)
    opt=optimizer(net,device)
    bank=Memories(device)
    first=plan[0]
    second=tuple(next(t for pair in plan[1:] for t in pair if t[0]==k) for k,*_ in first)
    assert len({route(t[1]) for t in first})==2
    with stream_for([first,second],device) as stream:
        for pair in (first,second):
            if EXIT.exists():raise SystemExit(75)
            result,norm,_=step(net,opt,bank,pair,stream,device,True)
            assert norm and all(d['loss'] is not None for d in result)
            assert len(bank.items)==2 and all(v[1] is not None for v in bank.items.values())
            bank=Memories(device,bank.save())
    raw,*_=Stream(dev,0,hold=-1,drop=False).window(0,10,False)
    attach_packet(dev,raw)
    with torch.no_grad(),amp(device):
        v=net.eval()(raw)
        assert v['label'].shape==(10,20000) and torch.isfinite(v['chart']).all()
    info=dict(source=spec,frames=sum(t[4] for t in second),norm=norm,audit=result,
              peak=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else None)
    save(ROOT/f'smoke-{device}.json',info)
    print('SMOKE PASS',info['frames'],norm,info['peak'],flush=True)


def train(device):
    torch.set_num_threads(6 if device=='cuda' else 14)
    assert device in ('cuda','cpu')
    m,ix,groups,plans_=plans()
    spec=manifest()
    SNAP.mkdir(exist_ok=True)
    probe=ROOT/f'smoke-{device}.json'
    if not probe.exists() or read(probe)['source']!=spec:
        save(WEB/'smoke.json',dict(device=device,status='running',time=time.time()))
        dev=next(e for e in m['dev'] if e['tag']==ix['quick'][0])
        smoke(plans_[0],dev,spec,device)
        save(WEB/'smoke.json',dict(device=device,status='passed',time=time.time(),frames=read(probe)['frames']))
        if device=='cuda':torch.cuda.empty_cache()
    net=setup(device)
    opt=optimizer(net,device)
    if LAST.exists():
        ck=torch.load(LAST,map_location='cpu',weights_only=True)
        assert ck['experiment']==spec
        s=ck['progress']
        net.branch.load_state_dict(ck['model'],strict=True)
        net.uniform.load_state_dict(ck['uniform'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        bank=Memories(device,ck['memory'])
        torch.set_rng_state(ck['rng'])
        if device=='cuda' and ck['cuda'] is not None:torch.cuda.set_rng_state(ck['cuda'])
        for group in opt.param_groups:
            group['fused']=device=='cuda'
            for p in group['params']:
                if 'step' in opt.state[p]:opt.state[p]['step']=opt.state[p]['step'].to(device)
        s['device']=device
        del ck
    else:
        s=dict(arch=VERSION,scheme='V1.15',epoch=1,stage=1,device=device,steps=0,windows=0,
            frames=0,trained=0,total=40000,slot=0,params=sum(p.numel() for p in net.branch.parameters()),sums={},counts={},
            num={},curve=[],preview=0,groups=dict(scale=0,expert=0),loss_weights=WEIGHTS,
            rates=RATES,seconds=0.,closed=0,memories=0)
        s['start']=mark(s)
        bank=Memories(device)
        save(RESULTS,[])
        save(ROOT/'origin.json',spec)
    checkpoint_check(s,bank,plans_)
    history=read(RESULTS)[:s['closed']]
    assert len(history)==s['closed']

    def persist():
        checkpoint_check(s,bank,plans_)
        atomic(LAST,dict(model=net.branch.state_dict(),uniform=net.uniform.state_dict(),progress=s,experiment=spec,
                         optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state() if device=='cuda' else None,memory=bank.save()))

    def report(phase,**more):
        i=min(s['closed'],3)
        group=dict(id=i+1,frames=s['frames']-10000*i,total=10000,clips=groups[i]['clips'])
        save(WEB/'live.json',dict(s,group=group,phase=phase,means=means(s),updated=time.time(),**more))

    def interrupt():
        if EXIT.exists():
            persist()
            report('yield')
            raise SystemExit(75)

    if not LAST.exists():
        persist()
    print('START',s['frames'],s['steps'],s['closed'],flush=True)
    recent=deque(maxlen=40)
    while s['closed']<4:
        g=groups[s['closed']]
        group=g['id']
        report('train')
        interrupt()
        seq=plans_[s['closed']]
        with stream_for(seq[s['slot']:],device) as stream:
            for pair in seq[s['slot']:]:
                interrupt()
                tick=time.monotonic()
                result,norm,wait=step(net,opt,bank,pair,stream,device)
                record(s,pair,result,norm,bank)
                duration=time.monotonic()-tick
                recent.append((sum(b-a for k,e,epoch,a,b in pair),duration,wait))
                s['seconds']+=duration
                cnt,elapsed,lag=map(sum,zip(*recent))
                s['rate']=dict(fps=cnt/elapsed,wait_fraction=lag/elapsed,
                               peak_mib=torch.cuda.max_memory_allocated()//2**20 if device=="cuda" else None)
                slot=s['slot']
                if slot in (1,8) or slot%64==0:
                    persist()
                report('train')
                interrupt()
        assert not bank.items and s['frames']==group*10000
        persist()
        from evaluate_acs_v115 import evaluate
        r=evaluate(net,m,ix,group,report,interrupt,device)
        row=summary(s,g,r)
        row.update(windows=len(seq)*2)
        atomic(SNAP/f'group-{group:03d}.pt',dict(model=net.branch.state_dict(),uniform=net.uniform.state_dict(),
               progress={k:s[k] for k in ('steps','trained','arch','scheme')},group=group,
               manifest=ix['manifest']))
        history.append(row)
        save(RESULTS,history)
        s.update(closed=group,slot=0,start=mark(s))
        persist()
        print('GROUP',group,s['frames'],s['steps'],r['quick']['trial'],flush=True)
    assert s['trained']==40000 and s['groups']==dict(scale=28780,expert=11220)
    assert s['counts']['protected_discount']==0 and s['counts']['discount']>0
    report('done')
    print('DONE',s['frames'],s['steps'],flush=True)


if __name__=='__main__':
    train(sys.argv[1])
