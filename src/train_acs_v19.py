"""V1.9 training, inherited V1.7 schedule. Four disjoint groups only."""
from collections import Counter,deque
from contextlib import closing
from pathlib import Path
import time
import torch
from acs_v17 import schedule, Memories, prefetch, attach_packet, route
from acs_v19 import setup,backward,finish,optimizer,RATES,weights,Tape
from acs_v18 import previous_weights
from acs_v19_review import baseline, paired, reference, pack, publish
from train_acs_v16_full import (ROOT,WEB,VERSION,signature,save,read,inputs,LAST,EXIT,
    protocol,digest,atomic,validate,grouped_order,mark,means,summary,SNAP,RESULTS,Stream,attach,amp)
from acs_staged_review import camera_files
from acs_v16_display import context


@torch.inference_mode()
def preview(net,dev,s,interrupt,dest=None):
    entry=next(e for e in dev if e['tag']=='dev-308')
    clip=Stream(entry,0)
    state=None
    data=[]
    tape=Tape()
    net.eval()
    try:
        for a,b,batch in clip.batches(n=10,learn=False):
            if a>=40:
                break
            interrupt()
            raw,_,_,_,labels=batch
            attach(entry,raw)
            with amp('cuda'):
                out=net(raw,state,auxiliary=True)
            state=out['state']
            out=publish(net,out,raw,tape,dest is None)
            images=pack(net,out,labels,raw,clip,False)
            for j,(r,f) in enumerate(zip(images,raw[0])):
                camera_files(clip,f)
                r.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),
                         prior=context(f))
            data.extend(images)
        assert len(data)==40
        save(dest or WEB/'preview.json',dict(tag=entry['tag'],step=s['steps'],rows=data,
             group=s.get('closed',0)+1,trained=s.get('trained')))
        s['preview']=s['steps']
    finally:
        net.train(dest is None)


def plans():
    m,_=protocol()
    inputs()
    ix=validate(m,read(WEB/'groups-10k.json'))
    jobs,groups=grouped_order(m,ix,1)
    checks=read(WEB/'checks.json')
    assert checks['manifest']==ix['manifest'] and checks['rates']==RATES and checks['locked']==6
    plans=[]
    for g in groups[:4]:
        part=jobs[:g['clips']]
        jobs=jobs[g['clips']:]
        seq=schedule(part,ix['seed']+g['id'])
        assert len(seq)==checks['groups'][g['id']-1]['pairs']
        plans.append(seq)
    return m,ix,groups[:4],plans


def manifest():
    files=['acs_v17.py','acs_v18.py','acs_v18_review.py','review_acs_v18_nms.py','audit_acs_v19.py','acs_v19.py','acs_v19_review.py','train_acs_v19.py','acs_shards.py',
           'train_acs_v16_full.py',WEB/'checks.json']+[baseline(g) for g in range(1,5)]
    return dict(signature(),**{str(p):digest(Path(p).read_bytes()) for p in files})


def checkpoint_check(s,bank,plans):
    assert s['scheme']=='V1.9' and s['arch']==VERSION and s['stage']==s['epoch']==1
    assert s['loss_weights']==weights() and s['rates']==RATES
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


def step(models,opt,bank,pair,stream,audit=False):
    opt.zero_grad(set_to_none=True)
    result=[]
    wait=0.
    for k,e,epoch,a,b in pair:
        clip,x,y,batch,stall=next(stream)
        assert (a,b,e['sha'])==(x,y,clip.e['sha'])
        wait+=stall
        attach_packet(e,batch[0])
        state=bank.before(clip,a)
        state,d=backward(models,clip,batch,state,'cuda',1,audit)
        bank.after(clip,b,state)
        result.append(d)
        del state,batch
    active=[d for d in result if d['loss'] is not None]
    norm=finish(models[0],opt,len(active))
    torch.cuda.synchronize()
    return result,norm,wait


def smoke(plan,dev,ix,spec):
    # Two real independent streams revisited in order. Discard every test
    # weight. The formal run is reinitialized by the same V1.6 setup().
    models=setup('cuda')
    opt=optimizer(models[0],'cuda')
    bank=Memories('cuda')
    first=plan[0]
    second=tuple(next(t for pair in plan[1:] for t in pair if t[0]==k) for k,*_ in first)
    assert len({route(t[1]) for t in first})==2
    with closing(prefetch([first,second],workers=2)) as stream:
        for pair in (first,second):
            if EXIT.exists():
                raise SystemExit(75)
            result,norm,_=step(models,opt,bank,pair,stream,True)
            assert norm and all(d['loss'] is not None for d in result)
            assert all(d['grads']['endpoints']>0 and d['grads']['detail']>0 and d['grads']['stability']>0 for d in result)
            assert len(bank.items)==2 and all(v[1] is not None for v in bank.items.values())
            bank=Memories('cuda',bank.save())
    ref,_=reference(1)
    left,right=paired(ref,models[0],dev,ix,1,lambda *a,**k:None,lambda:None,limit=3)
    assert left['lanes']==right['lanes']>0
    save(ROOT/'smoke.json',dict(source=spec,frames=sum(t[4] for t in second),
                               norm=norm,audit=result,baseline=left,trial=right))
    print('SMOKE PASS',norm,flush=True)


def record(s,pair,result,norm,bank):
    total=Counter()
    count=Counter()
    for (_,e,_,a,b),d in zip(pair,result):
        s['groups'][e['name']]+=b-a
        s['frames']+=b-a
        s['windows']+=1
        for k,v in d['counts'].items():
            s['counts'][k]=s['counts'].get(k,0)+v
        if d['loss'] is not None:
            for k,v in dict(total=d['loss'],**d['terms']).items():
                total[k]+=v
                count[k]+=1
                s['sums'][k]=s['sums'].get(k,0.)+v
                s['num'][k]=s['num'].get(k,0)+1
    s.update(trained=s['frames'],slot=s['slot']+1,memories=len(bank.items),
             tag=' + '.join(t[1]['tag'] for t in pair))
    terms={k:v/count[k] for k,v in total.items()}
    loss=terms.pop('total',None)
    s['last']=dict(loss=loss,terms=terms,norm=norm,routing=result[-1]['routing'],active=count['total'])
    if norm is not None:
        s['steps']+=1
        s['curve']=(s['curve']+[[s['steps'],loss,s['tag'],terms]])[-256:]


def train():
    m,ix,groups,plans_=plans()
    spec=manifest()
    SNAP.mkdir(exist_ok=True)
    pilot=read(WEB/'pilot.json')
    assert pilot['loss']==previous_weights() and pilot['arch']==VERSION and pilot['manifest']==ix['manifest']
    if not LAST.exists():
        smoke(plans_[0],m['dev'],ix,spec)
        torch.cuda.empty_cache()
    assert read(ROOT/'smoke.json')['source']==spec
    models=setup('cuda')
    net=models[0]
    # A resumed checkpoint can start directly with evaluation before backward().
    net.writer.fast=True
    opt=optimizer(net,'cuda')
    if LAST.exists():
        ck=torch.load(LAST,map_location='cpu',weights_only=True)
        assert ck['experiment']==spec
        s=ck['progress']
        net.load_state_dict(ck['model'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        bank=Memories('cuda',ck['memory'])
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['cuda'])
        del ck
    else:
        s=dict(arch=VERSION,scheme='V1.9',epoch=1,stage=1,device='cuda',steps=0,windows=0,
            frames=0,trained=0,total=40000,slot=0,params=sum(p.numel() for p in net.parameters() if p.requires_grad),sums={},counts={},
            num={},curve=[],preview=0,groups=dict(scale=0,expert=0),loss_weights=weights(),
            rates=RATES,seconds=0.,closed=0,memories=0)
        s['start']=mark(s)
        bank=Memories('cuda')
        save(RESULTS,[])
        save(ROOT/'origin.json',spec)
    checkpoint_check(s,bank,plans_)
    history=read(RESULTS)[:s['closed']]
    assert len(history)==s['closed']

    def persist():
        checkpoint_check(s,bank,plans_)
        atomic(LAST,dict(model=net.state_dict(),progress=s,experiment=spec,
                         optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state(),memory=bank.save()))

    def report(phase,**more):
        i=min(s['closed'],3)
        group=dict(id=i+1,frames=s['frames']-10000*i,total=10000,clips=groups[i]['clips'])
        save(WEB/'live.json',dict(s,group=group,phase=phase,means=means(s),updated=time.time(),**more))

    def interrupt():
        if EXIT.exists():
            persist()
            report('yield')
            raise SystemExit(75)

    def sample(ref,group,refstep):
        report('sample')
        dest=WEB/f'ref-{group}.json'
        if not dest.exists():
            preview(ref,m['dev'],dict(steps=refstep,closed=group-1,trained=group*10000),interrupt,dest)
        preview(net,m['dev'],s,interrupt)
        s.update(preview_group=group,preview_frames=s['frames'])

    if not LAST.exists():
        persist()
    print('START',s['frames'],s['steps'],s['closed'],flush=True)
    recent=deque(maxlen=40)
    while s['closed']<4:
        g=groups[s['closed']]
        group=g['id']
        report('train')
        interrupt()
        ref,refstep=reference(group)
        seq=plans_[s['closed']]
        with closing(prefetch(seq[s['slot']:])) as stream:
            for pair in seq[s['slot']:]:
                interrupt()
                tick=time.monotonic()
                result,norm,wait=step(models,opt,bank,pair,stream)
                record(s,pair,result,norm,bank)
                duration=time.monotonic()-tick
                recent.append((sum(b-a for k,e,epoch,a,b in pair),duration,wait))
                s['seconds']+=duration
                cnt,elapsed,lag=map(sum,zip(*recent))
                s['rate']=dict(fps=cnt/elapsed,wait_fraction=lag/elapsed,
                               peak_mib=torch.cuda.max_memory_allocated()//2**20)
                slot=s['slot']
                if slot in (1,8) or slot%64==0:
                    persist()
                report('train')
                interrupt()
                if slot in (1,128,256,384):
                    sample(ref,group,refstep)
                    report('train')
        assert not bank.items and s['frames']==group*10000
        persist()
        report('evaluate',dev_frames=0,dev_total=ix['quick_n'])
        base,r=paired(ref,net,m['dev'],ix,group,report,interrupt)
        row=summary(s,g,r)
        row.update(baseline=base,v17=read(Path('/v18/web/group-results.json'))[group-1]['baseline'],windows=len(seq)*2,writer_fast=net.writer.fast)
        atomic(SNAP/f'group-{group:03d}.pt',dict(model=net.state_dict(),
               progress={k:s[k] for k in ('steps','trained','arch','scheme')},group=group,
               manifest=ix['manifest']))
        sample(ref,group,refstep)
        del ref
        history.append(row)
        save(RESULTS,history)
        s.update(closed=group,slot=0,start=mark(s))
        persist()
        print('GROUP',group,s['frames'],s['steps'],r['lane_f1'],r['half'],r['direction'],flush=True)
    assert s['trained']==40000 and s['groups']==dict(scale=28780,expert=11220)
    report('done')
    print('DONE',s['frames'],s['steps'],flush=True)


if __name__=='__main__':
    train()
