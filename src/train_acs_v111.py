"""Continue from the read-only V1.10 locked model, one disjoint four-group pass."""
from collections import Counter,deque
from contextlib import closing
from pathlib import Path
import time
import cv2
import torch
from acs_staged import WEB,ROOT,read,save,amp,digest
from acs_v17 import Memories,prefetch,attach_packet
from train_acs_v110 import plans,SNAP,EXIT,atomic
from acs_v111 import FIXED,setup,losses,RATE,WEIGHTS
from acs_v111_review import BASE,evaluate,augment

LAST=ROOT/'latest.pt'
RESULTS=WEB/'group-results.json'


def checkpoint_check(s,bank,plans):
    assert s['scheme']=='V1.11' and s['steps']*2==s['windows']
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


def source():
    return dict(locked_sha=digest(FIXED.read_bytes()),rates=RATE,weights=WEIGHTS,
                code={k:digest(Path(k).read_bytes()) for k in ['acs_v111.py','train_acs_v111.py',
                    'acs_v111_review.py','acs_v110.py','acs_v110_evidence.py','acs_v17.py']},
                manifest=read(WEB/'groups-10k.json')['manifest'])


def step(net,head,opt,bank,pair,stream):
    opt.zero_grad(set_to_none=True)
    sums=Counter()
    totals=Counter()
    wait=0.
    for (_,e,epoch,a,b) in pair:
        clip,x,y,batch,lag=next(stream)
        assert (a,b,e['sha'],epoch)==(x,y,clip.e['sha'],1)
        wait+=lag
        raw=batch[0]
        attach_packet(e,raw)
        with torch.no_grad(),amp('cuda'):out=net(raw,bank.before(clip,a))
        bank.after(clip,b,out['state'])
        with amp('cuda'):
            pred=head(out)
            loss,terms,stats=losses(pred,batch[-1],out['available'])
        (loss*.5).backward()
        sums.update({k:float(t.detach())/2 for k,t in dict(total=loss,**terms).items()})
        totals.update({k:int(t) for k,t in stats.items()})
        del raw,batch,pred,out,terms,loss
    norm=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    torch.cuda.synchronize()
    return dict(sums),dict(totals),float(norm),wait


def make():
    net,head=setup('cuda')
    opt=torch.optim.AdamW(head.parameters(),lr=RATE,weight_decay=.005,fused=True)
    return net,head,opt


def smoke(plan,dev,ix,spec):
    net,head,opt=make()
    bank=Memories('cuda')
    first=plan[0]
    second=tuple(next(t for pair in plan[1:] for t in pair if t[0]==k) for k,*_ in first)
    def stop():
        if EXIT.exists():raise SystemExit(75)
    with closing(prefetch([first,second],workers=2)) as stream:
        for pair in (first,second):
            stop()
            terms,counts,norm,_=step(net,head,opt,bank,pair,stream)
            assert all(p.grad is None for p in net.parameters())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
            assert norm>0 and head.line[-1].weight.grad.norm()>0 and head.obstacle[-1].weight.grad.norm()>0
        bank=Memories('cuda',bank.save())
        assert len(bank.items)==2
    results,extra=evaluate(net,head,dev,ix,1,lambda *a,**kw:None,stop,True)
    save(ROOT/'smoke.json',dict(source=spec,terms=terms,stats=counts,norm=norm,
            frames=sum(b-a for pair in (first,second) for _,_,_,a,b in pair),
            dev=results['overall'],extra=extra))
    print('SMOKE PASS',terms,counts,flush=True)


def train():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    m,ix,groups,seqs=plans()
    spec=source()
    assert read(ROOT/'tested.json')==spec and read(WEB/'reference.json')['scores']['overall']['road_bad']==200
    SNAP.mkdir(exist_ok=True)
    if not LAST.exists():
        smoke(seqs[0],m['dev'],ix,spec)
        torch.cuda.empty_cache()
    assert read(ROOT/'smoke.json')['source']==spec
    net,head,opt=make()
    if LAST.exists():
        ck=torch.load(LAST,map_location='cpu',weights_only=True)
        assert ck['source']==spec
        head.load_state_dict(ck['head'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        s=ck['progress']
        bank=Memories('cuda',ck['memory'])
        del ck
    else:
        s=dict(scheme='V1.11',frames=0,trained=0,closed=0,steps=0,windows=0,slot=0,groups={'scale':0,'expert':0},
          seconds=0.,seconds_here=0.,sums={},here={},counts={},curve=[],params=sum(p.numel() for p in head.parameters()),
          rate=dict(fps=0.,peak_mib=0),last={},group=groups[0])
        bank=Memories('cuda')
        save(ROOT/'source.json',spec)
        save(RESULTS,[])
    hist=read(RESULTS)[:s['closed']]
    assert len(hist)==s['closed']
    checkpoint_check(s,bank,seqs)
    print('START',s['frames'],s['steps'],s['params'],flush=True)
    recent=deque(maxlen=40)
    def report(phase,**extra):
        means={k:v/max(1,s['steps']) for k,v in s['sums'].items()}
        save(WEB/'live.json',dict(s,phase=phase,means=means,updated=time.time(),**extra))
    def persist():
        checkpoint_check(s,bank,seqs)
        atomic(LAST,dict(source=spec,head=head.state_dict(),optimizer=opt.state_dict(),progress=s,memory=bank.save()))
    def interrupt():
        if EXIT.exists():
            persist()
            report('yield')
            raise SystemExit(75)
    for g,seq in zip(groups[s['closed']:],seqs[s['closed']:]):
        j=g['id']
        s['group']=g
        report('train')
        remaining=seq[s['slot']:]
        if remaining:
            with closing(prefetch(remaining,workers=4)) as stream:
                for pair in remaining:
                    interrupt()
                    start=time.monotonic()
                    terms,stats,norm,wait=step(net,head,opt,bank,pair,stream)
                    dt=time.monotonic()-start
                    n=sum(t[4]-t[3] for t in pair)
                    for _,e,_,a,b in pair:s['groups'][e['name']]+=b-a
                    recent.append((n,dt,wait))
                    count,elapsed,lag=map(sum,zip(*recent))
                    s['rate']=dict(fps=count/elapsed,wait_fraction=lag/elapsed,
                                  peak_mib=torch.cuda.max_memory_allocated()//2**20)
                    for k in ('frames','trained'):s[k]+=n
                    for k in ('seconds','seconds_here'):s[k]+=dt
                    for k in ('steps','slot'):s[k]+=1
                    for k in ('sums','here'):s[k]=dict(Counter(s[k])+Counter(terms))
                    s['windows']+=2
                    s['counts']=dict(Counter(s['counts'])+Counter(stats))
                    s['last']=dict(norm=norm,terms=terms)
                    s['curve']=(s['curve']+[[s['steps'],terms['total'],j,terms]])[-256:]
                    if s['slot'] in (1,8) or s['slot']%64==0:persist()
                    report('train')
        assert not bank.items and s['frames']==j*10000 and s['slot']==len(seq)
        persist()
        results,extra=evaluate(net,head,m['dev'],ix,j,report,interrupt)
        row=dict(group=j,means={k:v/len(seq) for k,v in s['here'].items()},steps=s['steps'],
            frames=10000,trained=s['trained'],seconds=s['seconds_here'],metrics=results,extra=extra)
        atomic(SNAP/f'group-{j:03d}.pt',dict(head=head.state_dict(),source=spec,
               progress={k:s[k] for k in ('steps','trained','scheme')}))
        hist.append(row)
        save(RESULTS,hist)
        s.update(closed=j,slot=0,here={},seconds_here=0.)
        persist()
        print('GROUP',j,s['steps'],row['means'],extra['overall'],flush=True)
    assert s['trained']==40000 and s['groups']==dict(scale=28780,expert=11220) and s['steps']==2033
    report('done')
    print('DONE',s['frames'],s['steps'],flush=True)


if __name__=='__main__':train()
