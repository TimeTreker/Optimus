"""Continue the *same* model and optimizer after the fixed 40k comparison."""
from pathlib import Path
from collections import Counter,deque
import sys,time
import torch,cv2
from scope_acs_v131 import PLAN,BASE,PROOF,plan,schedule
from train_acs_v131 import (manifest,step,stream_for,optimizer,setup,ROOT,WEB,read,save,
    SNAP,mark,means,summary,Memories,EXIT,LAST,RESULTS,record,atomic,digest)
from evaluate_acs_v131 import cohort,group_report,DEST

TAIL=BASE/'latest.pt'
SNAPS=BASE/'groups'
ROWS=WEB/'extended-results.json'
LIVE=WEB/'extended-live.json'
CONTROL=SNAP/'group-004.pt'
MILESTONES=(5,10,15,20,25,30,35,40,45)


def chronology(g,db,info):
    entries=[db[t] for t in g['tags']]
    seq=schedule(entries,info['seed']+g['id'])
    assert len(seq)==g['updates'] and sum(e['n'] for e in entries)==g['frames']
    return seq


def verify(s,bank,db,info):
    assert s['arch']=='METIS-JOINT-31' and 4<=s['closed']<=45
    assert s['total']==info['frames']
    done=sum(g['frames'] for g in info['groups'][:s['closed']])
    state={}
    if s['slot']:
        g=info['groups'][s['closed']]
        seq=chronology(g,db,info)
        assert 0<s['slot']<=len(seq)
        for row in seq[:s['slot']]:
            for _,e,ep,a,b in row:
                assert state.get(e['sha'],0)==a
                done+=b-a
                if b<e['n']:state[e['sha']]=b
                else:state.pop(e['sha'],None)
    assert state=={k:b for k,(b,x) in bank.items.items()}
    assert done==s['trained']==s['frames']==sum(s['groups'].values())


def load(device,testing=False):
    m,db,info=plan()
    catalog=read(PLAN)
    assert all(catalog[k]==info[k] for k in ('manifest','seed','frames','excluded','reserved','isolated'))
    for a,b in zip(catalog['groups'],info['groups'],strict=True):
        assert all(a[k]==v for k,v in b.items())
    if not testing:
        ok=read(PROOF)
        assert ok['plan']==digest(PLAN.read_bytes()) and ok['frames']==400756
        assert all(digest(Path(f).read_bytes())==v for f,v in ok['sources'].items())
        assert read(WEB/'live.json')['phase']=='done' and read(RESULTS)[-1]['trained']==40000
    resume=TAIL.is_file() and not testing
    ck=torch.load(TAIL if resume else LAST,map_location='cpu',weights_only=True)
    assert ck['experiment']==manifest()
    s=ck['progress']
    net=setup(device)
    net.load_state_dict(ck['model'],strict=True)
    opt=optimizer(net,device)
    opt.load_state_dict(ck['optimizer'])
    for group in opt.param_groups:
        group['fused']=device=='cuda'
        for p in group['params']:
            if 'step' in opt.state[p]:opt.state[p]['step']=opt.state[p]['step'].to(device)
    s['device']=device
    if testing:return m,db,catalog,s,net,opt
    stamp={str(p):digest(Path(p).read_bytes()) for p in [
        PROOF,CONTROL,BASE/'separate.json','extend_acs_v131.py','evaluate_acs_v131.py']}
    if resume:
        assert ck['continuation']==stamp
    else:
        assert s['closed']==4 and s['trained']==40000 and not ck['memory'] and not s['slot']
        s['total']=catalog['frames']
        s['start']=mark(s)
        save(ROWS,[])
    bank=Memories(device,ck['memory'])
    verify(s,bank,db,catalog)
    torch.set_rng_state(ck['rng'])
    if ck['cuda'] is not None:torch.cuda.set_rng_state(ck['cuda'])
    return m,db,catalog,s,net,opt,bank,ck['experiment'],stamp


def benchmark(net,m,group,trained,interrupt,report,device):
    state=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    folder='e'+str(group)
    try:
        controls=dict(initial=setup(device,CONTROL).eval(),joint=net.eval())
        results={}
        def callback(split,n,total):
            report('evaluate',eval_group=group,cohort=split,dev_frames=n,dev_total=total)
        for name in (['quick','validation','blind','g4'] if group==45 else ['quick']):
            callback(name,0,None)
            results[name]=cohort(controls,device,m,folder,name,trained,interrupt,callback)
            if name in ('validation','blind','g4'):
                parts={t:set(ix) for t,ix in read(BASE/'separate.json').items()}
                dest=DEST/folder
                clips=read(dest/(name+'.json'))['clips']
                group_report(dest,name,clips,trained,parts)
            save(DEST/folder/(name+'-done.json'),dict(trained=trained))
        return results
    finally:
        net.train()
        torch.set_rng_state(state)
        torch.cuda.set_rng_state(gpu)


def train():
    device='cuda'
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    m,db,info,s,net,opt,bank,spec,stamp=load(device)
    SNAPS.mkdir(exist_ok=True)
    history=read(ROWS)[:s['closed']-4]
    assert len(history)==s['closed']-4
    recent=deque(maxlen=40)
    checks=read(PROOF)['labels']
    def persist():
        verify(s,bank,db,info)
        atomic(TAIL,dict(model=net.state_dict(),progress=s,experiment=spec,continuation=stamp,
            optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),memory=bank.save()))
    def report(phase,**more):
        i=min(s['closed'],44)
        g=info['groups'][i]
        group=dict(id=i+1,frames=s['frames']-sum(x['frames'] for x in info['groups'][:i]),total=g['frames'],clips=g['clips'])
        save(LIVE,dict(s,group=group,phase=phase,means=means(s),updated=time.time(),**more))
    def interrupt():
        if EXIT.exists():
            persist()
            report('yield')
            raise SystemExit(75)
    if not TAIL.is_file():persist()
    while s['closed']<45:
        g=info['groups'][s['closed']]
        for t in g['tags']:
            assert digest((ROOT/'labels'/(t+'.json')).read_bytes())==checks[t]
        group=g['id']
        report('train')
        interrupt()
        seq=chronology(g,db,info)
        if s['slot']<len(seq):
            with stream_for(seq[s['slot']:],device) as stream:
                for pair in seq[s['slot']:]:
                    interrupt()
                    start=time.monotonic()
                    result,norm,lag=step(net,opt,bank,pair,stream,device)
                    record(s,pair,result,norm,bank)
                    elapsed=time.monotonic()-start
                    s['seconds']+=elapsed
                    recent.append((sum(b-a for _,_,_,a,b in pair),elapsed,lag))
                    cnt,dur,wait=map(sum,zip(*recent))
                    s['rate']=dict(fps=cnt/dur,wait_fraction=wait/dur,peak_mib=torch.cuda.max_memory_allocated()//2**20)
                    if s['slot'] in (1,8) or s['slot']%64==0:persist()
                    report('train')
                    interrupt()
        assert not bank.items
        persist()
        atomic(SNAPS/f'group-{group:03d}.pt',dict(model=net.state_dict(),
            progress={k:s[k] for k in ('steps','trained','arch','scheme')},group=group,manifest=info['manifest']))
        r=benchmark(net,m,group,s['trained'],interrupt,report,device) if group in MILESTONES else {}
        row=summary(s,g,r)
        row.update(windows=sum(map(len,seq)))
        history.append(row)
        save(ROWS,history)
        s.update(closed=group,slot=0,start=mark(s))
        persist()
        print('GROUP',group,s['frames'],s['steps'],row['means'].get('total'),flush=True)
    assert s['trained']==440756 and len(history)==41
    report('done')


def test():
    torch.set_num_threads(10)
    m,db,info,s,net,opt=load('cpu',True)
    groups=info['groups'][4:]
    total=sum(len(chronology(g,db,info)) for g in groups)
    assert total==sum(g['updates'] for g in groups)
    pair=chronology(groups[0],db,info)[0]
    assert all((ROOT/'labels'/(e['tag']+'.json')).exists() for _,e,*_ in pair)
    bank=Memories('cpu')
    short=[(k,e,ep,a,min(b,a+2)) for k,e,ep,a,b in pair]
    with stream_for([short],'cpu') as stream:
        result,norm,_=step(net,opt,bank,short,stream,'cpu',True)
    assert norm and len(bank.items)==2
    d=dict(status='passed',steps=total,test_frames=4,optimizer_from=s['trained'],norm=norm)
    save(WEB/'extended-smoke.json',d)
    print('PASS',d,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:train()
