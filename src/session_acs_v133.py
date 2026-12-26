"""Equal-budget Town15 rerun. V1.33 memory design with fixed split and controls."""
from collections import deque
from contextlib import closing
from pathlib import Path
import sys
import time
import cv2
import torch
from acs_v17 import serialize,restore
from acs_v113_loss import WEIGHTS
from delay_acs_v132 import CONFIG
from stream_acs_v133 import prefetch,step
from targets_acs_v133 import EXTRA
from metis_memory_v133 import SEED,setup,optimizer,RATES,ARCH as VERSION
from joint_acs_v131 import ROOT,read,save,digest
from train_acs_v131 import mark, record, means, summary, atomic, manifest
from test_acs_v132 import TRIAL, PUBLIC, dataset, chronology
from evaluate_acs_v133 import evaluate

LAST=TRIAL/'latest.pt'
SNAPS=TRIAL/'groups'
LIVE=PUBLIC/'live.json'
RESULTS=PUBLIC/'results.json'
STOP=TRIAL/'yield-request'
PROBE=PUBLIC/'smoke.json'
MILESTONES=(1,4,5,10,15,20,25,30,35,40,45)


class Memories:
    # Keep idle scenes off the GPU. The next window receives its exact state.
    def __init__(self,device,saved=None):
        self.device=device
        self.items=saved or {}

    def before(self,clip,a):
        pos,state=self.items.get(clip.e['sha'],(0,None))
        assert pos==a
        return None if a in clip.resets else restore(state,self.device)

    def after(self,clip,b,state):
        if b==clip.e['n']:
            self.items.pop(clip.e['sha'],None)
        else:
            self.items[clip.e['sha']]=(b,serialize(state))

    def save(self):
        return self.items


def signature():
    paths=['delay_acs_v132.py','session_acs_v133.py','evaluate_acs_v133.py',
           'metis_memory_v133.py','targets_acs_v133.py','stream_acs_v133.py',
           'prepare_acs_v133.py','test_acs_v133.py','parallel_acs_v133.py','train_acs_v133.py',
           'test_acs_v132.py','scope_acs_v131.py','acs_native_stream.py',
           'acs_clock.py','acs_v12_local.py','acs_v12_labels.py','evaluate_acs_v131.py',
           TRIAL/'hashes.json',ROOT/'extended/plan.json',ROOT/'groups/group-004.pt',
           ROOT/'extended/groups/group-045.pt']
    return dict(parent=manifest(),sources={str(k):digest(Path(k).read_bytes()) for k in paths},
                config=CONFIG)


def verify(s,bank,ix,db):
    assert s['arch']==VERSION and s['loss_weights']==dict(WEIGHTS,history=CONFIG['weight'],**EXTRA)
    assert s['rates']==RATES and 0<=s['closed']<=45 and s['epoch']==1
    start=ix['groups'][:s['closed']]
    count=sum(g['frames'] for g in start)
    positions={}
    if s['slot']:
        g=ix['groups'][s['closed']]
        order=chronology(g,db,ix)
        assert 0<s['slot']<=len(order)
        for pair in order[:s['slot']]:
            for _,e,_,a,b in pair:
                assert positions.get(e['sha'],0)==a
                count+=b-a
                if b<e['n']:
                    positions[e['sha']]=b
                else:
                    positions.pop(e['sha'],None)
    assert positions=={k:t for k,(t,_) in bank.items.items()}
    assert count==sum(s['groups'].values())==s['frames']==s['trained']


def smoke(ix,db,spec):
    # Disposable CUDA run and a serialized memory handoff before real updates.
    seq=chronology(ix['groups'][0],db,ix)
    first=seq[0]
    second=tuple(next(t for pair in seq[1:] for t in pair if t[0]==k) for k,*_ in first)
    net=setup('cuda')
    opt=optimizer(net,'cuda')
    bank=Memories('cuda')
    rows=[]
    with closing(prefetch([first,second],workers=2)) as stream:
        for pair in [first,second]:
            if STOP.exists():raise SystemExit(75)
            result,norm,_=step(net,opt,bank,pair,stream,'cuda',True)
            assert norm and all(r['loss'] is not None for r in result)
            assert len(bank.items)==2
            bank=Memories('cuda',bank.save())
            rows.extend(result)
    save(PROBE,dict(verified=spec,rows=rows,frames=sum(t[4] for t in second),
                    peak_mib=torch.cuda.max_memory_allocated()//2**20))
    print('SMOKE OK',norm,flush=True)


def train():
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    m,db,ix=dataset()
    pre=read(PUBLIC/'preflight.json')
    assert pre['manifest']==ix['manifest'] and pre['cfg']==CONFIG and pre['seed']==digest(SEED.read_bytes())
    assert pre['extra']==EXTRA and read(PUBLIC/'semantics.json')['done']==1853
    hashes=read(TRIAL/'hashes.json')
    spec=signature()
    SNAPS.mkdir(exist_ok=True)
    if not PROBE.is_file() or read(PROBE)['verified']!=spec:
        smoke(ix,db,spec)
        torch.cuda.empty_cache()
    net=setup('cuda')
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
        for group in opt.param_groups:
            group['fused']=True
            for p in group['params']:
                if 'step' in opt.state[p]:opt.state[p]['step']=opt.state[p]['step'].to('cuda')
        del ck
    else:
        bank=Memories('cuda')
        s=dict(arch=VERSION,scheme='Space-33',device='cuda',epoch=1,stage=1,steps=0,windows=0,
               frames=0,trained=0,total=ix['frames'],slot=0,params=sum(p.numel() for p in net.parameters() if p.requires_grad),
               sums={},counts={},num={},curve=[],groups=dict(scale=0,expert=0),loss_weights=dict(WEIGHTS,history=CONFIG['weight'],**EXTRA),
               rates=RATES,seconds=0.,closed=0,memories=0)
        s['start']=mark(s)
        assert s['params']==pre['params']
        save(TRIAL/'origin.json',spec)
        save(RESULTS,[])
    verify(s,bank,ix,db)
    saved=read(RESULTS)[:s['closed']]
    assert len(saved)==s['closed']
    recent=deque(maxlen=40)
    def report(phase,**extra):
        i=min(s['closed'],44)
        g=ix['groups'][i]
        group=dict(id=i+1,frames=s['frames']-sum(x['frames'] for x in ix['groups'][:i]),
                   total=g['frames'],clips=g['clips'])
        save(LIVE,dict(s,group=group,phase=phase,means=means(s),updated=time.time(),**extra))
    def persist():
        verify(s,bank,ix,db)
        atomic(LAST,dict(model=net.state_dict(),progress=s,experiment=spec,optimizer=opt.state_dict(),
                         memory=bank.save(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
    def interrupt():
        if STOP.exists():
            persist()
            report('yield')
            raise SystemExit(75)
    def evaluate_now(group):
        path=SNAPS/f'group-{group:03d}.pt' if group else TRIAL/'preview.pt'
        if not path.is_file():
            atomic(path,dict(model=net.state_dict(),group=group,
                   progress={k:s[k] for k in ('steps','trained','arch','scheme')},manifest=ix['manifest']))
        else:
            old=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            assert old['progress']['trained']==s['trained'] and old['manifest']==ix['manifest']
            assert all(torch.equal(v.cpu(),old['model'][k]) for k,v in net.state_dict().items())
        if group in MILESTONES or not group:
            return evaluate(net,m,group,s,interrupt,report,digest(path.read_bytes()))
        return {}
    if not LAST.exists():persist()
    print('START',s['frames'],s['steps'],flush=True)
    while s['closed']<45:
        g=ix['groups'][s['closed']]
        group=g['id']
        for tag in g['tags']:
            assert digest((ROOT/'labels'/(tag+'.json')).read_bytes())==hashes[tag]
        seq=chronology(g,db,ix)
        assert len(seq)==pre['updates'][group-1]
        report('train')
        interrupt()
        if group==1 and s['slot']==16 and not (PUBLIC/'review/t0/ready.json').exists():
            evaluate_now(0)
        if s['slot']<len(seq):
            with closing(prefetch(seq[s['slot']:])) as stream:
                for pair in seq[s['slot']:]:
                    interrupt()
                    start=time.monotonic()
                    result,norm,lag=step(net,opt,bank,pair,stream,'cuda')
                    record(s,pair,result,norm,bank)
                    elapsed=time.monotonic()-start
                    s['seconds']+=elapsed
                    recent.append((sum(b-a for _,_,_,a,b in pair),elapsed,lag))
                    cnt,dur,wait=map(sum,zip(*recent))
                    s['rate']=dict(fps=cnt/dur,wait_fraction=wait/dur,
                                   peak_mib=torch.cuda.max_memory_allocated()//2**20)
                    if s['slot'] in (1,8,16) or s['slot']%64==0:persist()
                    report('train')
                    interrupt()
                    if group==1 and s['slot']==16:
                        evaluate_now(0)
        assert not bank.items
        persist()
        metrics=evaluate_now(group)
        row=summary(s,g,metrics)
        row.update(windows=sum(map(len,seq)))
        saved.append(row)
        save(RESULTS,saved)
        s.update(closed=group,slot=0,start=mark(s))
        persist()
        print('GROUP',group,s['frames'],s['steps'],row['means']['total'],flush=True)
    assert s['frames']==440756 and len(saved)==45
    report('done')


if __name__=='__main__':
    assert sys.argv[1]=='cuda'
    train()
