"""Continue the V1.6 optimizer exactly once over disjoint remaining whole clips."""
from collections import Counter,deque
from pathlib import Path
import time
import torch
from acs_shards import validate,grouped_order
from train_acs_v16 import (ROOT,WEB,VERSION,attach,signature,amp,update,save,read,inputs,
                           LAST,EXIT,protocol,setup,optimizer,weights,digest,atomic,restore,
                           serialize,Stream,parallel,tracks,spatial,map_score,metrics)
from acs_staged_review import camera_files
from acs_v16_display import pack,context

FIRST=Path('/first')
SNAP=ROOT/'groups'
RESULTS=WEB/'group-results.json'


def verify_first(ck,spec,index):
    s=ck['progress']
    assert s['arch']==VERSION and s['epoch']==s['stage']==1
    assert s['trained']==s['frames']==10000 and s['steps']==1018
    assert s['offset']==0 and s['slot']==len(index['groups'][0]['tags']) and ck['memory'] is None
    assert s['loss_weights']==weights()
    first_spec=ck['source']
    assert set(first_spec)==set(spec)
    for name,value in first_spec.items():
        if name==str(ROOT/'catalog.json'):
            prev=FIRST/'catalog.json'
            assert digest(prev.read_bytes())==value
            full=read(ROOT/'catalog.json')['items']
            assert all(full[k]==v for k,v in read(prev)['items'].items())
        else:
            assert spec[name]==value,name


def check_cursor(s,jobs,bounds):
    assert s['total']==444877 and s['epoch']==s['stage']==1 and s['arch']==VERSION
    assert sum(e['n'] for e in jobs[:s['slot']])+s['offset']==s['frames']==s['trained']
    assert s['frames']==sum(s['groups'].values())<=s['total']
    assert 1<=s['closed']<=45
    assert bounds[s['closed']-1]<=s['frames']<=bounds[min(44,s['closed'])]


def means(s):
    return {k:v/s['num'][k] for k,v in s['sums'].items() if s['num'][k]}


def mark(s):
    return {k:dict(s[k]) if k in ('num','sums','groups') else s[k]
            for k in ('num','sums','groups','seconds','steps')}


def summary(s,g,metrics):
    start=s['start']
    def delta(k):
        return {v:n-start[k].get(v,0) for v,n in s[k].items()}
    ns=delta('num')
    assert delta('groups')=={k:g[k] for k in ('scale','expert')}
    return dict(group=g['id'],frames=g['frames'],trained=s['trained'],steps=s['steps'],
                updates=s['steps']-start['steps'],seconds=s['seconds']-start['seconds'],
                means={k:v/ns[k] for k,v in delta('sums').items() if ns[k]},metrics=metrics)


@torch.inference_mode()
def evaluate(net,dev,index,report,interrupt,device='cuda',limit=None):
    entries={e['tag']:e for e in dev}
    c=Counter()
    net.eval()
    rows=[]
    try:
        for tag in index['quick']:
            e=entries[tag]
            clip=Stream(e,0)
            state=None
            for a,b,batch in clip.batches(n=10 if limit is None else limit,learn=False):
                interrupt()
                raw,_,_,_,labels=batch
                attach(e,raw)
                with amp(device):
                    out=net(raw,state,auxiliary=True)
                state=out['state']
                spatial(c,out,labels,raw)
                c.update(n=b-a,available=int(out['available'].sum()))
                for j,f in enumerate(raw[0]):
                    lanes,links,_=tracks(net,out,j)
                    score=Counter()
                    map_score(score,lanes,links,labels,j)
                    rows.append(dict(tag=tag,frame=f.frame,index=f.index,stats=dict(score)))
                    c.update(score)
                report('evaluate',dev_frames=c['n'],dev_total=index['quick_n'])
                if limit:
                    break
            if limit:
                break
        result=metrics(c)
        result.pop('chart_iou')
        result.update(proposals=c['proposals'],matches=c['matches'])
        assert c['n']==len(rows)==(limit or index['quick_n'])
        return result,rows
    finally:
        net.train()


@torch.inference_mode()
def preview(net,dev,s,interrupt):
    entry=next(e for e in dev if e['tag']=='dev-308')
    clip=Stream(entry,0)
    state=None
    data=[]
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
            images=pack(net,out,labels,raw,clip,False)
            for j,(r,f) in enumerate(zip(images,raw[0])):
                camera_files(clip,f)
                r.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),
                         prior=context(f))
            data.extend(images)
        assert len(data)==40
        save(WEB/'preview.json',dict(tag=entry['tag'],step=s['steps'],rows=data))
        s['preview']=s['steps']
    finally:
        net.train()


def train():
    m,_=protocol()
    inputs()
    ix=validate(m,read(WEB/'groups-10k.json'))
    jobs,groups=grouped_order(m,ix,1)
    bounds=[sum(g['frames'] for g in groups[:k]) for k in range(1,len(groups)+1)]
    spec=signature()
    origin=digest((FIRST/'latest.pt').read_bytes())
    manifest=dict(source=spec,first=origin,trainer=digest(Path(__file__).read_bytes()),
                  split=digest(Path('acs_shards.py').read_bytes()))
    SNAP.mkdir(exist_ok=True)
    models=setup('cuda')
    net=models[0]
    opt=optimizer(net,'cuda')
    resume=LAST.exists()
    ck=torch.load(LAST if resume else FIRST/'latest.pt',map_location='cpu',weights_only=True)
    s=ck['progress']
    first=read(FIRST/'web/comparison.json')
    assert not first['control_differences'] and first['tags']==ix['quick']
    if resume:
        assert ck['experiment']==manifest
    else:
        verify_first(ck,spec,ix)
        s.update(total=bounds[-1],closed=1,start=mark(s))
        initial=dict(group=1,frames=10000,trained=10000,steps=s['steps'],updates=s['steps'],
                     seconds=s['seconds'],means=means(s),metrics=first['arms']['V1.6'])
        save(RESULTS,[initial])
        save(ROOT/'origin.json',manifest)
    check_cursor(s,jobs,bounds)
    history=read(RESULTS)[:s['closed']]
    assert len(history)==s['closed'] and history[-1]['trained']==bounds[s['closed']-1]
    net.load_state_dict(ck['model'],strict=True)
    opt.load_state_dict(ck['optimizer'])
    torch.set_rng_state(ck['rng'])
    torch.cuda.set_rng_state(ck['cuda'])
    state=restore(ck['memory'],'cuda')
    assert bool(s['offset'])==(state is not None)
    del ck

    def persist():
        check_cursor(s,jobs,bounds)
        atomic(LAST,dict(model=net.state_dict(),progress=s,experiment=manifest,
                         optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state(),memory=serialize(state)))
    def report(phase,**more):
        i=min(s['closed'],44)
        done=s['frames']-(bounds[i]-groups[i]['frames'])
        group=dict(id=i+1,frames=done,total=groups[i]['frames'],clips=groups[i]['clips'])
        save(WEB/'live.json',dict(s,group=group,phase=phase,means=means(s),updated=time.time(),**more))
    def interrupt():
        if EXIT.exists():
            persist()
            report('yield')
            raise SystemExit(75)
    def close():
        g=groups[s['closed']]
        assert state is None and s['offset']==0 and s['frames']==bounds[g['id']-1]
        persist()
        report('evaluate',dev_frames=0,dev_total=ix['quick_n'])
        r,rows=evaluate(net,m['dev'],ix,report,interrupt)
        assert all(r[k]==history[0]['metrics'][k] for k in ('n','lanes','edges'))
        row=summary(s,g,r)
        save(WEB/f"group-{g['id']:03d}-frames.json",rows)
        atomic(SNAP/f"group-{g['id']:03d}.pt",dict(model=net.state_dict(),
               progress={k:s[k] for k in ('steps','trained','arch')},group=g['id'],manifest=ix['manifest']))
        report('sample')
        preview(net,m['dev'],s,interrupt)
        history.append(row)
        save(RESULTS,history)
        s.update(closed=g['id'],start=mark(s))
        persist()
        print('GROUP',g['id'],s['frames'],s['steps'],r['lane_f1'],r['half'],r['correct'],flush=True)
        report('train')

    if not resume:
        persist()
    report('train')
    print('RESUME',s['frames'],s['steps'],s['slot'],s['closed'],flush=True)
    recent=deque(maxlen=64)
    if s['closed']<45 and s['frames']==bounds[s['closed']]:
        close()
    if s['slot']<len(jobs):
        tick=time.monotonic()
        for i,clip,a,b,batch,stall in parallel(jobs,1,s['slot'],s['offset'],True,workers=3):
            interrupt()
            assert (i,a)==(s['slot'],s['offset']) and jobs[i]['sha']==clip.e['sha']
            attach(clip.e,batch[0])
            state,d=update(models,opt,clip,batch,state,'cuda',1,s['steps']%256==0)
            duration=time.monotonic()-tick
            recent.append((b-a,duration,stall))
            s['seconds']+=duration
            cnt,elapsed,wait=map(sum,zip(*recent))
            s['rate']=dict(fps=cnt/elapsed,wait_fraction=wait/elapsed,
                           peak_mib=torch.cuda.max_memory_allocated()//2**20)
            s['frames']+=b-a
            s['trained']=s['frames']
            s['groups'][clip.e['name']]+=b-a
            s.update(last=d,tag=clip.e['tag'],offset=b)
            if b==clip.e['n']:
                state=None
                s.update(slot=i+1,offset=0)
            for k,v in d['counts'].items():
                s['counts'][k]=s['counts'].get(k,0)+v
            if d['loss'] is not None:
                s['steps']+=1
                for k,v in dict(total=d['loss'],**d['terms']).items():
                    s['sums'][k]=s['sums'].get(k,0.)+v
                    s['num'][k]=s['num'].get(k,0)+1
                s['curve']=(s['curve']+[[s['steps'],d['loss'],clip.e['name'],d['terms']]])[-256:]
            if s['frames']==bounds[s['closed']]:
                close()
            else:
                if s['steps']%512==0 or s['steps']==1024:
                    report('sample')
                    preview(net,m['dev'],s,interrupt)
                if s['steps']%128==0:
                    persist()
                report('train')
            interrupt()
            tick=time.monotonic()
    assert s['frames']==s['total']==444877 and s['closed']==45
    assert s['slot']==1811 and s['groups']==dict(scale=321046,expert=123831)
    report('done')
    print('DONE',s['frames'],s['steps'])


if __name__=='__main__':
    train()
