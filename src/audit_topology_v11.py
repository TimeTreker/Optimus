"""Independent readout validation, original 5k replay and synchronized browser export."""
import base64
import copy
import gzip
import json
import multiprocessing as mp
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
import torch
from audit_topology_v5 import score,cm,compact,report,write,VIEW,BLANK
from audit_topology_v6 import check_points
from audit_topology_v8 import group_names,SCENARIOS
from diagnose_topology_v6 import EMPTY
from diagnose_topology_v9 import assigned
from refit_topology_v11 import readout,blend,load_stream,return_gate
from topology_v5_data import OUT,ROOT,Inputs,Targets,read,digest,atomic_json,MANIFEST

V10 = Path('/v10')
ARMS = ('steady','refit','strong','returning','brief')
PRIMARY = 'brief'


def init():
    global data,targets,template,samples
    torch.set_num_threads(1)
    data,targets = Inputs(),Targets()
    template = load_stream(data.cuts,OUT/'best.pt')
    samples = read(ROOT/'samples.json')


def prepare(g,y):
    cnt,state,v = score(g,y,True)
    hits,index,dist,_ = assigned(g,y['center'].numpy())
    assert len(hits)==cnt['half']
    inverse = {i:j for j,i in index.items()}
    v.update(tp=cnt['matched_lanes'],weight=g.get('recovery_weight',0.))
    for k,(l,item) in enumerate(zip(v['lanes'],g['lanes'])):
        ref = inverse.get(k)
        l.update(half=ref in hits,halfRef=ref if ref in hits else -1,held=item.get('held',False))
        if 'supported' in item:
            l['mask'] = sum(1<<j for j,b in enumerate(item.get('v11_support',item['supported'])) if b)
    return cnt,(hits,state[1]),v


def assess(c):
    counter = defaultdict(Counter)
    actions = defaultdict(Counter)
    auto,clear = copy.deepcopy(template),copy.deepcopy(template)
    frames,events,branches = [],[],{}
    for i,step,field,raw in data.clip(c):
        j = i%100
        s = samples[i]
        if j in (30,60):
            branches[j] = copy.deepcopy(clear)
        y = targets(i)
        photo = (Path(s['folder'])/s['files']['front']).read_bytes()
        assert photo.startswith(b'\xff\xd8') and photo.endswith(b'\xff\xd9')
        row = dict(frame=s['frame'],at=j,photo='data:image/jpeg;base64,'+base64.b64encode(photo).decode(),
                   ref=cm(y['center'].numpy()),links=np.argwhere((y['edges'].bool()&y['known']).numpy()).tolist())
        work = [('sensor',auto,-1),('visible',clear,-1)]
        work += [(str(k),v,j-k) for k,v in branches.items() if 0<=j-k<36]
        for mode,stream,d in work:
            groups = group_names(mode,d) if d>=0 else (['automatic'] if mode=='sensor' else [])
            block = 0<=d<20
            mask = None if mode=='sensor' else np.full((64,64),block)
            observation = EMPTY if block else raw
            p = stream.observe(step,BLANK if block else field,observation,occluded=mask)
            base,proposals = readout(stream,p,observation,stream.refit)
            main = blend(p,base,proposals)
            alt = blend(p,base,proposals,1.)
            brief = blend(p,base,proposals,.5*return_gate(stream))
            if mode=='sensor' or d>=26 or block:
                assert brief is base
            graphs = dict(steady=base,brief=brief,refit=main,strong=alt,returning=main if stream.reentry.weight else base)
            if block:
                assert not proposals and main is base and alt is base
            pack,cache = {},{}
            for key,g in graphs.items():
                if id(g) not in cache:
                    check_points(p,g)
                    cache[id(g)] = prepare(g,y)
                cnt,sets,v = cache[id(g)]
                if key=='steady':
                    initial = sets
                assert g['successors']==base['successors']
                changed = sum(a['center']!=b['center'] for a,b in zip(g['lanes'],base['lanes'],strict=True))
                for group in groups:
                    counter[group,key].update(cnt)
                    actions[group,key].update(changed=changed,lost=len(initial[0]-sets[0]),
                        added=len(sets[0]-initial[0]),lost_edges=len(initial[1]-sets[1]),added_edges=len(sets[1]-initial[1]))
                if key=='steady' or changed or any(sets[t]!=initial[t] for t in (0,1)):
                    pack[key] = v
                if key in (PRIMARY,'refit') and groups:
                    delta = [v[k]-pack['steady'][k] for k in ('tp','half','hits')]
                    if any(delta) or d==9 or (mode=='sensor' and j==50):
                        events.append(dict(clip=c,at=j,frame=s['frame'],mode=mode,phase=d-19,
                                           delta=delta,left='steady',right=key))
            row[mode] = pack
        frames.append(row)
    body = base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    name = f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    return dict(route=s['route'],weather=s['weather'],index=c,file=name),counter,actions,events


def replay():
    assert read(OUT/'check.json')['inputs']==read(V10/'check.json')['inputs']
    assert digest(OUT/'best.pt')==read(OUT/'training.json')['checkpoint']
    assert digest(V10/'calibration/point.pt')==read(V10/'calibration/training.json')['methods']['point']['checkpoint']
    old = read(V10/'combined/metrics.json')
    assert old['manifest']==MANIFEST
    clips,items,by_clip = [],[],[]
    counts,actions = defaultdict(Counter),defaultdict(Counter)
    with mp.get_context('fork').Pool(15,initializer=init) as pool:
        for i,(clip,stat,detail,events) in enumerate(pool.imap(assess,range(50)),1):
            clips.append(clip)
            items.extend(events)
            for k,v in stat.items():
                counts[k].update(v)
            for k,v in detail.items():
                actions[k].update(v)
            by_clip.append({s:{k:report(stat[s,k]) for k in ARMS} for s in SCENARIOS})
            if i%5==0:
                print('replay',i,'/50',flush=True)
    summary,details = {},{}
    for (group,k),cnt in counts.items():
        result = report(cnt)
        baseline = old['groups'][group]['steady']
        if k=='steady' or group in ('blackout','phase-9'):
            for field in ('tp','pred','target_lanes','half','target_edges','true_edges'):
                assert result[field]==baseline[field],(group,k,field,result[field],baseline[field])
        summary.setdefault(group,{})[k] = result
        details.setdefault(group,{})[k] = dict(actions[group,k])
    previous = OUT/'metrics.json'
    if previous.exists():
        prior = read(previous)
        for g,old_group in prior['groups'].items():
            for name,result in old_group.items():
                assert summary[g][name]==result
    for group in SCENARIOS:
        for k,v in summary[group].items():
            print(group,k,round(v['f1'],5),v['half'],v['true_edges'],round(v['successor_recall'],5))
    scorecard = dict(groups=summary,actions=details,by_clip=by_clip,checkpoint=digest(OUT/'best.pt'))
    atomic_json(OUT/'metrics.json',scorecard)
    atomic_json(OUT/'review.json',dict(clips=clips,events=items))


def check():
    init()
    early = load_stream(data.cuts,OUT/'best.pt',early_only=True)
    n = 0
    for c in (0,14,21,39):
        for outage in (False,True):
            a,b = copy.deepcopy(early),copy.deepcopy(template)
            for i,step,field,raw in data.clip(c):
                if i%100>=70:
                    break
                blocked = outage and 30<=i%100<50
                graph = EMPTY if blocked else raw
                image = BLANK if blocked else field
                mask = np.full((64,64),blocked) if outage else None
                live = a.step(step,image,graph,occluded=mask)
                p = b.observe(step,image,graph,occluded=mask)
                base,prop = readout(b,p,graph,b.refit)
                assert blend(p,base,prop,0.) is base
                offline = blend(p,base,prop,.5*return_gate(b))
                assert live['successors']==offline['successors']==base['successors']
                assert live['lanes']==offline['lanes']
                if blocked:
                    assert offline is base
                n += 1
    atomic_json(OUT/'check_live.json',dict(frames=n,streams=8))
    print('verified',n)


def export():
    payload = read(OUT/'review.json')
    metrics = read(OUT/'metrics.json')
    held = read(OUT/'held.json')
    training = read(OUT/'training.json')
    assert held['checkpoint']==metrics['checkpoint']==training['checkpoint']==digest(OUT/'best.pt')
    assert read(OUT/'check_live.json')['frames']==560 and len(payload['clips'])==50
    assert all((VIEW/c['file']).stat().st_size>1000 for c in payload['clips'])
    payload.update(metrics=metrics,held=held,training=training,primary=PRIMARY,key=digest(OUT/'metrics.json')[:12])
    html = Path('topology_v11.html').read_text()
    assert html.count('/*DATA*/null')==1
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(payload).replace('</','<\\/')))
    write(VIEW/'training.html',Path('training_v11.html').read_text())
    atomic_json(VIEW/'ready.json',dict(ready=True))
    print('exported',len(payload['events']),'events')


if __name__=='__main__':
    {'replay':replay,'export':export,'check':check}[sys.argv[1]]()
