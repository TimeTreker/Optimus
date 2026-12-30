"""Descriptive paired comparisons, never used for training or model selection."""
import json
import sys
from pathlib import Path
import numpy as np
from route_acs_v153 import atomic

ROOT=Path('/out56/web')
MODELS=('v154','v155','mean','v156')


def paired(routes):
    # The same 43 chronological clips are scored at the same frames. Report
    # equal-clip deltas separately from frame-pooled scores and keep zero ties.
    rng=np.random.default_rng(156)
    assert len(routes)==43
    comparison={}
    for key in ('ade','speed','lateral','heading','curvature','p95'):
        comparison[key]={}
        for b in ('v154','v155','mean','cv'):
            d=np.array([r['v156'][key]-r[b][key] for r in routes.values()
                        if r['v156'][key] is not None and r[b][key] is not None])
            if not len(d):
                continue
            index=rng.integers(len(d),size=(10000,len(d)))
            assert np.isfinite(d).all()
            lo,hi=np.quantile(d[index].mean(axis=1),[.025,.975])
            comparison[key][b]=dict(fewer=int((d<0).sum()),more=int((d>0).sum()),
                   equal=int((d==0).sum()),delta=float(d.mean()),interval=[float(lo),float(hi)])
    return comparison


def cycles(v,k):
    t=json.loads((ROOT/v/(k+'.json')).read_text())
    q=t['rows']
    drive=[p for p in q if 'x1' in p]
    first=drive[0]
    history=[]
    for p in drive:
        action='throttle' if p['throttle'] else ('brake' if p['brake'] else 'coast')
        if not history or history[-1]['command']!=action:
            history.append(dict(t=p['t'],command=action,x1=p['x1'],ticks=0))
        history[-1]['ticks']+=1
    # Measured distance from identical starting coordinates, not wall time.
    # After departure CARLA may choose another nearest road. Stop at first crossing.
    pt={}
    for d in (1,3,5,8,10,13,16,20,25,30):
        r=next((p for p in drive if p['traveled']>=d),None)
        if not r or t['stats']['cross'] is not None and r['t']>t['stats']['cross']:
            break
        epoch=[p for p in drive if p['t']<=r['t'] and p['t']>r['t']-1]
        valid=[p['tangent'] for p in epoch if 'tangent' in p]
        pt[str(d)]=dict(t=r['t'],xte=r['lateral'],heading=r['heading'],v=r['speed'],
                 tangent=float(np.mean(valid)) if valid else None,
                 steer=float(np.mean([p['steer'] for p in epoch])),wheel=r['wheel'])
    return dict(first=first,commands=history[:6],milestones=pt)


def axes(group,expected):
    # Use exactly the complete-label rows behind ADE. Report x and y
    # separately, including errors at each forecast horizon.
    docs=sorted((ROOT.parent/'offline').glob(group+'-*.npz'))
    bags={key:[] for key in MODELS}
    speed=[]
    for doc in docs:
        with np.load(doc) as pack:
            ok=pack['valid'].all(axis=1)
            speed.extend(pack['speed'][ok])
            for key in MODELS:
                bags[key].append((pack[key]-pack['y'])[ok].astype('float64'))
    summary={}
    for key,arr in bags.items():
        delta=np.concatenate(arr)
        assert len(delta)==expected[key]['full']
        assert abs(float(np.linalg.norm(delta,axis=-1).mean())-expected[key]['ade'])<2.e-6
        x,y=delta[:,:,0],-delta[:,:,1]
        values={}
        for name,mask in (('all',np.ones(len(speed),dtype=bool)),('slow',np.array(speed)<.45),
                          ('moving',np.array(speed)>=.45)):
            if mask.any():
                values[name]=dict(n=int(mask.sum()),x=float(np.abs(x[mask]).mean()),right=float(np.abs(y[mask]).mean()),
                   forward_bias=float(x[mask].mean()),right_bias=float(y[mask].mean()),
                   x_time=np.abs(x[mask]).mean(axis=0).tolist(),right_time=np.abs(y[mask]).mean(axis=0).tolist())
        summary[key]=values
    return summary


def low_speed(group):
    # Count adjacent low-speed readings and the gap in support for
    # post-reset, stationary observations. No changes to model or controller.
    files=sorted((ROOT.parent/'offline').glob(group+'-*.npz'))
    details=[]
    longest=0
    for f in files:
        with np.load(f) as z:
            low=(z['speed']<.45)&z['valid'][:,1]
            y=z['y'][:,1,0]
            seq=0
            for i in range(len(low)):
                seq=seq+1 if low[i] else 0
                longest=max(seq,longest)
                if low[i]:
                    details.append([i,y[i],z['speed'][i],*(z[key][i,1,0] for key in MODELS)])
    table=dict(clips=len(files),longest=longest)
    if details:
        t=np.asarray(details)
        for name,mask in [('low',t[:,0]>=0),('start',t[:,1]>=.5),
                          ('below',t[:,1]<.5),('established',t[:,0]>0),
                          ('still_after_first',(t[:,0]>0)&(t[:,2]<.05))]:
            rows=t[mask]
            if len(rows):
                table[name]=dict(n=len(rows),mean=float(rows[:,1].mean()),first=int((rows[:,0]==0).sum()),
                    by_model={v:dict(mean=float(rows[:,i+3].mean()),low=int((rows[:,i+3]<.35).sum()),
                         above_launch_gap=int(((rows[:,i+3]-rows[:,2])>.45).sum())) for i,v in enumerate(MODELS)})
    return table


def run():
    ev=json.loads((ROOT/'eval.json').read_bytes())
    assert ev['complete'] and ev['frames']==9598
    j=json.loads((ROOT/'joint.json').read_bytes())
    train=[]
    for epoch in sorted({p['epoch'] for p in j['steps']}):
        q=[p for p in j['steps'] if p['epoch']==epoch]
        train.append(dict(epoch=epoch,windows=len(q),n=6*len(q),
                   mean=float(np.mean([p['loss'] for p in q])),
                   components={k:float(np.mean([p['parts'][k] for p in q])) for k in j['weights']}))
    out=dict(train=train,low_speed={k:low_speed(k) for k in ('dev','new','old','long')},
             axes={name:axes(name,ev['groups'][name]) for name in ('dev','new','long','old')},
             comparisons=paired(ev['routes']))
    if 'offline' in sys.argv:
        atomic(ROOT/'paired.json',out)
        return
    out['controls']={v:{k:cycles(v,k) for k in ('drive06','rolling06','drive07','rolling07')} for v in MODELS}
    atomic(ROOT/'scorecard.json',out)
    print('completed paired diagnostics',len(ev['routes']),train)


if __name__=='__main__':
    run()
