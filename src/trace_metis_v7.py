"""Replay the predeclared F failures. This diagnostic is never loaded by the model."""
from pathlib import Path
from collections import Counter
import multiprocessing as mp
import sys
import numpy as np
import torch
import cache_metis_head_map as cache
import metis_head_fusion as fusion
from diagnose_metis_v6 import support
from metis_map_v6 import transport, LOW, HIGH
from metis_v2 import relative
from refit_topology_v11 import align
from decode_metis_v6 import infer, geometry, merge, decode, revisit
from score_metis_head_b import inputs, failure, endpoints
from score_metis_v2 import measure
from train_metis_head_b import OUT, groups, read, atomic_json, digest

ROOT=Path('/seven')
WEB=ROOT/'viewer'
V6=cache.v6


def pair(ok,u,v):
    a,b=ok[:,u],ok[:,v]
    return (a.sum(0)*b.sum(0)>(a&b).sum(0))


def gaps(q,y,pos):
    """Minimize the larger ordered distance of two distinct lanes, per directed edge."""
    u,v=np.where(pos)
    if len(q)<2 or not len(u):
        return None
    d=np.linalg.norm(q[:,None]-y,axis=-1).mean(-1)
    idx=np.argsort(d,axis=0,kind='stable')[:2]
    a,b=idx[:,u],idx[:,v]
    val=np.maximum(d[a[:,:,None],u[:,None]],d[b.T,v[:,None]][None])
    val[a[:,:,None]==b.T[None]]=np.inf
    i,k,j=np.unravel_index(val.argmin(),val.shape)
    return [float(val[i,k,j]),int(u[k]),int(v[k]),int(a[i,k]),int(b[j,k])]


def after_merge(s,pose,pred,mask):
    # Mirror the production merge up to (but excluding) age/length filtering.
    gain,radius,cut,_,_=mask
    start,shift,trust,prob=pred
    q=(start+gain*shift).clip(LOW,HIGH).astype('f4')
    gap,cos=geometry(q)
    links=s.links.copy()
    if cut:
        links &= (prob>=cut)&(cos>-.15)&(gap<2.7)
        links |= (prob>=max(.6,cut))&(gap<1.2)&(cos>.5)&~s.links.T&~np.eye(len(q),dtype=bool)
    score=trust+.18*s.conf+.04*np.minimum(s.streak,6)/6.+.04*(links.any(1)|links.any(0))
    keep,_=merge(q,links,score,radius)
    return q,keep


def target(idx):
    count,geom,links,frame=arrays
    n=int(count[idx])
    known,pos=links[idx,:,:n,:n].astype(bool)
    return (geom[idx,:n,0].astype('f4'),known,pos&known),int(frame[idx])


def examine(bank,raw,row,begin,frozen,poses):
    j=row['at']
    a=j-10
    s=bank[-1]
    assert np.allclose(s.pose,poses[a])
    final=poses[j]
    y0,frame=target(begin+j)
    y,_,pos=y0
    assert frame==row['frame'] and int(pos.sum())==row['target']>0
    u,v=np.where(pos)
    history=[]
    for offset,h in enumerate(bank):
        t=a-len(bank)+offset+1
        if s.pose[0]-h.pose[0]>3.0001:
            continue
        # Compare historical predictions against the *same* terminal reference, offline only.
        motion=relative(h.pose,final)
        direct=h.q[:h.count]+h.diff[:h.count]
        projected=align(direct,motion)
        hull=support(projected,y)
        xy=align(raw[t],motion)
        stage=transport(h,final)[0][:h.count]
        (hy,_,hp),fid=target(begin+t)
        # Independent check for change of visible extent between source and destination.
        transported=align(hy,motion)
        aligned=support(transported,y)
        dist=np.linalg.norm(direct[:,None]-hy,axis=-1).mean(-1)
        near=(dist<=1.)@aligned
        related=bool(pair(near,u,v).any())
        history.append(dict(at=t,frame=fid,dt=round(float(h.pose[0]-s.pose[0]),3),
            observed=len(direct),overlap=bool(pair(hull,u,v).any()),native=related,
            raw=gaps(xy,y,pos),direct=gaps(projected,y,pos),crop=gaps(stage,y,pos),
            map=gaps(align(h.q,motion),y,pos)))
    steps=[]
    for t in range(a+1,j+1):
        pose=poses[t]
        assert pose[0]>s.pose[0]
        pred=infer(V6.model,s,pose)
        q,keep=after_merge(s,pose,pred,cache.mask)
        base=decode(s,pose,pred,[],[*cache.mask[:3],1.,cache.mask[4]])
        end=decode(s,pose,pred,revisit(bank,pose),cache.mask)
        test=keep[(pred[2][keep]>=cache.mask[4])&((pose[0]-s.seen[keep])<=2.1001)&
                  (np.linalg.norm(q[keep,0]-q[keep,-1],axis=1)>1.)]
        assert np.array_equal(test,base.sources)
        rigid=align(s.q,relative(s.pose,pose))
        (z,_,p),fid=target(begin+t)
        stages=[rigid,pred[0],q,q[keep],base.q,end.q]
        steps.append(dict(at=t,frame=fid,dt=round(float(pose[0]-s.pose[0]),3),
                          n=[len(r) for r in stages],links=int(p.sum()),
                          gap=[gaps(r,z,p) for r in stages]))
    guard,f=frozen
    assert np.allclose(guard.q,end.q,atol=1.e-5,rtol=0) and np.array_equal(guard.links,end.links)
    for k,out in [('guard',guard),('fusion',f)]:
        c,assoc=measure(out.q,out.links,np.arange(len(out.q)),*y0)
        endpoints(c,assoc[-1],pos)
        assert failure(out.q,y0,c)==row['causes'][k]
    assert abs(steps[-1]['dt']-1.)<.01
    fgap=gaps(f.q,y,pos)
    hit=lambda r:r is not None and r[0]<=1.
    assert not hit(fgap)
    # Last successful stage for any reference edge in this window, not a causal claim.
    last=steps[-1]['gap']
    checks=[('fusion',hit(last[5])),('revisit',hit(last[4])),('expire',hit(last[3])),
            ('merge',hit(last[2])),('adjust',hit(last[1])),('crop',hit(last[0])),
            ('anchor',hit(history[-1]['direct']) or hit(history[-1]['raw'])),
            ('history',any(hit(r[k]) for r in history for k in ('direct','map','raw','crop'))),
            ('extent',any(r['native'] or r['overlap'] for r in history))]
    reason=next((k for k,v in checks if v),'absent')
    return dict(clip=row['clip'],at=j,frame=frame,target=row['target'],anchor=a,
                reason=reason,history=history,steps=steps,f=fgap)


def trace(job):
    entry,tag,windows=job
    with np.load(OUT/'predictions'/(tag+'.npz')) as f:
        obs={k:f[k] for k in ('normal','latent','ids','pose','30','latent30')}
    frozen=fusion.applications('held',entry['index'],obs,policy,models)
    assert np.array_equal(obs['ids'],np.arange(entry['begin'],entry['end']))
    requested={r['at']-10:r for r in windows}
    live=V6.five.Evaluation()
    raw,bank,results=[],[],[]
    for j,(i,_,x) in enumerate(V6.five.stream(entry)):
        assert i==entry['begin']+j
        raw.append(x[0])
        V6.bank_update(bank,live,x)
        if j in requested:
            results.append(examine(bank,raw,requested[j],entry['begin'],frozen[0,j+10],obs['pose']))
        if j==max(requested):
            break
    assert len(results)==len(windows)
    return results


def run(pilot):
    global policy,models,arrays
    cache.load()
    parts=groups()
    original=read(OUT/'held.json')
    policy=read(fusion.FIT/'selection.json')
    models={k:fusion.restore(k) for k in (1,2)}
    arrays=inputs('held')
    entries={r['index']:r for r in parts['held']}
    jobs=[]
    for c,clip in enumerate(original['clips']):
        rows=[r for r in original['windows'] if r['clip']==c and r['causes']['fusion'] in ('neither','single')]
        if rows:
            jobs.append((entries[int(clip['name'].split('-')[1])],clip['name'],rows))
    assert sum(len(j[-1]) for j in jobs)==149
    if pilot:
        jobs=jobs[:2]
    elif not (ROOT/'trace-pilot.json').exists():
        raise RuntimeError('Run trace-pilot first')
    with mp.get_context('fork').Pool(min(10,len(jobs))) as pool:
        rows=[r for result in pool.imap(trace,jobs) for r in result]
    reasons=Counter(r['reason'] for r in rows)
    print(len(rows),reasons)
    out=dict(rows=rows,summary=dict(reasons),parent=digest(OUT/'held.json'))
    if not pilot:
        assert len(rows)==len({(r['clip'],r['at']) for r in rows})==149
        assert rows[:len(read(ROOT/'trace-pilot.json')['rows'])]==read(ROOT/'trace-pilot.json')['rows']
    atomic_json(ROOT/'trace-pilot.json' if pilot else WEB/'trace.json',out)


if __name__=='__main__':
    with torch.inference_mode():
        run(sys.argv[1]=='trace-pilot')
