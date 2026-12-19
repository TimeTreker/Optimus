"""Compare native resolutions with a common policy selected only on dev clips."""
from collections import Counter,defaultdict
from dataclasses import replace
from pathlib import Path
import multiprocessing as mp
import shutil
import sys
import numpy as np
import torch
from prepare_metis_native import ROOT, WEB, CACHE, SIZES, OUT, PILOT, groups, read, digest, atomic_json
from train_metis_native import restore, EPOCHS
from metis_map_v4 import axes
from metis_map_v5 import LOW,HIGH
from metis_head_fusion import frames,read_map,quality
from decode_metis_v7 import restore as old_net, predict, estimates, correct, Tracks
from decode_metis_v2 import Identity
from train_metis_v7 import ROOT as SEVEN
from profile_metis_v7 import gain
from score_metis_v2 import measure,report,phases,graph
from report_metis_v6 import mark_wrong
import score_metis_head_b as score
import evaluate_metis_v2 as storage

ARMS=('v7h','n128','n256','off128','off256')
SETS=('held','fresh','old')
guard_mode=False
# Always include an actual learned geometric update in each experimental arm.
# V7-H is separately scored, including when every experimental arm regresses.
OPTIONS=((.35,.70),(.75,.7),(1.,.38),(.75,.38),(.35,1.))
KEYS=('frames','tp','half','true_edges','target_edges','target_lanes','pred','fp_known','switches','repeated')


def load_previous():
    global prior,mode,observed,profile
    cfg=read(SEVEN/'calibrated.json')
    assert cfg['sha']==digest(SEVEN/'trained.json')
    mode=cfg['mode']
    observed=cfg['observed']
    assert observed==[0.,.38,0] and mode=='roles'
    profile=read(SEVEN/'profile.json')['profile']
    prior=old_net(read(SEVEN/'trained.json')['epochs'])


@torch.inference_mode()
def streams(name,idx,pose,nets):
    data=read_map(name,idx)
    records={}
    with np.load(CACHE/f'{name}-{idx}.npz') as f:
        context,x,p,r=[torch.from_numpy(f[key]) for key in ('context','x','pair','r')]
        w=f['w']
        for n in SIZES:
            grid=torch.from_numpy(f[f'grid{n}'])
            # Require sensor support near at least one site or explicit map history.
            support=(grid[...,2:5].numpy().max(axis=(1,2,3,4,5))>0)|(w>0)
            for key,(size,net,silence) in nets.items():
                if size!=n:
                    continue
                raw=torch.zeros_like(grid) if silence else grid
                offset,confidence,logit=net(raw,context,x,p,r)
                move=offset.numpy()@axes(data['q']).transpose(0,2,1)
                move[~support]=0.
                records[key]=estimates(data,(move,confidence.sigmoid().numpy(),p.numpy(),
                                    logit.sigmoid().numpy(),r[:,3].numpy()*4,w>0))
    base=estimates(data,predict(data,pose,prior))
    tracker=Tracks(mode)
    bridge={}
    for (cut,j,view,_),hist,row in zip(frames(data,(data['q'],)*3),base,data['counts'],strict=True):
        hidden=j>row[2]
        dt=pose[j,0]-pose[row[2],0]
        factor=gain(profile,dt) if hidden else 1.
        baseline=correct(view,hist,(factor,.38,0) if hidden else observed)
        if cut==-1:
            track=tracker.publish(view,pose[j])
            if j+1 in (30,60):
                tr=Identity()
                tr.old=(view.q,pose[j],track.copy())
                tr.next_id=tracker.next_id
                bridge[j+1]=tr
        elif cut>0:
            track=bridge[cut].publish(view.q,pose[j])
        else:
            assert abs(dt-1.)<.01
            track=np.arange(len(view.q))
        yield cut,j,view,baseline,track,factor,hidden,{k:next(it) for k,it in records.items()}


def decode(view,baseline,pred,factor,hidden,config):
    weight,threshold=config
    # One shared operating point across resolutions. Retain the old directed graph.
    # Use the old branch as the reference for the blend during blackout.
    strength=weight*(.5+.5*pred.trust[:,None,None])
    target=(view.q+factor*pred.shift).clip(LOW,HIGH)
    q=baseline.q+strength*(target-baseline.q)
    result=correct(replace(baseline,q=q),pred,(0.,threshold,0))
    assert result.links[baseline.links].all()
    return result


def dev_clip(e):
    idx=e['index']
    assert e['split']==2
    with np.load(OUT/'predictions'/f'path-{idx}.npz') as rec:
        pose,ids=rec['pose'],rec['ids']
    assert np.array_equal(ids,np.arange(e['begin'],e['end']))
    total=defaultdict(Counter)
    previous={}
    for cut,j,view,ref,track,factor,hidden,records in streams('dev',idx,pose,nets):
        assert cut in (-1,0)
        candidates={'v7h':ref}
        for key,pred in records.items():
            for i,config in enumerate(OPTIONS):
                candidates[key,i]=decode(view,ref,pred,factor,hidden,config)
        index=ids[j]
        cnt,geo,link,_=archive
        n=int(cnt[index])
        known,pos=link[index,:,:n,:n].astype(bool)
        target=geo[index,:n,0].astype('f4'),known,known&pos
        for key,v in candidates.items():
            c,state=measure(v.q,v.links,track,*target,previous.get(key) if cut else None,pose[j])
            if cut:
                previous[key]=state
            c['miss']=int(c['target_edges']>0 and not c['true_edges'])
            total[cut,key].update(c)
    return total


def choose():
    global nets,archive
    load_previous()
    archive=score.inputs('dev')
    entries=groups()['dev']
    epochs=[3] if trial else [4,6,EPOCHS]
    if trial:
        entries=entries[:PILOT['dev']]
    nets={(n,ep):(n,restore(folder,n,ep),False) for ep in epochs for n in SIZES}
    total=defaultdict(Counter)
    with mp.get_context('fork').Pool(min(8,len(entries))) as pool:
        for j,counts in enumerate(pool.imap(dev_clip,entries)):
            for k,c in counts.items():
                total[k].update(c)
            if j%5==0:
                print('开发集',j+1,len(entries))
    def summarize(key):
        return dict(auto=report(total[-1,key]),timed=report(total[0,key]))
    baseline=summarize('v7h')
    assert baseline['auto']['frames']==sum(e['end']-e['begin'] for e in entries)
    def rank(d):
        def score_one(k):
            t,b=d[k],baseline[k]
            cost=.12*max(0,t['switches']-b['switches'])/max(1,b['both'])
            cost+=.08*max(0,t['miss']-b['miss'])/max(1,b['frames'])
            return quality(t)-cost
        return .7*score_one('auto')+.3*score_one('timed')
    rows=[]
    for ep in epochs:
        for i,cfg in enumerate(OPTIONS):
            arms={str(n):summarize(((n,ep),i)) for n in SIZES}
            value=np.mean([rank(v) for v in arms.values()])
            rows.append(dict(epoch=ep,config=cfg,arms=arms,score=float(value)))
    best=max(rows,key=lambda v:v['score'])
    choice=dict(epoch=best['epoch'],config=best['config'],baseline=baseline,rows=rows,
                sha=digest(folder/'training.json'))
    atomic_json(folder/'chosen.json',choice)
    print('共同配置',choice['epoch'],choice['config'])

def evaluate_clip(job):
    name,number,clip=job
    tag=clip['name']
    index=int(tag.split('-')[1])
    with np.load(OUT/'predictions'/(tag+'.npz')) as rec:
        ids,pose=rec['ids'],rec['pose']
    rows=[]
    old=read(SEVEN/'viewer'/('history-'+tag+'.json'))
    for item in old:
        rows.append(dict(frame=item['frame'],image=item['image'],ref=item['ref'],sides=item['sides'],blocked={}))
    total=defaultdict(Counter)
    previous={}
    cases=[]
    extra_trackers={}
    bridges={}
    if guard_mode:
        from calibrate_native_identity import guarded
        extra_trackers={n:Tracks(mode) for n in SIZES}
    for cut,j,view,base,track,factor,hidden,signals in streams(name,index,pose,nets):
        predicted={'v7h':base}
        for k,pred in signals.items():
            predicted[k]=decode(view,base,pred,factor,hidden,choice['config'])
        track_ids={k:track for k in predicted}
        if guard_mode:
            for n in SIZES:
                k='n'+str(n)
                protected='s'+str(n)
                v=base if hidden else guarded(view,base,signals[k],predicted[k],protection)
                predicted[protected]=v
                ids_now=track
                if cut==-1 and protection[-1]:
                    tracker=extra_trackers[n]
                    ids_now=tracker.publish(replace(view,q=v.q),pose[j])
                    if j+1 in (30,60):
                        bridge=Identity()
                        bridge.old=(view.q,pose[j],ids_now.copy())
                        bridge.next_id=tracker.next_id
                        bridges[n,j+1]=bridge
                elif cut>0 and protection[-1]:
                    ids_now=bridges[n,cut].publish(view.q,pose[j])
                track_ids[protected]=ids_now
        # Freeze all outputs before accessing reference geometry or matching.
        row=rows[j]
        target=score.target_for(archive,ids[j],row)
        src=old[j] if cut==-1 else old[j]['sweep'] if not cut else old[j]['blocked'][str(cut)]
        dest={'elapsed':src['elapsed']} if 'elapsed' in src else {}
        phases_here=['timed'] if cut==0 else phases(None if cut==-1 else j-cut)
        hits,causes={},{}
        for k,v in predicted.items():
            track=track_ids[k]
            c,state=measure(v.q,v.links,track,*target,previous.get((cut,k)) if cut else None,pose[j])
            score.endpoints(c,state[-1],target[-1])
            if cut:
                previous[cut,k]=state
            else:
                hits[k]=c['true_edges']
                causes[k]=score.failure(v.q,target,c)
            c['added']=int(v.links.sum()-base.links.sum())
            for phase in phases_here:
                total[phase,k].update(c)
            wrong=mark_wrong(v.q,v.links,target)
            assert len(wrong)==c['fp_known']
            obj=graph(v.q,v.links,track,c)
            obj.update(v.meta(),switch=c['both']-c['stable'],wrong=wrong)
            if k=='v7h':
                for col in ('p','links','counts','switch','ids','wrong'):
                    assert obj[col]==src[k][col],(tag,cut,j,col)
            dest[k]=obj
        if cut==-1:
            row.update(dest)
        elif cut==0:
            row['sweep']=dest
            cases.append(dict(clip=number,at=j,frame=row['frame'],target=int(target[-1].sum()),
                              hits=hits,causes=causes))
        else:
            row['blocked'][str(cut)]=dest
    assert len(rows)==clip['length']
    assert sum(len(r['blocked']) for r in rows)==(72 if name=='old' else 36)
    storage.dump_clip(tag,rows)
    return total,cases

def intervals(pairs):
    # Clip pairs share a path even in different weather. Resample the whole path.
    assert len(pairs)==22
    rng=np.random.default_rng(21220)
    draws=rng.integers(0,22,(10000,22))
    def aggregate(k):
        counts=np.array([[p[k][x] for x in ('tp','pred','target_lanes','true_edges','target_edges','half')]
                         for p in pairs.values()])
        t,n,m,h,e,z=counts[draws].sum(1).T
        return np.stack([2*t/(n+m),h/np.maximum(e,1),z/m])
    out={}
    for l,r in [('v7h','n128'),('v7h','n256'),('n128','n256'),(ARMS[-2], 'n128'),(ARMS[-1], 'n256')]:
        out[l+'-'+r]=np.percentile(100*(aggregate(r)-aggregate(l)),[2.5,97.5],axis=1).T.tolist()
    return out


def evaluate(name):
    global nets,archive,choice
    load_previous()
    storage.WEB=dest
    choice=read(folder/'chosen.json')
    assert choice['sha']==digest(folder/'training.json')
    nets={}
    for n in SIZES:
        net=restore(folder,n,choice['epoch'])
        nets['n'+str(n)]=n,net,False
        if not guard_mode:
            nets['off'+str(n)]=n,net,True
    archive=score.inputs(name)
    clips=read(OUT/(name+'.json'))['clips']
    if trial:
        clips=clips[:PILOT[name]]
    paths={'path-'+str(e['index']):e['path'] for e in groups()['held']}
    pairs=defaultdict(lambda:defaultdict(Counter))
    windows=[]
    totals=defaultdict(Counter)
    with mp.get_context('fork').Pool(min(8,len(clips))) as pool:
        for j,(stats,examples) in enumerate(pool.imap(evaluate_clip,[(name,i,c) for i,c in enumerate(clips)])):
            for (phase,k),v in stats.items():
                totals[phase,k].update(v)
                if name=='held' and phase=='auto':
                    pairs[paths[clips[j]['name']]][k].update(v)
            windows.extend(examples)
            if j%5==0:
                print(name,j+1,len(clips))
    table={phase:{k:report(totals[phase,k]) for k in ARMS} for phase in sorted({p for p,k in totals})}
    assert table['auto']['v7h']['frames']==sum(c['length'] for c in clips)
    if not trial:
        ref=read(SEVEN/'viewer'/'metrics.json')[name]['groups']
        for p in table:
            for field in KEYS:
                assert table[p]['v7h'][field]==ref[p]['v7h'][field],(name,p,field)
        if name=='held':
            assert sum(w['target']>0 for w in windows)==288
    result=dict(groups=table,windows=windows,clips=clips,choice=digest(folder/'chosen.json'),
                ci=intervals(pairs) if not trial and pairs else {})
    if guard_mode:
        primary=read(folder/(name+'.json'))['groups']
        for phase,arms in table.items():
            for field in KEYS:
                for k in ('v7h','n128','n256'):
                    assert arms[k][field]==primary[phase][k][field]
                if phase in ('timed','blackout','one_second'):
                    for k in ('s128','s256'):
                        assert arms[k][field]==arms['v7h'][field],(name,phase,field)
    atomic_json(archive_dir/(name+'.json'),result)
    print(name,[(k,v['f1'],v['half'],v['successor_recall'],v['switches']) for k,v in table['auto'].items()])


def publish():
    score.WEB=dest
    score.SRC=SEVEN/'viewer'
    score.DISPLAY=ARMS
    choice=read(folder/'chosen.json')
    assert choice['sha']==digest(folder/'training.json')
    pack=dict(order=ARMS,trial=trial,choice=choice,training=read(folder/'training.json'))
    if guard_mode:
        pack['protection']=protection
    for name in SETS:
        item=read(archive_dir/(name+'.json'))
        assert item['choice']==digest(folder/'chosen.json')
        agg=defaultdict(Counter)
        with mp.get_context('fork').Pool(min(6,len(item['clips']))) as pool:
            for c,(events,counts) in zip(item['clips'],pool.imap(score.validation,item['clips']),strict=True):
                c['events']=events
                for key,val in counts.items():
                    agg[key].update(val)
        for phase,arms in item['groups'].items():
            for k,v in arms.items():
                for field in score.FIELDS:
                    assert v[field]==agg[phase,k][field],(name,phase,k,field)
        pack[name]=item
    storage.WEB=dest
    storage.dump_clip('metrics',pack)
    tmp=dest/'index.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_native_replay.html'),tmp)
    tmp.replace(dest/'index.html')
    target='guard-ready.json' if guard_mode else 'trial-ready.json' if trial else 'complete.json'
    atomic_json(WEB/target,pack['held']['groups'])
    print('发布成功',dest)


if __name__=='__main__':
    torch.set_num_threads(1)
    action=sys.argv[1]
    trial=action.startswith('preview-')
    folder=ROOT/('trial' if trial else 'fit')
    guard_mode=action=='guard'
    if guard_mode:
        cfg=read(folder/'identity.json')
        assert cfg['source']==digest(folder/'chosen.json')
        protection=cfg['chosen']['policy']
        ARMS=('v7h','n128','n256','s128','s256')
    archive_dir=folder/'guard' if guard_mode else folder
    archive_dir.mkdir(exist_ok=True)
    dest=WEB/('guard' if guard_mode else 'trial' if trial else 'full')
    dest.mkdir(exist_ok=True)
    if action in ('dev','preview-dev'):
        choose()
    elif action in SETS:
        evaluate(action)
    elif action=='web':
        publish()
    elif action=='preview-score' or guard_mode:
        for name in SETS:
            evaluate(name)
        publish()
    else:
        raise ValueError(action)
