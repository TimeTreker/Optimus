"""Dev-only policy selection, paired held-out and replay scorecards for V7."""
import multiprocessing as mp
from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
import sys
import shutil
import numpy as np
import torch
from train_metis_v7 import ROOT,WEB,OUT,SIX,status,groups,source,read,atomic_json,digest
from decode_metis_v7 import restore,predict,estimates,correct,Tracks
from metis_head_fusion import frames,read_map,quality
from score_metis_v2 import measure,report,phases,graph
from score_metis_head_b import inputs,target_for,endpoints,failure
from report_metis_v6 import mark_wrong
from profile_metis_v7 import gain
from decode_metis_v2 import Identity
import evaluate_metis_v2 as storage

ARM=('guard','fusion','identity','geometry','v7','open','v7h','safe')
BASE=(0.,1.,0)
MODES=('base','tight','wide','roles')
# gain, predicted edge probability floor, prior edge support count.
GRID=[BASE]+[(g,p,s) for g in (0.,.35,.75,1.,1.35)
             for p,s in ((1.,0),(.7,0),(.38,0),(.08,1)) if g or p<1]
FULL=(1.,.38,0)
GRID += [(g,.38,0,gate) for g in (.35,.75,1.) for gate in (.2,.45,.65,.85,-.5)]
# During dev, score every geometry with the same tracker on its own published curves.
# Link additions do not modify the role features used for association.


def stream(name,index,pose):
    data=read_map(name,index)
    prediction=predict(data,pose,nets)
    for frame,res in zip(frames(data,(prediction[0],)*3),estimates(data,prediction),strict=True):
        cut,j,view,_=frame
        yield cut,j,view,res


def choose_clip(entry):
    idx=entry['index']
    assert entry['split']==2
    with np.load(OUT/'predictions'/f'path-{idx}.npz') as d:
        ids,pose=d['ids'],d['pose']
    assert np.array_equal(ids,np.arange(entry['begin'],entry['end']))
    total=defaultdict(Counter)
    trackers={k:Tracks(k) for k in MODES}
    prev={}
    corrected={}
    for cut,j,view,pred in stream('dev',idx,pose):
        assert cut in (-1,0)
        tracks={k:t.publish(view,pose[j]) for k,t in trackers.items()} if cut<0 else {}
        options=[correct(view,pred,key) for key in GRID]
        i=ids[j]
        counts,geom,links,_=archive
        n=int(counts[i])
        known,pos=links[i,:,:n,:n].astype(bool)
        target=geom[i,:n,0].astype('f4'),known,known&pos
        published={}
        for m,out in enumerate(options):
            key=(cut,m)
            if cut<0 and 'mode' in selection:
                label=(GRID[m][0],GRID[m][3:] or (0.,))
                if label not in published:
                    tracker=corrected.setdefault(label,Tracks(selection['mode']))
                    from dataclasses import replace
                    published[label]=tracker.publish(replace(view,q=out.q),pose[j])
                track=published[label]
            else:
                track=tracks['base'] if cut<0 else np.arange(len(out.q))
            c,t=measure(out.q,out.links,track,*target,prev.get(key) if cut<0 else None,pose[j])
            if cut<0:
                prev[key]=t
            c['miss']=int(c['target_edges']>0 and c['true_edges']==0)
            total[key].update(c)
            if cut<0 and m==0:
                for z,method in enumerate(MODES[1:],1):
                    k=('id',z)
                    c,prev[k]=measure(out.q,out.links,tracks[method],*target,prev.get(k),pose[j])
                    total[k].update(c)
    return total


def select(smoke):
    global nets,archive,selection
    selection=read(ROOT/'chosen.json') if (ROOT/'chosen.json').exists() else {}
    torch.set_num_threads(1)
    nets=restore(read(ROOT/'trained.json')['epochs'])
    archive=inputs('dev')
    entries=groups()['dev']
    if smoke:
        entries=entries[::7]
    else:
        assert read(ROOT/'smoke.json')['sha']==digest(ROOT/'trained.json')
    status('小样本验证几何、连接和身份' if smoke else '开发集复核 · V6 原始结果与历史修正逐帧对照')
    total=defaultdict(Counter)
    with mp.get_context('fork').Pool(min(12,len(entries))) as pool:
        for j,values in enumerate(pool.imap(choose_clip,entries)):
            for k,v in values.items():
                total[k].update(v)
            if j%10==0:
                status(f'开发集逐帧校验 · {j+1} / {len(entries)} 段')
    def table(cut):
        return [dict(config=g,**report(total[cut,k])) for k,g in enumerate(GRID)]
    live,mask=table(-1),table(0)
    ids=[dict(mode=k,**report(total['id',i] if i else total[-1,0])) for i,k in enumerate(MODES)]
    if selection:
        ids=selection['identities']
    best=max(ids,key=lambda x:x['stable'])
    if not smoke:
        baseline=read(SIX/'guard'/'policy.json')['chosen']
        for k in ('frames','tp','pred','half','true_edges','fp_known'):
            assert live[0][k]==baseline[k],(k,live[0][k],baseline[k])
        if selection:
            assert live[0]['switches']==min(row['switches'] for row in selection['identities'])
    for rows in [live,mask]:
        print('live' if rows is live else 'masked',[(q['config'],q['tp'],q['half'],q['true_edges'],q['fp_known'],q['switches'],q['miss']) for q in rows])
    print('id',[(q['mode'],q['switches']) for q in ids])
    def choose(rows,hidden):
        base=rows[0]
        good=[r for r in rows if r['half']>=base['half'] and r['tp']>=base['tp']
              and r['true_edges']>=base['true_edges'] and r['edge_precision']>=base['edge_precision']-.002
              and (r["miss"]<=base["miss"] if hidden else r["switches"]<=base["switches"] and r["stable_rate"]>=base["stable_rate"] and r["stable"]>=base["stable"])]
        return max(good,key=lambda r:quality(r)-(.001*r['miss'] if hidden else 0.))
    a,b=choose(live,False),choose(mask,True)
    summary=f"按开发集选择连续修正系数 {a['config'][0]}、全遮挡系数 {b['config'][0]}。身份关联 {best['mode']}。"
    result=dict(live=live,mask=mask,identities=ids,mode=best['mode'],observed=a['config'],hidden=b['config'],
                sha=digest(ROOT/'trained.json'),summary=summary)
    if not smoke and not selection:
        atomic_json(ROOT/'chosen.json',result)
        select(False)
        return
    atomic_json(ROOT/('smoke.json' if smoke else 'calibrated.json'),result)
    if not smoke:
        atomic_json(WEB/'chosen.json',result)
    status(summary)

def clip_task(job):
    name,index,clip=job
    tag=clip['name']
    with np.load(OUT/'predictions'/(tag+'.npz')) as packet:
        pose,ids=packet['pose'],packet['ids']
    states={}
    bridge={}
    old=read(OUT/'viewer'/(tag+'.json'))
    assert len(old)==len(pose)
    rows=[]
    for r in old:
        rows.append(dict(image=r['image'],ref=r['ref'],sides=r['sides'],frame=r['frame'],blocked={}))
    total=defaultdict(Counter)
    cases=[]
    originals={(w['clip'],w['at']):w for w in parent['windows']}
    counts=Counter()
    for cut,j,view,bundle in stream(name,int(tag.split('-')[1]),pose):
        hidden=cut==0 or (cut>0 and j<cut+20)
        policy=choice['hidden' if hidden else 'observed']
        anchor=j-10 if cut==0 else cut-1
        factor=gain(profile,pose[j,0]-pose[anchor,0]) if hidden else 0.
        combined=(factor,.38,0) if hidden else choice['observed']
        configs={'identity':BASE,'geometry':(combined[0],1.,0,*combined[3:]),'v7':policy,
                 'open':FULL,'v7h':combined,'safe':(0.,combined[1],combined[2])}
        outputs={k:correct(view,bundle,v) for k,v in configs.items()}
        if cut not in states:
            states[cut]={k:Tracks(choice['mode']) for k in configs},{}
        from dataclasses import replace
        trackers,last=states[cut]
        tracks={k:track.publish(replace(view,q=outputs[k].q),pose[j]) if cut else np.arange(len(view.q))
                for k,track in trackers.items()}
        # Continue pre-blackout IDs. During blackout/recovery publish on the V6 carrier
        # using its original branch matcher so correction jitter cannot create track IDs.
        if cut==-1 and j+1 in (30,60):
            t=Identity()
            t.old=(view.q,pose[j],tracks['v7h'].copy())
            t.next_id=trackers['v7h'].next_id
            bridge[j+1]=t
        if cut>0:
            assert cut in bridge
            carried=bridge[cut].publish(view.q,pose[j])
            tracks['safe']=tracks['v7h']=tracks['geometry']=carried
        assert np.array_equal(outputs['geometry'].q,outputs['v7h'].q)
        assert np.array_equal(outputs['safe'].q,view.q)
        assert np.all(outputs['safe'].links[view.links])
        # Read the immutable reference and the two previous scorecards after inference.
        r=old[j]
        target=target_for(archive,ids[j],r)
        src=r if cut==-1 else r['sweep'] if cut==0 else r['blocked'][str(cut)]
        dest={key:src[key] for key in ('guard','fusion')}
        if 'elapsed' in src:
            dest['elapsed']=src['elapsed']
        assert np.column_stack(np.where(view.links)).tolist()==dest['guard']['links']
        tags=['timed'] if not cut else phases(None if cut==-1 else j-cut)
        if not cut:
            legacy=originals[index,j]
            hits={k:legacy['hits'][k] for k in ('guard','fusion')}
            causes={k:legacy['causes'][k] for k in ('guard','fusion')}
        for k,v in outputs.items():
            track=tracks[k]
            c,trackinfo=measure(v.q,v.links,track,*target,last.get(k),pose[j])
            endpoints(c,trackinfo[-1],target[-1])
            if cut:
                last[k]=trackinfo
            else:
                causes[k]=failure(v.q,target,c)
                hits[k]=c['true_edges']
            if k=='safe':
                assert c['true_edges']>=src['guard']['counts'][2]
                if cut>0:
                    assert c['both']-c['stable']==src['guard']['switch']
            if k=='identity':
                assert [c[key] for key in ('tp','half','true_edges','pred','repeated')]==src['guard']['counts']
            c['added']=int(v.links.sum()-view.links.sum())
            assert c['added']>=0
            for group in tags:
                total[group,k].update(c)
            wrong=mark_wrong(v.q,v.links,target)
            assert len(wrong)==c['fp_known']
            obj=graph(v.q,v.links,track,c)
            obj.update(v.meta(),switch=c['both']-c['stable'],wrong=wrong)
            dest[k]=obj
        if cut==-1:
            for k in ('guard','fusion'):
                hit,half,edges,pred,_=src[k]['counts']
                total['auto',k].update(dict(tp=hit,half=half,true_edges=edges,pred=pred,
                    target_lanes=len(target[0]),target_edges=int(target[-1].sum())))
            rows[j].update(dest)
        elif cut==0:
            rows[j]['sweep']=dest
            cases.append(dict(clip=index,at=j,frame=r['frame'],target=int(target[-1].sum()),hits=hits,causes=causes))
        else:
            rows[j]['blocked'][str(cut)]=dest
        counts[cut]+=1
    assert counts[-1]==len(rows) and counts[30]==36 and counts[60]==(36 if name=='old' else 0)
    storage.dump_clip('history-'+tag,rows)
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
    for l,r in [('guard','identity'),('guard','geometry'),('guard','v7'),('fusion','v7'),('guard','open'),('guard','v7h'),('fusion','v7h'),('v7','v7h'),('guard','safe')]:
        out[l+'-'+r]=np.percentile(100*(aggregate(r)-aggregate(l)),[2.5,97.5],axis=1).T.tolist()
    return out


def evaluate(name):
    global nets,archive,choice,parent,profile
    assert name in ('held','fresh','old')
    torch.set_num_threads(1)
    storage.WEB=WEB
    choice=read(ROOT/'calibrated.json')
    assert choice['sha']==digest(ROOT/'trained.json')
    schedule=read(ROOT/'profile.json')
    assert schedule['parent']==digest(ROOT/'calibrated.json')
    profile=schedule['profile']
    nets=restore(read(ROOT/'trained.json')['epochs'])
    archive=inputs(name)
    parent=read(OUT/(name+'.json'))
    paths={'path-'+str(e['index']):e['path'] for e in groups()['held']}
    clips=parent['clips']
    agg=defaultdict(Counter)
    pairs=defaultdict(lambda:defaultdict(Counter))
    windows=[]
    with mp.get_context('fork').Pool(10) as pool:
        for j,(stats,cases) in enumerate(pool.imap(clip_task,[(name,i,c) for i,c in enumerate(clips)])):
            for (phase,k),v in stats.items():
                agg[phase,k].update(v)
                if name=='held' and phase=='auto':
                    pairs[paths[clips[j]['name']]][k].update(v)
            windows.extend(cases)
            if j%10==0:
                status(f'同帧复核 · {name}　{j+1} / {len(clips)} 段')
    table={}
    for phase,stats in parent['groups'].items():
        if phase=='junction':
            continue
        table[phase]={k:stats[k] for k in ('guard','fusion')}
        for k in ARM[2:]:
            item=report(agg[phase,k])
            assert all(item[col]==stats['guard'][col] for col in ('frames','target_lanes','target_edges','pred'))
            table[phase][k]=item
    assert len(windows)==len(parent['windows'])
    assert all((x['at'],x['clip'])==(y['at'],y['clip']) for x,y in zip(windows,parent['windows']))
    for tag,item in table.items():
        assert all(item['safe'][col]==item['guard'][col] for col in ('tp','half','pred','repeated'))
        assert item['safe']['switches']<=item['guard']['switches']
        assert item['safe']['true_edges']>=item['guard']['true_edges']
    for clip in clips:
        clip['name']='history-'+clip['name']
    result=dict(profile=digest(ROOT/'profile.json'),clips=clips,groups=table,windows=windows,ci=intervals(pairs) if pairs else {},choice=digest(ROOT/'calibrated.json'))
    atomic_json(ROOT/('history-'+name+'.json'),result)
    for k,item in table['auto'].items():
        print(name,k,item['f1'],item['half'],item['true_edges'],item['switches'],
              sum(r['target']>0 and not r['hits'][k] for r in windows))


def web():
    import score_metis_head_b as scorer
    scorer.WEB=storage.WEB=WEB
    scorer.DISPLAY=ARM
    scorer.SRC=OUT/'viewer'
    pack=dict(profile=read(ROOT/'profile.json'),order=ARM,choice=read(ROOT/'calibrated.json'),run=read(ROOT/'trained.json'))
    # The second-pass uncorrected row already uses the selected tracker.
    # Retain the original tracker comparison from the first pass in the public scorecard.
    pack['choice']['identities']=read(ROOT/'chosen.json')['identities']
    atomic_json(WEB/'chosen.json',pack['choice'])
    with mp.get_context('fork').Pool(10) as pool:
        for name in ('held','fresh','old'):
            item=read(ROOT/('history-'+name+'.json'))
            assert item['profile']==digest(ROOT/'profile.json')
            assert item['choice']==digest(ROOT/'calibrated.json')
            agg=defaultdict(Counter)
            for clip,(events,counts) in zip(item['clips'],pool.imap(scorer.validation,item['clips'])):
                clip['events']=events
                for key,c in counts.items():
                    agg[key].update(c)
            for tag,arms in item['groups'].items():
                for k,v in arms.items():
                    for field in scorer.FIELDS:
                        assert v[field]==agg[tag,k][field],(name,tag,k,field)
            pack[name]=item
            print('checked',name,len(item['clips']))
    trace=read(WEB/'trace.json')
    assert trace['parent']==digest(OUT/'held.json')
    legend={(v['clip'],v['at']):v['reason'] for v in trace['rows']}
    for win in pack['held']['windows']:
        win['trace']=legend.get((win['clip'],win['at']))
    assert sum(bool(w['trace']) for w in pack['held']['windows'])==149
    for src,name in [('metis_v7_progress.html','training.html'),('metis_v7.html','index.html')]:
        temp=WEB/(name+'.tmp')
        shutil.copyfile(src,temp)
        if name=='index.html':
            storage.dump_clip('metrics',pack)
        temp.replace(WEB/name)
    status('7 轮训练与 130 段回放已完成 · 诊断可按帧号打开')

if __name__=='__main__':
    mode=sys.argv[1]
    with torch.inference_mode():
        if mode in ('smoke','dev'):
            select(mode=='smoke')
        elif mode=='score':
            for subset in ('held','fresh','old'):
                evaluate(subset)
            web()
        elif mode=='web':
            web()
        else:
            evaluate(mode)
