"""Same-frame horizon ablation. The previous core model stays fixed at focus-6."""
from collections import Counter,defaultdict
from pathlib import Path
import multiprocessing as mp
import shutil
import sys
import cv2
import numpy as np
import torch

from train_metis_head_b import OUT,groups,read,digest,atomic_json
from prepare_metis_horizon import ROOT,WEB,PILOT,PARENT_RUN,CHECKPOINT,CACHE
from train_metis_horizon import restore,EPOCHS
from train_metis_extent import restore as previous_model
from metis_head_fusion import read_map
from score_metis_v2 import measure,report,phases,graph
from report_metis_v6 import mark_wrong
import score_metis_head_b as score
import evaluate_metis_v2 as storage
import report_metis_native as native
import report_metis_extent as prior
import metis_horizon_map as memory

ARMS=('focus','live','inside','full','entry','spatial')
SETS=('held','fresh','old')
KEYS=native.KEYS
# Threshold, required observations, fragment corroboration. No lane count limit.
OPTIONS=tuple((gate,votes,support,None) for gate,votes,support in (
    (.125,2,0),(.17,2,0),(.20,2,1),(.24,3,0),(.28,3,1),(.33,4,1),
    (.18,2,0),(.26,3,1),(.34,3,1),(.42,4,1),(.5,4,1)))


def setup():
    global teacher
    native.load_previous()
    plan=read(PARENT_RUN/'fit'/'chosen.json')
    assert plan['epoch']==6 and plan['config']==[1.,.38]
    assert read(folder/'training.json')['teacher']==digest(CHECKPOINT)
    teacher={'focus':('focus',previous_model(PARENT_RUN/'fit','focus',6))}


def samples(name,index,pose,models,dev):
    data=read_map(name,index)
    with np.load(CACHE/f'{name}-{index}.npz') as d:
        assert not set(('labels','keys','y','z')).intersection(d.files)
        raw=d['grid']
    # No Top-K or map quota in development. Retain the old decoder for replay only.
    spatial={e:memory.observe(model,raw,data,pose,spatial=True) for e,model in models.items()}
    capped={} if dev else {e:memory.observe(model,raw,data,pose) for e,model in models.items()}
    del raw
    modes=('spatial',) if dev else ('live','inside','full','spatial')
    states={}
    saved={}
    source=prior.streams(name,index,pose,teacher)
    for r,(item,row) in enumerate(zip(source,data['counts'],strict=True)):
        cut,j,view,base,ids,factor,hidden,signals=item
        assert np.array_equal(row[:2],[cut,j])
        anchor=row[2]
        assert np.max(ids,initial=0)<memory.FIRST
        ref=native.decode(view,base,signals['focus'],factor,hidden,(1.,.38))
        variants={'focus':(ref,ids,[],None)}
        for ep,local in spatial.items():
            for mode in modes:
                inputs=capped[ep] if mode=='full' else local
                if hidden:
                    # A saved snapshot can be queried many times. No write, no access to
                    # the intact stream at j, no advancing evidence counts.
                    assert r not in inputs and anchor<j
                    before=saved[ep,mode,anchor]
                    assert before.pose[0]==pose[anchor,0]
                    bank=memory.project(before,pose[j])
                else:
                    assert anchor==j and (cut==-1 or j>=cut+20)
                    if (ep,mode,cut) not in states:
                        states[ep,mode,cut]=memory.HorizonMap(mode)
                    bank=states[ep,mode,cut].update(inputs[r])
                    if cut==-1:
                        saved[ep,mode,j]=bank
                options=memory.link_options(ref,bank,mode=='live')
                if dev:
                    for i,config in enumerate(OPTIONS):
                        variants[ep,i]=(*memory.publish(ref,ids,bank,options,config),None)
                else:
                    policy=list(choice['policy'])
                    if mode=='live':
                        policy[1]=1
                    accepted=memory.publish(ref,ids,bank,options,policy)
                    variants[mode]=(*accepted,bank)
                    if mode=='full':
                        variants['entry']=(*memory.boundary(ref,ids,bank,accepted),bank)
        yield cut,j,hidden,variants


def dev_clip(e):
    assert e['split']==2
    idx=e['index']
    with np.load(OUT/'predictions'/f'path-{idx}.npz') as rec:
        pose,ids=rec['pose'],rec['ids']
    assert np.array_equal(ids,np.arange(e['begin'],e['end']))
    total=defaultdict(Counter)
    prev={}
    for cut,j,hidden,variants in samples('dev',idx,pose,nets,True):
        assert cut in (-1,0)
        cnt,geo,link,_=archive
        i=ids[j]
        n=int(cnt[i])
        known,pos=link[i,:,:n,:n].astype(bool)
        target=geo[i,:n,0].astype('f4'),known,known&pos
        ref=variants['focus'][0]
        for key,(v,track,uses,_) in variants.items():
            c,state=measure(v.q,v.links,track,*target,prev.get(key) if cut else None,pose[j])
            if cut:
                prev[key]=state
            c['miss']=int(c['target_edges']>0 and not c['true_edges'])
            c['added']=len(uses)
            c['new_lanes']=len(v.q)-len(ref.q)
            c['from_far']=sum(t[1]*t[3] for t in uses)
            total[cut,key].update(c)
    return total


def choose(checkpoint=None):
    global nets,archive
    setup()
    archive=score.inputs('dev')
    entries=groups()['dev']
    epochs=[2] if trial else [2,4,EPOCHS]
    if trial:
        entries=entries[:PILOT['dev']]
    if checkpoint:
        assert not trial and 12<=checkpoint<=60 and checkpoint%6==0
        epochs=[checkpoint]
    nets={ep:restore(folder,ep) for ep in epochs}
    total=defaultdict(Counter)
    with mp.get_context('fork').Pool(min(9,len(entries))) as pool:
        for j,c in enumerate(pool.imap(dev_clip,entries)):
            for k,v in c.items():
                total[k].update(v)
            if j%5==0:
                print('开发集',j+1,len(entries))
    def describe(key):
        return dict(auto=report(total[-1,key]),timed=report(total[0,key]))
    baseline=describe('focus')
    assert baseline['auto']['frames']==sum(e['end']-e['begin'] for e in entries)
    if not trial:
        old=read(PARENT_RUN/'fit'/'chosen.json')
        gold=next(r['arms']['focus'] for r in old['rows'] if r['epoch']==6)
        for phase,v in baseline.items():
            assert all(v[k]==gold[phase][k] for k in KEYS)
    def rank(d):
        def value(k):
            t,b=d[k],baseline[k]
            penalty=(.14*max(0,t['fp_known']-b['fp_known'])/max(1,b['target_edges'])+
                     .08*max(0,t['switches']-b['switches'])/max(1,b['both'])+
                     .05*max(0,t['repeated']-b['repeated'])/max(1,b['target_lanes']))
            return (.5*t['successor_recall']+.24*t['f1']+.1*t['half']/max(1,t['target_lanes'])
                    -.16*t['miss']/max(1,t['frames'])-penalty)
        return .4*value('auto')+.6*value('timed')
    rows=[]
    for ep in epochs:
        for i,policy in enumerate(OPTIONS):
            rates=describe((ep,i))
            rows.append(dict(epoch=ep,policy=policy,score=rank(rates),**rates))
    if checkpoint:
        prior_choice=read((ROOT/'fit' if checkpoint==12 else folder)/'chosen.json')
        assert prior_choice['decoder']=='spatial' and prior_choice['baseline']==baseline
        history=[r for r in prior_choice['rows'] if r['epoch']<checkpoint]
        assert {r['epoch'] for r in history}=={2,4,6,*range(12,checkpoint,6)}
        rows=history+rows
    # Evaluate a real candidate writer. Never replace the frozen default automatically.
    active=[r for r in rows if sum(r[k]['new_lanes'] for k in ('auto','timed'))>0]
    best=max(active or rows,key=lambda r:r['score'])
    selected=dict(decoder='spatial',epoch=best['epoch'],policy=best['policy'],baseline=baseline,baseline_score=rank(baseline),
                  rows=rows,sha=digest(folder/'training.json'))
    atomic_json(folder/'chosen.json',selected)
    print('开发集共同工作点',best['epoch'],best['policy'],best['score'],rank(baseline))


def map_scores(c,match,track,v,uses,bank,base):
    c['new_lanes']=len(v.q)-len(base.q)
    c['added']=len(uses)
    c['new_hits']=int((match>=memory.FIRST).sum())
    c['from_far']=sum(u[1]*u[3] for u in uses)
    c['from_birth']=sum(u[2]*u[3] for u in uses)
    c['far_edges']=sum(u[1] for u in uses)
    c['added_correct']=c['far_correct']=c['born_correct']=0
    c['n_bank']=c['outer']=c['arrived']=c['born_arrived']=c['confirmed']=0
    for k in ('x_tracks','x_multi','x_pairs','x_core','x_lanes','x_edges','x_hits'):
        c[k]=0
    if bank is not None:
        # Provenance only. Count actual observations before smoothing; a projected
        # proposal leaving the previous rectangle cannot increase this counter.
        x=bank.extended>0
        c['x_tracks']=int(x.sum())
        c['x_multi']=int((bank.extended>=2).sum())
        c['x_pairs']=int((x&bank.pair).sum())
        c['x_core']=int((x&memory.inside(bank.p[:,3])).sum())
        px,py=bank.p[:,3].T
        valid=((px>=-32)&(px<55)&(py>=-32)&(py<32))
        front=valid&(px>=28)
        center=front&(py>=-4)&(py<4)
        middle=valid&(px>=-8)&(px<28)
        for key,condition in [('front',front),('center',center),('left',middle&(py< -16)),
                              ('right',middle&(py>=16)),('rear',valid&(px< -8))]:
            c['has_'+key]=int(condition.any())
        c['center_confirmed']=int((center&(bank.votes>=2)).any())
        c['n_bank']=len(bank)
        c['outer']=int((~memory.inside(bank.p[:,3])).sum())
        c['arrived']=int((bank.outer&memory.inside(bank.p[:,3])).sum())
        c['born_arrived']=int((bank.born&memory.inside(bank.p[:,3])).sum())
        c['confirmed']=int((bank.votes>=2).sum())
    assert len(v.q)==len(track) and c['new_lanes']==sum(t[3] for t in uses)
    assert c['added']==int(v.links.sum()-base.links.sum())


def diagnostic(variants,target,hits):
    """Post-score reachability of a directed join. Never passed to model selection."""
    gt,_,positive=target
    a,b=np.where(positive)
    if hits['focus'] or not len(a):
        return None
    if hits['spatial']:
        return 'saved'
    out,_,_,bank=variants['spatial']
    base=variants['focus'][0]
    def reachable(q):
        near=np.linalg.norm(q.astype('f4')[:,None]-gt[None],axis=3).mean(2)<=1.
        u,v=near[:,a],near[:,b]
        return bool((u.sum(0)*v.sum(0)>(u&v).sum(0)).any())
    if reachable(out.q):
        return 'matching'
    before=[line for _,_,_,fresh,_ in memory.link_options(base,bank) for side,line in fresh]
    if before and reachable(np.concatenate([base.q,before])):
        return 'policy'
    p=bank.p[bank.pair]
    lines=[]
    for pair in p:
        u,v=memory.trim(pair[3::-1]),memory.trim(pair[3:])
        if u is not None:
            lines.append(u[::-1])
        if v is not None:
            lines.append(v)
    if lines and reachable(np.concatenate([base.q,lines])):
        return 'trimmed'
    close=np.linalg.norm(p[:,None,3]-gt[None,a,-1],axis=2)<=2.
    close&=np.linalg.norm(p[:,None,3]-gt[None,b,0],axis=2)<=2.
    return 'shape' if close.any() else 'noanchor'


def evaluate_clip(job):
    name,number,clip=job
    tag=clip['name']
    idx=int(tag.split('-')[1])
    with np.load(OUT/'predictions'/(tag+'.npz')) as rec:
        ids,pose=rec['ids'],rec['pose']
    old=read(PARENT_RUN/'viewer'/'full'/(tag+'.json'))
    rows=[dict(frame=x['frame'],image=x['image'],ref=x['ref'],sides=x['sides'],blocked={}) for x in old]
    total=defaultdict(Counter)
    previous={}
    cases=[]
    promoted=[]
    for cut,j,hidden,variants in samples(name,idx,pose,nets,False):
        # Score only after all predictions are closed.
        base=variants['focus'][0]
        row=rows[j]
        target=score.target_for(archive,ids[j],row)
        zones=prior.edge_zones(target)
        source=old[j] if cut==-1 else old[j]['sweep'] if not cut else old[j]['blocked'][str(cut)]
        dest={'elapsed':source['elapsed']} if 'elapsed' in source else {}
        here=['timed'] if cut==0 else phases(None if cut==-1 else j-cut)
        hits,causes={},{}
        for key,(v,track,uses,bank) in variants.items():
            c,state=measure(v.q,v.links,track,*target,previous.get((cut,key)) if cut else None,pose[j])
            assignment=state[-1]
            score.endpoints(c,assignment,target[-1])
            prior.split_hits(c,zones,assignment,track,v.links)
            map_scores(c,assignment,track,v,uses,bank,base)
            if uses:
                reverse={int(t):i for i,t in enumerate(assignment) if t>=0}
                extended=set(bank.track[bank.extended>0].tolist())
                for mid,far,born,added,_,a,b in uses:
                    if mid in extended:
                        c['x_lanes']+=added
                        c['x_edges']+=1
                    u,w=reverse.get(int(track[a])),reverse.get(int(track[b]))
                    if u is not None and w is not None and target[-1][u,w]:
                        c['added_correct']+=1
                        c['far_correct']+=far
                        c['born_correct']+=born
                        c['x_hits']+=int(mid in extended)
                assert c['added_correct']<=c['true_edges']
            if cut:
                previous[cut,key]=state
            else:
                hits[key]=c['true_edges']
                causes[key]=score.failure(v.q,target,c)
            wrong=mark_wrong(v.q,v.links,target)
            c['new_wrong']=sum([a,b] in wrong for _,_,_,_,_,a,b in uses)
            c['far_wrong']=sum(f for _,f,_,_,_,a,b in uses if [a,b] in wrong)
            for phase in here:
                total[phase,key].update(c)
            assert len(wrong)==c['fp_known']
            obj=graph(v.q,v.links,track,c)
            obj.update(v.meta(),switch=c['both']-c['stable'],wrong=wrong)
            if key=='focus':
                for col in ('p','links','counts','switch','ids','wrong'):
                    assert obj[col]==source[key][col],(tag,cut,j,col)
            else:
                obj.update(uses=uses)
                if key!='entry':
                    obj['bank']=memory.pack_map(bank)
                if uses:
                    promoted.append([j,'auto' if cut==-1 else 'sweep' if cut==0 else str(cut),key,
                                     c['new_lanes'],c['from_far'],c['added_correct'],c['far_correct'],
                                     c['from_birth'],c['new_hits'],c['added']])
                assert not hidden or (bank.last<pose[j,0]).all()
            dest[key]=obj
        if cut==-1:
            row.update(dest)
        elif cut==0:
            row['sweep']=dest
            cases.append(dict(clip=number,at=j,frame=row['frame'],target=int(target[-1].sum()),hits=hits,causes=causes,
                              trace=diagnostic(variants,target,hits)))
        else:
            row['blocked'][str(cut)]=dest
    assert len(rows)==clip['length']
    assert sum(len(r['blocked']) for r in rows)==(72 if name=='old' else 36)
    storage.dump_clip(tag,rows)
    return total,cases,promoted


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
    for l,r in [('focus','live'),('focus','inside'),('focus','full'),('live','full'),('inside','full'),('full','entry'),('focus','entry'),('full','spatial'),('focus','spatial'),('inside','spatial'),('live','spatial')]:
        out[l+'-'+r]=np.percentile(100*(aggregate(r)-aggregate(l)),[2.5,97.5],axis=1).T.tolist()
    return out


def evaluate(name):
    global nets,archive,choice
    setup()
    storage.WEB=dest
    choice=read(folder/'chosen.json')
    assert choice['sha']==digest(folder/'training.json')
    assert choice['decoder']=='spatial' and choice['policy'][3] is None
    nets={choice['epoch']:restore(folder,choice['epoch'])}
    archive=score.inputs(name)
    clips=read(OUT/(name+'.json'))['clips']
    if trial:
        clips=clips[:PILOT[name]]
    paths={'path-'+str(e['index']):e['path'] for e in groups()['held']}
    pairs=defaultdict(lambda:defaultdict(Counter))
    windows=[]
    totals=defaultdict(Counter)
    with mp.get_context('fork').Pool(min(8,len(clips))) as pool:
        for j,(stats,examples,promoted) in enumerate(pool.imap(evaluate_clip,[(name,i,c) for i,c in enumerate(clips)])):
            for (phase,k),v in stats.items():
                totals[phase,k].update(v)
                if name=='held' and phase=='auto':
                    pairs[paths[clips[j]['name']]][k].update(v)
            windows.extend(examples)
            clips[j]['promoted']=promoted
            if j%5==0:
                print(name,j+1,len(clips))
    table={phase:{k:report(totals[phase,k]) for k in ARMS} for phase in sorted({p for p,k in totals})}
    assert table['auto']['focus']['frames']==sum(c['length'] for c in clips)
    if not trial:
        ref=read(PARENT_RUN/'viewer'/'full'/'metrics.json')[name]['groups']
        for p in table:
            for field in KEYS:
                for k in ('focus',):
                    assert table[p][k][field]==ref[p][k][field],(name,p,k,field)
        if name=='held':
            assert sum(w['target']>0 for w in windows)==288
    result=dict(groups=table,windows=windows,clips=clips,choice=digest(folder/'chosen.json'),
                ci=intervals(pairs) if not trial and pairs else {})
    atomic_json(folder/(name+'.json'),result)
    print(name,[(k,v['f1'],v['half'],v['successor_recall'],v['switches']) for k,v in table['auto'].items()])


@torch.no_grad()
def before_selection(net,grid,data,rows):
    """Post-hoc score display. Read no hidden row, emit no track or decision."""
    from metis_horizon import CENTERS,CORE,K,SLOTS,core_hint
    x,y=CENTERS.transpose(2,0,1)
    cut,at,anchor=data['counts'].T
    seen=np.flatnonzero((anchor==at)&((cut==-1)|((cut>0)&(at>=cut+20))))
    assert len(seen)==len(grid)+16*len(set(cut[cut>0]))
    hint=core_hint(data,seen)
    tiles_raw=np.empty((len(seen),SLOTS),'<f4')
    yband=np.digitize(y,[-12.,-4.,4.,12.])
    stripe=np.digitize(x,[38.,46.])
    # The 15 tiles only limit how many examples are drawn. Ranks are global
    # within the outer region, separately for the two prediction types.
    tiles=[np.flatnonzero((x>=28.)&(yband==a)&(stripe==b)) for a in range(5) for b in range(3)]
    outer=np.flatnonzero(~CORE)
    for base in range(0,len(seen),48):
        ids=seen[base:base+48]
        b=len(ids)
        logits,features=net.encode(torch.from_numpy(grid[at[ids]]),torch.from_numpy(hint[base:base+b]))
        raw=logits.sigmoid().reshape(b,-1,K).numpy()
        tiles_raw[base:base+b]=raw.reshape(b,-1)
        for lo,hi,quota in [(8,12,28),(0,8,20)]:
            all_scores=raw[:,outer,lo:hi].reshape(b,-1)
            best=np.partition(all_scores,-quota,axis=1)[:,-quota]
            eligible=raw[:,:,lo:hi]
            top=np.stack([eligible[:,cells].reshape(b,-1).argmax(1) for cells in tiles],1)
            width=hi-lo
            cells=np.stack([t[top[:,j]//width] for j,t in enumerate(tiles)],1)
            key=cells*K+lo+top%width
            peaks=np.take_along_axis(raw.reshape(b,-1),key,axis=1)
            rank=1+(all_scores[:,None,:]>peaks[:,:,None]).sum(2)
            cpu=torch.from_numpy((key+np.arange(b)[:,None]*SLOTS).reshape(-1))
            q,_=net.vectors(features,cpu)
            cm=np.rint(q.numpy().reshape(b,len(tiles),7,2)*100.).astype(int)
            left=((eligible>=best[:,None,None])&((x>=28.)&(y<-12.)).reshape(1,-1,1)).sum((1,2))
            for z,r in enumerate(ids):
                info=[round(float(best[z]),5),int(left[z]),
                      [[int(rank[z,t]),round(float(peaks[z,t]),5),cm[z,t].tolist()] for t in range(len(tiles))]]
                key='auto' if cut[r]<0 else str(cut[r])
                rows[at[r]][3].setdefault(key,[]).append(info)
                rows[at[r]][4][key]=base+z
    assert np.isfinite(tiles_raw).all()
    return tiles_raw


def lidar_view(dest,tag,net):
    """Supply display-only 1 m cells, with height kept separate, for exactly this clip."""
    prefix,n=tag.split('-')
    subset={'path':'held','expert':'fresh','old':'old'}[prefix]
    with np.load(CACHE/(subset+'-'+n+'.npz')) as packet:
        grid=packet['grid']
        signal=grid[:,:,:,4:6].reshape(-1,87*64,2)
    with np.load(OUT/'predictions'/(tag+'.npz')) as poses:
        ids=poses['ids']
    frames=score.source(subset)('frame')[ids]
    assert len(signal)==len(frames)
    result=[]
    for frame,bits in zip(frames,signal):
        high=bits[:,1]>0
        low=(bits[:,0]>0)&~high
        result.append([int(frame),np.flatnonzero(low).tolist(),np.flatnonzero(high).tolist(),{},{}])
    raw=before_selection(net,grid,read_map(subset,int(n)),result)
    scores=dest/(tag+'-scores.bin')
    tmp=scores.with_suffix('.tmp')
    raw.tofile(tmp)
    tmp.replace(scores)
    storage.WEB=dest
    storage.dump_clip(tag+'-returns',result)


def publish():
    from prepare_metis_cameras import build
    from export_metis_horizon_layers import export
    from export_metis_horizon_sd import export_roads,export_marker
    from export_metis_road_display import export as export_sections
    export_roads(dest)
    export_sections(dest)
    path=ROOT/('preview-cameras.json' if trial else 'cameras.json')
    if not path.is_file():
        build(trial)
    cameras=read(path)
    score.WEB=dest
    score.SRC=PARENT_RUN/'viewer'/'full'
    score.DISPLAY=ARMS
    choice=read(folder/'chosen.json')
    assert choice['sha']==digest(folder/'training.json')
    net=restore(folder,choice['epoch'])
    pack=dict(order=ARMS,trial=trial,choice=choice,cameras=cameras,training=read(folder/'training.json'))
    for name in SETS:
        item=read(folder/(name+'.json'))
        assert item['choice']==digest(folder/'chosen.json')
        agg=defaultdict(Counter)
        with mp.get_context('fork').Pool(min(6,len(item['clips']))) as pool:
            for c,(events,counts) in zip(item['clips'],pool.imap(score.validation,item['clips']),strict=True):
                assert cameras['clips'][c['name']]['frames']==c['length']
                lidar_view(dest,c['name'],net)
                export(dest,c['name'],net)
                export_marker(dest,c['name'])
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
    shutil.copyfile(Path(__file__).with_name('metis_horizon_replay.html'),tmp)
    tmp.replace(dest/'index.html')
    done='trial-ready' if trial else 'long-ready' if dest.name=='long' else 'complete'
    atomic_json(WEB/(done+'.json'),pack['held']['groups'])
    print('发布成功',dest)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    action=sys.argv[1]
    long_run=action.startswith('long-')
    if long_run:
        action=action[5:]
    trial=action.startswith('preview-')
    folder=ROOT/('trial' if trial else 'fit')
    dest=WEB/('trial' if trial else 'full')
    if long_run:
        folder=ROOT/'long'
        dest=WEB/'long'
    dest.mkdir(exist_ok=True)
    if action in ('dev','preview-dev'):
        choose(int(sys.argv[2]) if long_run else None)
    elif action in SETS:
        evaluate(action)
    elif action=='web':
        publish()
    elif action=='preview-score':
        for name in SETS:
            evaluate(name)
        publish()
    else:
        raise ValueError(action)
