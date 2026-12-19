"""Compare three extended-context arms on unchanged core-region reference lanes only."""
import base64
from collections import Counter,defaultdict
from pathlib import Path
import multiprocessing as mp
import shutil
import sys
import cv2
import numpy as np
import torch

from train_metis_head_b import OUT,groups,read,digest,atomic_json
from prepare_metis_extent import ROOT,WEB,PILOT,PARENT_RUN,CHECKPOINT
from train_metis_extent import packet,restore,EPOCHS
from metis_extent import ARMS as METHODS
from metis_extent_raster import CORE
from metis_map_v4 import axes
from metis_head_fusion import frames,read_map,quality
from decode_metis_v7 import estimates,predict,correct,Tracks
from decode_metis_v2 import Identity
from profile_metis_v7 import gain
from score_metis_v2 import measure,report,phases,graph
from report_metis_v6 import mark_wrong
import score_metis_head_b as score
import evaluate_metis_v2 as storage
import report_metis_native as native

ARMS=('v7h','n256',*METHODS)
MASKS={'limited':'uniform','local':'focus'}
SETS=('held','fresh','old')
KEYS=native.KEYS


def setup():
    native.load_previous()
    setup=read(PARENT_RUN/'fit'/'chosen.json')
    assert setup['epoch']==8 and setup['config']==[1.,.38]
    assert read(folder/'training.json')['teacher']==digest(CHECKPOINT)


def heatmaps(logits,cropped):
    # Score display only. Remove the positive weight shift for a common colour scale.
    probs=(logits-logits.new_tensor([5.,24.]).log()).sigmoid().numpy()
    if cropped:
        probs[:,~CORE]=0
    result=[]
    for frame in probs:
        a,b=frame[::-1].transpose(2,0,1)
        red=np.clip((b-.009)*6.,0.,1.)
        blue=np.clip((a-.045)*1.65,0.,1.)
        image=np.empty((*a.shape,4),'u1')
        image[:,:,:3]=[170,129,2]
        image[red>blue*.57,:3]=[16,119,235]
        image[:,:,3]=np.rint(np.maximum(blue,red)*228)
        ok,buf=cv2.imencode('.png',image)
        assert ok
        result.append(base64.b64encode(buf).decode('ascii'))
    return result


@torch.inference_mode()
def streams(name,idx,pose,models,rows=None):
    data=read_map(name,idx)
    b=packet(f'{name}-{idx}',False)
    records={}
    basis=axes(data['q']).transpose(0,2,1)
    def add(key,offset,confidence,edge):
        move=offset.numpy()@basis
        move[~b['seen'].numpy()]=0.
        records[key]=estimates(data,(move,confidence.sigmoid().numpy(),b['pair'].numpy(),
                                edge.sigmoid().numpy(),b['r'][:,3].numpy()*4,b['w'].numpy()>0))
    add('n256',b['base'],b['conf'],b['edge'])
    for key,(arm,net) in models.items():
        pred,maps=net(b,arm=='crop')
        add(key,*pred)
        if rows is not None and key in METHODS:
            for r,png in zip(rows,heatmaps(maps,arm=='crop'),strict=True):
                r['map'][arm]=png
    base=estimates(data,predict(data,pose,native.prior))
    tracker=Tracks(native.mode)
    bridge={}
    for (cut,j,view,_),hist,row in zip(frames(data,(data['q'],)*3),base,data['counts'],strict=True):
        hidden=j>row[2]
        dt=pose[j,0]-pose[row[2],0]
        factor=gain(native.profile,dt) if hidden else 1.
        baseline=correct(view,hist,(factor,.38,0) if hidden else native.observed)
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
            candidates[key]=native.decode(view,ref,pred,factor,hidden,(1.,.38))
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
    setup()
    archive=score.inputs('dev')
    entries=groups()['dev']
    epochs=[2] if trial else [2,4,EPOCHS]
    if trial:
        entries=entries[:PILOT['dev']]
    nets={(n,ep):(n,restore(folder,n,ep)) for ep in epochs for n in METHODS}
    total=defaultdict(Counter)
    with mp.get_context('fork').Pool(min(8,len(entries))) as pool:
        for j,counts in enumerate(pool.imap(dev_clip,entries)):
            for k,c in counts.items():
                total[k].update(c)
            if j%5==0:
                print('开发集',j+1,len(entries))
    def summarize(key):
        return dict(auto=report(total[-1,key]),timed=report(total[0,key]))
    baseline=summarize('n256')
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
        arms={n:summarize((n,ep)) for n in METHODS}
        value=np.mean([rank(v) for v in arms.values()])
        rows.append(dict(epoch=ep,arms=arms,score=float(value)))
    best=max(rows,key=lambda v:v['score'])
    choice=dict(epoch=best['epoch'],config=[1.,.38],baseline=baseline,rows=rows,
                sha=digest(folder/'training.json'))
    atomic_json(folder/'chosen.json',choice)
    print('核心区共同选模',choice['epoch'],choice['config'])

ZONE_NAMES=('front','rear','lateral','inner')


def edge_zones(target):
    """Post-hoc only. A join spanning two borders is counted at its closest one."""
    u,w=np.where(target[-1])
    ends=np.stack([target[0][u,-1],target[0][w,0]],axis=1)
    x,s=ends[:,:,0],ends[:,:,1]
    margin=np.stack([28.-x,8.+x,16.-np.abs(s)],-1).min(1)
    return u,w,np.where(margin.min(1)<=2.,margin.argmin(1),3)


def split_hits(c,zones,match,track,links):
    u,w,region=zones
    lookup={int(t):i for i,t in enumerate(track)}
    assert len(lookup)==len(track) and -1 not in lookup
    ix=np.array([lookup.get(int(t),-1) for t in match],dtype=int)
    a,b=ix[u],ix[w]
    both=(a>=0)&(b>=0)
    hit=np.zeros(len(a),bool)
    hit[both]=links[a[both],b[both]]
    assert (len(hit),int(both.sum()),int(hit.sum()))==(c['target_edges'],c['paired'],c['true_edges'])
    for i,k in enumerate(ZONE_NAMES):
        c['zone_'+k]=int((region==i).sum())
        c['hit_'+k]=int((hit&(region==i)).sum())


def evaluate_clip(job):
    name,number,clip=job
    tag=clip['name']
    index=int(tag.split('-')[1])
    with np.load(OUT/'predictions'/(tag+'.npz')) as rec:
        ids,pose=rec['ids'],rec['pose']
    rows=[]
    old=read(PARENT_RUN/'viewer'/'full'/(tag+'.json'))
    for item in old:
        rows.append(dict(frame=item['frame'],image=item['image'],ref=item['ref'],sides=item['sides'],blocked={},map={}))
    total=defaultdict(Counter)
    previous={}
    cases=[]
    for cut,j,view,base,track,factor,hidden,signals in streams(name,index,pose,nets,rows):
        predicted={'v7h':base}
        for k,pred in signals.items():
            predicted[k]=native.decode(view,base,pred,factor,hidden,choice['config'])
        # Freeze all outputs before accessing reference geometry or matching.
        row=rows[j]
        target=score.target_for(archive,ids[j],row)
        zones=edge_zones(target)
        src=old[j] if cut==-1 else old[j]['sweep'] if not cut else old[j]['blocked'][str(cut)]
        dest={'elapsed':src['elapsed']} if 'elapsed' in src else {}
        phases_here=['timed'] if cut==0 else phases(None if cut==-1 else j-cut)
        hits,causes={},{}
        for k,v in predicted.items():
            c,state=measure(v.q,v.links,track,*target,previous.get((cut,k)) if cut else None,pose[j])
            score.endpoints(c,state[-1],target[-1])
            split_hits(c,zones,state[-1],track,v.links)
            if cut:
                previous[cut,k]=state
            else:
                hits[k]=c['true_edges']
                causes[k]=score.failure(v.q,target,c)
            c['added']=int(v.links.sum()-base.links.sum())
            for phase in phases_here:
                total[phase,k].update(c)
            if k in MASKS:
                continue
            wrong=mark_wrong(v.q,v.links,target)
            assert len(wrong)==c['fp_known']
            obj=graph(v.q,v.links,track,c)
            obj.update(v.meta(),switch=c['both']-c['stable'],wrong=wrong)
            if k in ('v7h','n256'):
                for col in ('p','links','counts','switch','ids','wrong'):
                    assert obj[col]==src[k][col],(tag,k,cut,j,col)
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
    for l,r in [('n256','focus'),('n256','crop'),('crop','uniform'),('crop','focus'),('uniform','focus'),
                ('limited','uniform'),('local','focus')]:
        out[l+'-'+r]=np.percentile(100*(aggregate(r)-aggregate(l)),[2.5,97.5],axis=1).T.tolist()
    return out


def evaluate(name):
    global nets,archive,choice
    setup()
    storage.WEB=dest
    choice=read(folder/'chosen.json')
    assert choice['sha']==digest(folder/'training.json')
    nets={n:(n,restore(folder,n,choice['epoch'])) for n in METHODS}
    # Evaluation only. Same learned parameters, same frozen 256 features and same core.
    # Suppress outside inputs and stem activations exactly as in the crop control.
    nets.update({key:('crop',nets[parent][1]) for key,parent in MASKS.items()})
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
        ref=read(PARENT_RUN/'viewer'/'full'/'metrics.json')[name]['groups']
        for p in table:
            for field in KEYS:
                for k in ('v7h','n256'):
                    assert table[p][k][field]==ref[p][k][field],(name,p,k,field)
        if name=='held':
            assert sum(w['target']>0 for w in windows)==288
    masked={p:{k:report(totals[p,k]) for k in MASKS} for p in table}
    for p in masked:
        for k,c in masked[p].items():
            for field in ('pred','target_edges','target_lanes','frames'):
                assert c[field]==table[p][MASKS[k]][field]
    result=dict(groups=table,masked=masked,windows=windows,clips=clips,choice=digest(folder/'chosen.json'),
                ci=intervals(pairs) if not trial and pairs else {})
    atomic_json(folder/(name+'.json'),result)
    print(name,[(k,v['f1'],v['half'],v['successor_recall'],v['switches']) for k,v in table['auto'].items()])


def publish():
    score.WEB=dest
    score.SRC=PARENT_RUN/'viewer'/'full'
    score.DISPLAY=ARMS
    choice=read(folder/'chosen.json')
    assert choice['sha']==digest(folder/'training.json')
    pack=dict(order=ARMS,trial=trial,choice=choice,training=read(folder/'training.json'))
    for name in SETS:
        item=read(folder/(name+'.json'))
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
    shutil.copyfile(Path(__file__).with_name('metis_extent_replay.html'),tmp)
    tmp.replace(dest/'index.html')
    atomic_json(WEB/('trial-ready.json' if trial else 'complete.json'),pack['held']['groups'])
    print('发布成功',dest)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    action=sys.argv[1]
    trial=action.startswith('preview-')
    folder=ROOT/('trial' if trial else 'fit')
    dest=WEB/('trial' if trial else 'full')
    dest.mkdir(exist_ok=True)
    if action in ('dev','preview-dev'):
        choose()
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
