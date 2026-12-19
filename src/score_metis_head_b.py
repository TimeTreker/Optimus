"""Same-frame lane queries, endpoint coverage, identity and independent dropout replays."""
from collections import Counter, defaultdict
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch

from train_metis_head_b import OUT, WEB, SIX, source, read, atomic_json, digest, groups
from predict_metis_heads import ARMS, manifests, stage
from decode_metis_v2 import associations, Identity
import metis_head_fusion as fusion
from decode_metis_v6 import Output,LocalIDs
from evaluate_metis_v2 import dump_clip
from metis_v2 import relative
from metis_map_v6 import transport
from report_metis_v6 import mark_wrong
from score_metis_v2 import measure, report, phases, cm, graph

PARTIAL=False
DISPLAY = ('guard', *ARMS, 'fusion')
FIELDS = ('tp','half','true_edges','pred','repeated','switches','fp_known','frames')
SETS = ('held','fresh','old')
SRC = SIX/'viewer'


def coverage(raw, y, positive):
    """Independent edge upper bound. No one-to-one assignment across different edges."""
    u,v=np.where(positive)
    if not len(u):
        return Counter()
    take=raw['confidence']>=.35
    d=np.linalg.norm(raw['center'][:,None]-y[None],axis=-1).mean(-1)
    counts=Counter()
    for key,limit in [('half_oracle',.5),('oracle',1.),('loose',2.5)]:
        ok=d<=limit
        left,right=ok[:,u],ok[:,v]
        counts[key]=int(((left.sum(0)*right.sum(0)-(left&right).sum(0))>0).sum())
        if key=='oracle':
            left,right=left[take],right[take]
            counts['kept']=int(((left.sum(0)*right.sum(0)-(left&right).sum(0))>0).sum())
    return counts


def direct(raw,pose,previous):
    keep=np.flatnonzero(raw['confidence']>=.35)
    q=raw['center'][keep]
    adj=np.unpackbits(raw['edges'],axis=1)[np.ix_(keep,keep)].astype(bool)
    streak=np.ones(len(q),'i4')
    if previous is not None and .001<pose[0]-previous.pose[0]<=.35:
        a,b=associations(previous.q,q,relative(previous.pose,pose),1.6)
        streak[b]+=previous.streak[a]
    return SimpleNamespace(q=q,links=adj,pose=pose,streak=streak,queries=keep)


def project(snapshot,pose):
    elapsed=float(pose[0]-snapshot.pose[0])
    assert elapsed>0.
    q,origin,_=transport(snapshot,pose)
    if elapsed>2.1:
        return q[:0],snapshot.links[:0,:0],{}
    adj=snapshot.links
    meta=Output(q,adj,np.arange(len(q)),adj,origin,np.full(len(q),elapsed)).meta()
    return q,adj,meta


def endpoints(count,assignment,positive):
    # Reuse the scorer's exact floating-point, one-to-one assignment.
    seen=assignment>=0
    count['paired']=int(positive[np.ix_(seen,seen)].sum())
    assert count['true_edges']<=count['paired']<=count['target_edges']


def failure(q,target,count):
    """Deepest reachable stage for a zero-hit window. Output candidates only."""
    if count['true_edges'] or not count['target_edges']:
        return None
    if count['paired']:
        return 'link'
    y,_,positive=target
    u,v=np.where(positive)
    near=np.linalg.norm(q.astype('f4')[:,None]-y[None],axis=-1).mean(-1)<=1.
    a,b=near[:,u],near[:,v]
    if (a.sum(0)*b.sum(0)>(a&b).sum(0)).any():
        return 'assignment'
    return 'single' if a.any() or b.any() else 'neither'


def scored(state,pose,target,raw=None,anchor=None,causes=None,key=None):
    if raw is None:
        q,adj,extra=project(anchor,pose)
    else:
        state.last=direct(raw,pose,state.last)
        q,adj=state.last.q,state.last.links
        extra={'queries':state.last.queries.tolist()}
    ids=state.ids.publish(q,pose)
    # The pose and predicted graph are final before scoring or reading any reference.
    y,known,positive=target
    cnt,state.score=measure(q,adj,ids,y,known,positive,state.score,pose)
    endpoints(cnt,state.score[-1],positive)
    if causes is not None:
        causes[key]=failure(q,target,cnt)
    wrong=mark_wrong(q,adj,target)
    assert len(wrong)==cnt['fp_known'] and cnt['true_edges']<=cnt['paired']
    view=dict(graph(q,adj,ids,cnt),switch=cnt['both']-cnt['stable'],wrong=wrong,**extra)
    return cnt,view


def new():
    return SimpleNamespace(ids=Identity(),last=None,score=None)


def inputs(name):
    return tuple(source(name)(k) for k in ('lane_count','lane_geometry','lane_links','frame'))


def target_for(arrays,i,ref):
    count,geometry,links,frame=arrays
    assert int(frame[i])==ref['frame']
    n=int(count[i])
    y=geometry[i,:n,0].astype('f4')
    known,positive=links[i,:,:n,:n].astype(bool)
    assert cm(y)==ref['ref']
    return y,known,positive&known


def fused(state,pose,target,outputs,baseline,causes=None):
    raw,out=outputs
    # Compare against a 1 cm export, allowing half a bin plus 1 mm of numeric drift,
    # then require exact link indices and the original raw score for each frame.
    coords=np.array(baseline['p']).reshape(-1,12,2)/100.
    assert raw.q.shape==coords.shape
    if getattr(state,'probe',False):
        state.coordinate_error=float(np.abs(raw.q-coords).max(initial=0))
    assert np.allclose(raw.q,coords,atol=.006,rtol=0)
    assert np.column_stack(np.where(raw.links)).tolist()==baseline['links']
    verify,raw_score=measure(raw.q,raw.links,np.arange(len(raw.q)),*target)
    assert [verify[k] for k in FIELDS[:5]]==baseline['counts'] and verify['fp_known']==len(baseline['wrong'])
    q,adj=out.q,out.links
    ids=state.ids.publish(q,pose)
    c,state.score=measure(q,adj,ids,*target,state.score,pose)
    endpoints(c,state.score[-1],target[-1])
    if causes is not None:
        endpoints(verify,raw_score[-1],target[-1])
        causes['guard']=failure(raw.q,target,verify)
        causes['fusion']=failure(q,target,c)
    wrong=mark_wrong(q,adj,target)
    assert len(wrong)==c['fp_known']
    return c,dict(graph(q,adj,ids,c),switch=c['both']-c['stable'],wrong=wrong,**out.meta())


def run_clip(job):
    name,index,clip=job
    key=clip['name']
    raw=read(SRC/(key+'.json'))
    assert len(raw)==clip['length']
    with np.load(OUT/'predictions'/(key+'.npz')) as files:
        a={k:files[k] for k in files}
    mapped=None if PARTIAL else fusion.applications(name,int(key.split('-')[1]),a,policy,networks)
    normal=a['normal']
    assert normal.shape==(len(ARMS),len(raw))
    total=defaultdict(Counter)
    rows,windows=[],[]
    main={k:new() for k in ARMS}
    fmap=SimpleNamespace(ids=LocalIDs(.45),score=None)
    ftrials={}
    trials={}
    snapshots={}
    cuts=[30,60] if name=='old' else [30]
    for j,r in enumerate(raw):
        y,known,positive=target=target_for(archives[name],a['ids'][j],r)
        pose=a['pose'][j]
        item=dict(image=r['image'],frame=r['frame'],sides=r['sides'],ref=r['ref'],blocked={},guard=r['guard'])
        branch=any((positive.sum(d)>1).any() for d in (0,1))
        for h,key1 in enumerate(ARMS):
            val,view=scored(main[key1],pose,target,normal[h,j])
            val.update(coverage(normal[h,j],y,positive))
            assert val['true_edges']<=val['paired']<=val['kept']<=val['oracle']<=val['loose']
            total['auto',key1].update(val)
            if branch:
                total['junction',key1].update(val)
            item[key1]=view
        if not PARTIAL:
            fc,item['fusion']=fused(fmap,pose,target,mapped[-1,j],r['guard'])
            total['auto','fusion'].update(fc)
            if branch:
                total['junction','fusion'].update(fc)
        if j+1 in cuts:
            ftrials[j+1]=deepcopy(fmap)
            trials[j+1]=deepcopy(main)
        for cut,states in trials.items():
            t=j-cut
            if not 0<=t<36:
                continue
            branch=r['blocked'][str(cut)]
            view=dict(guard=branch['full'])
            if t<20:
                view['elapsed']=float(pose[0]-a['pose'][cut-1,0])
            for h,k in enumerate(ARMS):
                state=states[k]
                if t<20:
                    c,view[k]=scored(state,pose,target,anchor=state.last)
                else:
                    if t==20:
                        state.last=None
                    c,view[k]=scored(state,pose,target,a[str(cut)][h,t-20])
                for tag in phases(t):
                    total[tag,k].update(c)
            if not PARTIAL:
                c,view['fusion']=fused(ftrials[cut],pose,target,mapped[cut,j],view['guard'])
                for tag in phases(t):
                    total[tag,'fusion'].update(c)
            item['blocked'][str(cut)]=view
        if name!='old' and j%10==9:
            if j>=10:
                elapsed=float(pose[0]-a['pose'][j-10,0])
                valid=j!=39 and abs(elapsed-1.)<.01
                assert valid==('sweep' in r)
                if valid:
                    view=dict(elapsed=elapsed,guard=r['sweep']['full'])
                    hit={'guard':view['guard']['counts'][2]}
                    causes={}
                    for k in ARMS:
                        c,view[k]=scored(new(),pose,target,anchor=snapshots[k],causes=causes,key=k)
                        total['timed',k].update(c)
                        hit[k]=int(c['true_edges'])
                    if not PARTIAL:
                        c,view['fusion']=fused(new(),pose,target,mapped[0,j],view['guard'],causes)
                        total['timed','fusion'].update(c)
                        hit['fusion']=int(c['true_edges'])
                    if not PARTIAL:
                        assert set(causes)==set(hit)
                        assert all(bool(causes[k])==(positive.any() and not n) for k,n in hit.items())
                    item['sweep']=view
                    windows.append(dict(clip=index,at=j,frame=r['frame'],target=int(positive.sum()),hits=hit,causes=causes))
            snapshots={k:v.last for k,v in main.items()}
        rows.append(item)
    dump_clip(clip['name'],rows)
    return total,windows


def qualify(d):
    stats=report(d)
    stats['half_recall']=d['half']/max(1,d['target_lanes'])
    assert 'paired' in d and 0<=d['true_edges']<=d['paired']<=d['target_edges']
    stats['conditional']=d['true_edges']/d['paired'] if d['paired'] else None
    return stats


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
    for l,r in [('base','tuned'),('tuned','point'),('tuned','wide'),('tuned','joint'),
                ('point','joint'),('wide','joint'),('joint','memory'),('base','memory'),('guard','fusion'),('pooled','joint')]:
        if r not in DISPLAY or l not in DISPLAY:
            continue
        out[l+'-'+r]=np.percentile(100*(aggregate(r)-aggregate(l)),[2.5,97.5],axis=1).T.tolist()
    return out


def evaluate():
    global archives,policy,networks
    if not PARTIAL:
        stage('使用开发集选择 V6 与 D 的融合权重，核对零修正对照。')
        policy=fusion.select()
        networks={i:fusion.restore(i) for i in (1,2)}
    torch.set_num_threads(1)
    done=read(OUT/'predicted.json')
    if PARTIAL:
        assert done['choices']==[digest(OUT.parent/'ranked.json')]
    else:
        assert done['choices']==[digest(p) for p in (OUT/'ranked.json',OUT/'expanded'/'ranked.json',OUT/'history'/'trained.json')]
    archives={k:inputs(k) for k in SETS}
    parent=read(SRC/'metrics.json')
    paths={'path-'+str(t['index']):t['path'] for t in groups()['held']}
    with mp.get_context('fork').Pool(12) as pool:
        for name in SETS:
            clips=[{k:c[k] for k in ('length','route','name')} for c in parent[name]['clips']]
            agg,windows=defaultdict(Counter),[]
            pairs=defaultdict(lambda:defaultdict(Counter))
            for j,(c,w) in enumerate(pool.imap(run_clip,[(name,i,clip) for i,clip in enumerate(clips)])):
                for idx,count in c.items():
                    agg[idx].update(count)
                    if name=='held' and idx[0]=='auto':
                        pairs[paths[clips[j]['name']]][idx[1]].update(count)
                if name=='held' and not PARTIAL:
                    ref=read(SRC/(clips[j]['name']+'.json'))
                    gc=pairs[paths[clips[j]['name']]]['guard']
                    gc.update(dict(target_lanes=c['auto','fusion']['target_lanes'],target_edges=c['auto','fusion']['target_edges']))
                    for frame in ref:
                        hit,half,link,pred,_=frame['guard']['counts']
                        gc.update(dict(tp=hit,half=half,true_edges=link,pred=pred))
                windows.extend(w)
                if j%10==0:
                    (print if PARTIAL else stage)(f'同帧复核 · {name}　{j+1} / {len(clips)} 段')
            assert len(windows)==dict(held=875,fresh=1121,old=0)[name]
            assert sum(w['target']>0 for w in windows)==dict(held=288,fresh=588,old=0)[name]
            table={tag:{k:qualify(agg[tag,k]) for k in DISPLAY[1:]} for tag in dict.fromkeys(x[0] for x in agg)}
            for tag,stats in table.items():
                if tag!='junction':
                    p=parent[name]['groups'][tag]['guard']
                    assert all(v['target_edges']==p['target_edges'] and v['target_lanes']==p['target_lanes'] for v in stats.values())
                    stats['guard']=p
            result=dict(clips=clips,groups=table,windows=windows,ci=intervals(pairs) if pairs else {})
            atomic_json(OUT/(name+'.json'),result)
            for key,c in table['auto'].items():
                print(name,key,c['f1'],c['half'],c['successor_recall'],c['switches'])


def validation(clip):
    rows=read(WEB/(clip['name']+'.json'))
    assert len(rows)==clip['length']
    events=[]
    agg=defaultdict(Counter)
    for j,r in enumerate(rows):
        path=WEB/r['image']
        origin=SRC/r['image']
        assert path.parent==WEB and origin.is_file()
        if not path.exists() or path.stat().st_size!=origin.stat().st_size:
            shutil.copyfile(origin,path)
        assert path.stat().st_size==origin.stat().st_size>0
        views=[('auto',r),*r['blocked'].items()]
        if 'sweep' in r:
            views.append(('sweep',r['sweep']))
        for mode,v in views:
            tags=['timed'] if mode=='sweep' else phases(None if mode=='auto' else j-int(mode))
            values=[]
            for k in DISPLAY:
                frame=v[k]
                n=len(frame['p'])
                assert n==len(set(frame['ids']))==frame['counts'][3]
                assert all(0<=a<n and 0<=b<n and a!=b for a,b in frame['links'])
                counts=[*frame['counts'],frame['switch'],len(frame['wrong'])]
                values.append(counts)
                for tag in tags:
                    agg[tag,k].update(dict(zip(FIELDS,[*counts,1])))
            if mode!='sweep':
                events.append([j,mode,values])
    return events,agg


def web():
    pack=dict(order=DISPLAY,partial=True) if PARTIAL else dict(order=DISPLAY,fusion=read(fusion.FIT/'selection.json'),maprun=read(fusion.FIT/'trained.json'))
    training=[read(WEB.parent/'training.json')] if PARTIAL else [read(WEB/k) for k in ('training.json','training-cd.json','memory.json')]
    pack['training']=training
    pack['epochs']=read(OUT.parent/'ranked.json')['selected'] if PARTIAL else read(OUT/'ranked.json')['selected']+read(OUT/'expanded'/'ranked.json')['selected']+training[-1]['selected']
    with mp.get_context('fork').Pool(10) as pool:
        for name in SETS:
            item=read(OUT/(name+'.json'))
            agg=defaultdict(Counter)
            for clip,(events,counts) in zip(item['clips'],pool.imap(validation,item['clips'])):
                clip['events']=events
                for key,c in counts.items():
                    agg[key].update(c)
            for tag,arms in item['groups'].items():
                if tag=='junction':
                    continue
                for k,v in arms.items():
                    assert [v[field] for field in FIELDS]==[agg[tag,k][field] for field in FIELDS],(tag,k,v,agg[tag,k])
            pack[name]=item
            print('checked',name,len(item['clips']))
    effects=OUT/'field-effects.json'
    if not PARTIAL and effects.exists():
        change=read(effects)
        assert change['predictions']==digest(OUT/'predicted.json')
        for group in SETS:
            for comparison,item in change[group].items():
                for i,key in zip((0,7),comparison.split('-')):
                    for col in ('tp','pred','half','target_lanes','true_edges','target_edges','fp_known','repeated','frames'):
                        assert item['scores'][i][col]==pack[group]['groups']['auto'][key][col],(group,key,col)
        dump_clip('field-effects',change)
        pack['effects']=change
    dump_clip('metrics',pack)
    files=[('metis_heads.html','index.html')]
    if not PARTIAL:
        files.append(('metis_head_progress.html','training.html'))
    for source_file,name in files:
        tmp=WEB/(name+'.tmp')
        shutil.copyfile(source_file,tmp)
        tmp.replace(WEB/name)
    if not PARTIAL:
        stage('回放和逐帧指标核对完成，共 130 段。')


def smoke():
    from cache_topology_v11 import DT
    from prepare_fusion5k import base_scene
    from torch.nn import functional as F
    torch.set_num_threads(2)
    scene,_=base_scene()
    scene.eval()
    parts=groups()
    for name in SETS:
        get=source(name)
        arrays=inputs(name)
        count=0
        for tag,ids,prev,dx,poses in manifests(name,parts):
            assert np.all((prev>=ids[0])&(prev<=ids)) and len(ids)>65
            assert np.all(np.diff(poses[:,0])>0)
            count+=len(ids)
            if count>len(ids):
                continue
            paired=np.stack([prev[:2],ids[:2]],axis=-1)
            s,y=scene.encoder.align_bev_history(torch.from_numpy(get('bev')[paired]).float(),
                    torch.from_numpy(get('detail')[paired]).float(),torch.from_numpy(dx[:2]).float(),
                    use_odometry_prior=True)
            x=s+scene.traffic.readout_gain*scene.traffic.fusion(torch.cat([s,F.avg_pool2d(y,2)],1))
            from predict_metis_heads import pack
            raw=pack(scene.traffic.graph(x,y))
            assert raw.dtype==DT and raw.shape==(2,)
            reference=read(SRC/(tag+'.json'))
            state=new()
            for j in range(2):
                target=target_for(arrays,ids[j],reference[j])
                scores,_=scored(state,poses[j],target,raw[j])
                assert scores['paired']<=coverage(raw[j],target[0],target[2])['oracle']
            tgt=target_for(arrays,ids[11],reference[11])
            _,view=scored(state,poses[11],tgt,anchor=state.last)
            assert view['counts'][3]==len(view['ids'])
        print(name,count,tag)
    print('contracts ok')


def verify_one(job):
    name,tag,ids,pose=job
    graph0=fusion.read_map(name,int(tag.split('-')[1]))
    raw=read(SRC/(tag+'.json'))
    assert len(ids)==len(raw)
    controls=Counter()
    duplicate=(graph0['q'],graph0['q'],graph0['q'])
    for cut,j,view,_ in fusion.frames(graph0,duplicate):
        r=raw[j]
        v=r['guard'] if cut==-1 else r['sweep']['full'] if cut==0 else r['blocked'][str(cut)]['full']
        target=target_for(archives[name],ids[j],r)
        try:
            test=new()
            test.probe=True
            fused(test,pose[j],target,(view,view),v)
            controls['max']=max(controls['max'],test.coordinate_error)
        except AssertionError as err:
            raise ValueError((tag,cut,j,v['counts'])) from err
        controls[cut]+=1
    return controls


def check_maps():
    global archives
    archives={k:inputs(k) for k in SETS}
    parts=groups()
    torch.set_num_threads(1)
    with mp.get_context('fork').Pool(10) as pool:
        for name in SETS:
            counts=Counter()
            jobs=[(name,tag,ids,t) for tag,ids,_,_,t in manifests(name,parts)]
            for c in pool.imap(verify_one,jobs):
                counts['max']=max(counts['max'],c.pop('max'))
                counts.update(c)
            assert counts[-1]==dict(held=9857,fresh=12804,old=5000)[name]
            assert counts[0]==dict(held=875,fresh=1121,old=0)[name]
            assert counts[30]==36*len(jobs) and counts[60]==(1800 if name=='old' else 0)
            print('V6 exact scores',name,dict(counts))


if __name__=='__main__':
    import evaluate_metis_v2 as storage
    mode=sys.argv[1]
    if mode.endswith('-ab'):
        PARTIAL=True
        ARMS=ARMS[:3]
        DISPLAY=('guard',*ARMS)
        mode=mode[:-3]
        OUT=OUT/'absite'
        WEB=WEB/'ab'
        WEB.mkdir(exist_ok=True)
    storage.WEB=WEB
    with torch.inference_mode():
        {'dev':smoke,'verify':check_maps,'report':evaluate,'web':web}[mode]()
