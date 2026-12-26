"""Compare raw V1.33 predictions against both archived V1.31 controls.

Each output record is generated after forward. The live model has no access to
the evaluation labels, archived masks or future observations.
"""
from collections import Counter
import time
import torch
from evaluate_acs_v131 import (DEST, save, read, score, group_report, current_scan)
from test_acs_v132 import PUBLIC

from functools import lru_cache
from pathlib import Path
import numpy as np
from evaluate_acs_v131 import Stream,amp,attach_packet,png,combine,prediction,digest
from targets_acs_v133 import Supervision,HORIZONS


@lru_cache(None)
def map_id():
    return digest(Path('/town.xodr').read_bytes())


def candidate(f,p,known):
    # Read-only inspection. No class threshold can modify occupancy or SD.
    if f.local_prior is None:return
    sd=f.local_prior.road.numpy()[:,5:7]
    axis=np.arange(8)*np.pi/2
    vectors=np.stack((np.cos(axis),np.sin(axis)),1)
    mass=p*known[:,None]
    def pool(a):
        return a.reshape(8,25,4,25,-1).sum((1,3)).reshape(32,-1)
    mag=pool(mass.sum(-1))
    axis=pool(mass@vectors)/np.maximum(mag,1e-8)
    a=np.linalg.norm(axis,axis=1)
    b=np.linalg.norm(sd,axis=1)
    dot=(axis*sd).sum(1)
    diff=np.rad2deg(np.arccos(np.clip(dot/(a*b).clip(1e-8),-1,1)))/2
    weight=a*b*mag.ravel()/(mag.ravel()+10)
    k=int(np.argmax(weight*diff))
    if weight[k]<=0:return
    return dict(tile=k,deg=round(float(diff[k]),2),support=round(float(weight[k]),4),
                source=f.local_prior.source,sigma=f.local_prior.sigma,
                map=map_id(),frame=f.frame,read_us=f.deadline)


def diagnostics(y,f,j,p):
    sums=Counter()
    def compare(key,truth,prediction,valid):
        sums[key+'_gt']=int(np.count_nonzero(valid&truth))
        sums[key+'_tp']=int(np.count_nonzero(valid&truth&prediction))
        sums[key+'_fp']=int(np.count_nonzero(valid&~truth&prediction))
    def label(k):return y[k][j].numpy()
    roi=label('maps')[:,0]>0
    valid=label('valid')[0]
    vox=label('voxel')
    compare('voxel',vox==2,p['voxel']>=.5,(vox>0)&valid)
    flow=label('flow')
    speed=flow[:,1]>0
    seen=roi&(flow[:,0]>0)
    compare('moving',speed,p['moving']>=.5,seen)
    sums['moving_epe']=float(np.linalg.norm(flow[:,2:]-p['velocity'],axis=1)[speed&seen].sum())
    sem=label('semantic')
    compare('movable',sem==2,p['movable']>=.5,(sem>0)&valid)
    for t,h in enumerate(HORIZONS):
        truth=label('forecast')[:,t]
        compare('future'+str(h),truth==2,p['future'][:,t]>=.5,(truth>0)&valid)
    for t,key in enumerate(('mark','stop','signal','crossing')):
        compare(key,label('elements')[:,t]>0,p['elements'][:,t]>=.5,roi)
    for t,key in enumerate(('direction','links')):
        truth=(label('topology')[:,t,None]&(1<<np.arange(8)))!=0
        compare(key,truth,p[key]>=.5,roi[:,None])
    stale=(~p['known'])&p['static_support']&roi
    compare('remembered_road',label('maps')[:,1]>0,p['road']>=.5,stale)
    sums['remembered_cells']=int(stale.sum())
    return dict(sums)


def layers(f,p):
    def pack(x):
        return png(np.rint(x*255).clip(0,255))
    bits=1<<np.arange(8)
    out={k:pack(p[k]) for k in ('dynamic','static','unresolved','movable')}
    out.update({'t'+str(h):pack(p['future'][:,i]) for i,h in enumerate(HORIZONS)})
    out['voxel']=png(((p['voxel']>=.5)*bits).sum(1))
    out['elements']=png(((p['elements']>=.5)*bits[:4]).sum(1))
    out['links']=png(((p['links']>=.5)*bits).sum(1))
    out['axis']=png(((p['direction']>=.5)*bits).sum(1))
    out['slow']=png(np.where(p['static_support'],1+((f.deadline-p['semantic_time'])/50000).clip(0,240),0))
    return out


def replay(models,device,entry,limit=None,interrupt=lambda:None):
    clip=Stream(entry,0,hold=-1,drop=False,supervise=False)
    teacher=Supervision(Stream(entry,0,hold=-1,drop=False))
    end=min(limit or entry['n'],entry['n'])
    states={k:None for k in models}
    for a in range(0,end,10):
        interrupt()
        b=min(end,a+10)
        raw,*_=clip.window(a,b,False)
        attach_packet(entry,raw)
        results={}
        with torch.no_grad(),amp(device):
            for k,net in models.items():
                if k!='joint':
                    states[k],results[k]=prediction(net,raw,states[k])
                    continue
                out=net(raw,states[k])
                states[k]=out['state']
                probs={key:out[key].float().sigmoid().cpu().numpy() for key in
                    ('moving','movable','voxel','future','elements','links','direction','road')}
                probs.update({key:out[key].cpu().numpy() for key in
                    ('known','static_support','semantic_time','velocity','dynamic','static','unresolved')})
                c=(out['chart']>=0).cpu().numpy()
                occ=out['label'].cpu().numpy()
                h=out['height'].float().cpu().numpy()
                conflict=out['conflict'].byte().cpu().numpy()
                assert np.isfinite(h).all() and torch.isfinite(out['chart']).all()
                results[k]=[(png(combine(o,u)),png(np.rint(v*80).clip(0,255)),png(m))
                            for o,u,v,m in zip(occ,c,h,conflict)]
                del out
        y=teacher.add(a,b,teacher.clip.supervision.batch(a,b))
        for j,f in enumerate(raw[0]):
            assert f.index==a+j
            p={k:v[j] for k,v in probs.items()}
            pred={key:{name:t[j][i] for name,t in results.items()} for i,key in enumerate(['masks','heights','conflicts'])}
            pred.update(layers=layers(f,p),diagnostics=diagnostics(y,f,j,p),
                        sd_review=candidate(f,p['direction'],p['static_support']))
            yield f,pred


def auxiliary(dest,items):
    total=Counter()
    review=[]
    for item in items:
        for row in read(dest/item['tag']/'frames.json'):
            if not row['valid']:continue
            total.update(row['diagnostics'])
            if row['sd_review']:
                review.append(dict(tag=item['tag'],index=row['index'],**row['sd_review']))
    review.sort(key=lambda d:-d['deg']*d['support'])
    return dict(totals=dict(total),review=review[:25],available=len(review),external_writes=0)


REF = DEST/'e45'
OUT = PUBLIC/'review'
SOURCES = dict(v17='initial', initial='joint')
KEYS = 'n inside in_hit in_bad in_fp raised raised_hit raised_bad low low_bad low_hit road_gt road_tp road_union f_hit f_union long samples occ fp hit'.split()


def plan_for(group):
    if group in (4,45):
        return ('quick','validation','blind','g4')
    return ('quick',)


def stage(group,split):
    return 't'+str(group)+dict(quick='',validation='a',blind='b',g4='dev')[split]


def frame_score(tag,f,out):
    old=read(REF/tag/f'{f.index}.json')
    assert old['tag']==tag and old['frame']==f.frame and old['index']==f.index
    assert old['fresh']==(current_scan(f) is not None)
    d={k:old[k] for k in ('tag','index','frame','path','split','valid','fresh','fixed','cells')}
    for key in ('masks','heights','conflicts'):
        d[key]=dict(joint=out[key]['joint'],**{k:old[key][model] for k,model in SOURCES.items()})
    d.update({k:out[k] for k in ('layers','diagnostics','sd_review')})
    result=score(d)
    if d['valid']:
        for k,m in SOURCES.items():
            assert all(result['scores'][k].get(n,0)==old['scores'][m].get(n,0) for n in KEYS)
    return result


def examples(root,items):
    groups={k:{} for k in ('all','fresh','late')}
    for item in items:
        for row in read(root/item['tag']/'frames.json'):
            if not row['valid']: continue
            a,b=[row['scores'][k] for k in ('initial','joint')]
            for name,k,metric,focus,direction in (
                ('rescue','raised_hit','raised_hit','inside',1),('loss','raised_hit','raised_hit','inside',-1),
                ('risk','raised_bad','raised_bad','inside',-1),('bad','raised_bad','raised_bad','inside',1),
                ('gain','in_hit','road_hit','inside',1),('miss','in_hit','road_hit','inside',-1),
                ('save','in_bad','road_bad','inside',-1),('clear','in_bad','road_bad','inside',1),
                ('road','road_tp','road','road',1),('free','f_hit','free','free',1)):
                x,y=a[k],b[k]
                if focus!='inside':
                    den='road_union' if focus=='road' else 'f_union'
                    if not (a[den] and b[den]):continue
                    x/=a[den]
                    y/=b[den]
                delta=(y-x)*direction
                for clock in ('all','fresh' if row['fresh'] else 'late'):
                    if delta>groups[clock].get(name,{}).get('delta',0):
                        groups[clock][name]=dict(tag=item['tag'],frame=row['frame'],before=x,after=y,
                              fresh=row['fresh'],delta=delta,metric=metric,focus=focus)
    return groups


def evaluate(net,m,group,s,interrupt,report,checkpoint):
    rng=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    db={e['tag']:e for e in m['train']+m['dev']}
    results={}
    try:
        net.eval()
        for split in plan_for(group):
            archive=read(REF/(split+'.json'))
            clips=archive['clips']
            assert archive['trained']==440756
            if group==0:
                clips=[dict(c,n=30) for c in clips]
            name=stage(group,split)
            dest=OUT/name
            dest.mkdir(parents=True,exist_ok=True)
            targets=dest/'checkpoint.json'
            signature=dict(group=group,trained=s['frames'],sha=checkpoint)
            if targets.exists():
                assert read(targets)==signature
            else:
                save(targets,signature)
            total=sum(e['n'] for e in clips)
            seen=0
            report('evaluate',stage_key=name,dev_frames=0,dev_total=total)
            for item in clips:
                interrupt()
                tag=item['tag']
                folder=dest/tag
                folder.mkdir(exist_ok=True)
                if not (folder/'frames.json').exists():
                    records=[]
                    for f,pred in replay({'joint':net},'cuda',db[tag],item['n'],interrupt):
                        row=frame_score(tag,f,pred)
                        assert str(row['path'])==item['path'] and row['split']==item['split']
                        save(folder/f'{f.index}.json',row)
                        records.append({k:row[k] for k in ('tag','index','frame','path','split','valid','fresh','scores','diagnostics','sd_review')})
                        seen+=1
                        if seen%50==0:
                            report('evaluate',stage_key=name,dev_frames=seen,dev_total=total)
                    assert len(records)==item['n']
                    save(folder/'frames.json',records)
                else:
                    assert len(read(folder/'frames.json'))==item['n']
                    seen+=item['n']
            assert seen==total
            summary=group_report(dest,name,clips,s['frames'],None)
            if group:
                for k,mapping in SOURCES.items():
                    for clock in ('all','fresh','late'):
                        assert all(summary['groups'][clock][k][n]==archive['groups'][clock][mapping][n] for n in KEYS)
            summary['auxiliary']=auxiliary(dest,clips)
            summary['examples']=examples(dest,clips)
            summary['cases']=summary['examples']['all']
            summary['controls']={'v17':'V1.31-004','initial':'V1.31-045','joint':'V1.33'}
            save(dest/(name+'.json'),summary)
            save(dest/'ready.json',signature)
            results[split]=summary['rates']
            print('EVAL',name,total,results[split]['joint'],flush=True)
    finally:
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state(gpu)
        net.train()
    return results
