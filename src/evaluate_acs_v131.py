"""Direct network readout. The baseline and references are opened after the forward pass."""
import base64,csv,sys,os
from pathlib import Path
from collections import Counter,defaultdict
import torch,numpy as np,cv2
from joint_acs_v131 import setup,SEED,PRIOR,VERSION,WEB,ROOT,read,save,digest
from evaluate_acs_v113 import counts,decode,combine,png,amp,current_scan
from evaluate_acs_v115 import regions,zones
from acs_v12_labels import Stream
from acs_v17 import attach_packet
from acs_v12_loss import depth_pairs

MODELS=('v17','initial','joint')
DEST=WEB/'review'
SPLITS=('validation','blind','g4')
def div(x,y):
    return x/y if y else None


def rates(s):
    return dict(iou=div(s['hit'],s['occ']+s['fp']),recall=div(s['hit'],s['occ']),
        precision=div(s['hit'],s['hit']+s['fp']),road=div(s['road_tp'],s['road_union']),
        coverage=div(s['road_tp'],s['road_gt']),edge=div(s['edge_hit'],s['edge_gt']),
        edge_precision=div(s['edge_valid'],s['edge_pred']),gap=div(s['long'],s['samples']),
        free=div(s['f_hit'],s['f_union']),raised=div(s['raised_hit'],s['raised']),
        divider=div(s['divider_tp'],s['divider_union']),height=div(s['h_sum'],s['h_n']))


def score(d):
    y=decode(d['fixed'])
    core=(y&32)>0
    reg=zones(y)
    d['scores']={}
    for n,p in d['masks'].items():
        z=decode(p)
        c=counts(y,z,d['cells'])
        c.update(regions(y,z,reg))
        a=(y&16)>0;b=(z&16)>0
        c.update(divider_tp=int((core&a&b).sum()),divider_union=int((core&(a|b)).sum()))
        if n in d['heights']:
            h=decode(d['heights'][n]).astype(float)/80.
            # Same quantisation for both exported heights. No height on newly inferred unknown labels.
            for cell in d['cells']:
                if cell.get('raised') or cell.get('flat'):
                    c.update(h_n=1,h_sum=abs(float(h[cell['k']])-max(0.,cell['h'])))
        for key in ('raised','raised_hit','raised_bad','low','low_hit','low_bad','h_n','h_sum'):
            c.setdefault(key,0)
        d['scores'][n]=dict(c)
    return d


def prediction(net,raw,state):
    out=net(raw,state)
    c=(out['chart']>=0).cpu().numpy()
    occ=out['label'].cpu().numpy()
    h=out['height'].float().cpu().numpy()
    assert np.isfinite(h).all() and torch.isfinite(out['chart']).all()
    conflict=out['conflict'].byte().cpu().numpy()
    result=[(png(combine(o,a)),png(np.rint(v*80).clip(0,255)),png(m)) for o,a,v,m in zip(occ,c,h,conflict)]
    return out['state'],result


def replay(models,device,entry,limit=None,interrupt=lambda:None):
    tag=entry['tag']
    clip=Stream(entry,0,hold=-1,drop=False,supervise=False)
    end=min(limit or entry['n'],entry['n'])
    states={k:None for k in models}
    for a in range(0,end,10):
        interrupt()
        b=min(end,a+10)
        raw,*_=clip.window(a,b,False)
        attach_packet(entry,raw)
        # Each model has its own temporal state. No labels, prior masks or next-frame poses.
        results={}
        with torch.no_grad(),amp(device):
            for k,net in models.items():
                states[k],results[k]=prediction(net,raw,states[k])
        for j,f in enumerate(raw[0]):
            assert f.index==a+j
            yield f,{key:{name:t[j][i] for name,t in results.items()} for i,key in enumerate(['masks','heights','conflicts'])}


def merge(f,pred,tag):
    d=read(PRIOR/tag/f'{f.index}.json')
    assert d['tag']==tag and d['frame']==f.frame and d['index']==f.index
    assert bool(current_scan(f) is not None)==d['fresh']
    obj={k:d[k] for k in ('tag','path','frame','index','fixed','cells','valid','split','fresh')}
    for k in pred:obj[k]=dict(v17=d[k]['v17'],**pred[k])
    r=score(obj)
    if r['valid']:
        for key in ('n','hit','occ','fp','bad','raised','raised_hit','raised_bad','long','road_tp','f_hit','f_union'):
            assert r['scores']['v17'][key]==d['scores']['v17'][key],(tag,f.index,key)
    return r


def group_report(dest,name,clips,trained,split):
    groups=defaultdict(lambda:defaultdict(Counter))
    examples={}
    columns='n road_gt road_tp road_union edge_hit edge_valid edge_pred edge_gt long samples hit occ fp bad in_fp in_bad in_hit inside f_hit f_union raised raised_hit raised_bad low low_hit divider_tp divider_union h_sum h_n unknown'.split()
    target=dest/(name+'.csv')
    fresh=0
    with target.with_suffix('.part').open('w') as fp:
        w=csv.writer(fp)
        w.writerow(['split','path','tag','index','frame','fresh','model',*columns])
        for e in clips:
            records=read(dest/e['tag']/'frames.json')
            assert len(records)==e['n']
            for row in records:
                if not row['valid']:continue
                buckets=['all','fresh' if row['fresh'] else 'late','path-'+str(row['path'])]
                if split is not None:buckets.append('far' if row['index'] in split[row['tag']] else 'near')
                fresh+=int(row['fresh'])
                for n,c in row['scores'].items():
                    for key in buckets:groups[key][n].update(c)
                    w.writerow([name,row['path'],row['tag'],row['index'],row['frame'],int(row['fresh']),n,*[c[k] for k in columns]])
                old,new=[row['scores'][n] for n in ['v17','joint']]
                for k,metric,task,sgn in [('rescue','raised_hit','inside',1),('risk','raised_bad','inside',-1),
                    ('gain','hit','occ',1),('loss','hit','occ',-1),('bad','raised_bad','inside',1),
                    ('false','in_fp','inside',1),('road','road_tp','road',1),('gap','long','boundary',1)]:
                    v=sgn*(new[metric]-old[metric])
                    if v>0 and v>examples.get(k,{}).get('delta',0):
                        examples[k]=dict(tag=row['tag'],frame=row['frame'],metric=metric,focus=task,delta=v)
    target.with_suffix('.part').replace(target)
    paths=sorted(k[5:] for k in groups if k.startswith('path-'))
    comparison={}
    for control in ['v17','initial']:
        differences=[]
        for p in paths:
            c=groups['path-'+p]
            u,v=rates(c['joint'])['iou'],rates(c[control])['iou']
            if u is not None and v is not None:differences.append(u-v)
        x=np.asarray(differences)
        ci=np.percentile(np.random.default_rng(31).choice(x,(5000,len(x))).mean(1),[2.5,97.5]).tolist() if len(x)>=5 else None
        comparison[control]=dict(better=int((x>0).sum()),worse=int((x<0).sum()),delta=float(x.mean()) if len(x) else None,interval=ci)
    report=dict(name=name,trained=trained,groups=groups,paths=paths,clips=clips,cases=examples,
        rates={n:rates(c) for n,c in groups['all'].items()},paired=comparison,fresh=fresh)
    if name in SPLITS:
        archived=read(PRIOR/f'{name}.json')['groups']['all']['v17']
        for key in ('n','hit','occ','fp','long','raised','raised_hit','raised_bad','bad','road_tp','in_fp'):
            assert groups['all']['v17'][key]==archived[key]
    save(dest/(name+'.json'),report)
    return report


def cohort(models,device,m,folder,name,trained,interrupt,progress):
    dest=DEST/folder
    entries={e['tag']:e for e in m['dev']+m['train']}
    separate=None
    if name in SPLITS:
        jobs=read(PRIOR/f'{name}.json')['clips']
        if name=='blind':
            separate={r['tag']:set(r['separate']) for r in read(Path('/v130/holdout/lock.json'))['entries']}
    else:
        jobs=[r for r in read(PRIOR/'g4.json')['clips'] if r['split']=='quick']
        if name=='preview':jobs=[dict(r,n=min(30,r['n'])) for r in jobs]
    assert jobs
    total=sum(e['n'] for e in jobs)
    seen=0
    for e in jobs:
        interrupt()
        tag=e['tag']
        out=dest/tag;out.mkdir(exist_ok=True,parents=True)
        if (out/'frames.json').exists() and (out/'trained.json').exists() and read(out/'trained.json')['trained']==trained:
            seen+=e['n']
            continue
        rows=[]
        for f,y in replay(models,device,entries[tag],e['n'],interrupt):
            row=merge(f,y,tag)
            assert str(row['path'])==e['path'] and row['split']==e['split']
            save(out/f'{f.index}.json',row)
            rows.append({k:row[k] for k in ('tag','index','frame','path','split','valid','fresh','scores')})
            seen+=1
            if seen%25==0:progress(name,seen,total)
        assert len(rows)==e['n']
        save(out/'frames.json',rows)
        save(out/'trained.json',dict(trained=trained))
    assert seen==total
    result=group_report(dest,name,jobs,trained,separate)
    print('EVALUATED',name,trained,seen,result['rates']['joint'],flush=True)
    return result['rates']


def preview(net,m,ix,trained,device,interrupt):
    state=torch.get_rng_state()
    try:
        initial=setup(device).eval()
        models=dict(initial=initial,joint=net.eval())
        return cohort(models,device,m,'preview','preview',trained,interrupt,lambda *args:None)
    finally:
        net.train()
        torch.set_rng_state(state)


def evaluate(net,m,ix,group,report,interrupt,device):
    # Do not use independent scores to choose an update or tune any parameter.
    state=torch.get_rng_state()
    try:
        initial=setup(device).eval()
        models=dict(initial=initial,joint=net.eval())
        def progress(name,n,total):report('evaluate',eval_group=group,cohort=name,dev_frames=n,dev_total=total)
        results={}
        for name in (['quick'] if group<4 else ['quick','validation','blind','g4']):
            progress(name,0,None)
            results[name]=cohort(models,device,m,f'g{group}',name,group*10000,interrupt,progress)
        return results
    finally:
        net.train()
        torch.set_rng_state(state)


if __name__=='__main__':
    torch.set_num_threads(10)
    if sys.argv[1]=='preview':
        from train_acs_v110 import plans
        m,ix,_,_=plans()
        a=setup('cpu').eval()
        example=read(PRIOR/'g4.json')['clips'][0]
        tag=example['tag']
        e=next(r for r in m['dev'] if r['tag']==tag)
        seen=0
        for f,pred in replay(dict(initial=a,joint=a),'cpu',e,3):
            row=merge(f,pred,tag)
            assert row['masks']['initial']==row['masks']['joint']
            seen+=1
        assert seen==3
        print('paired replay passed',tag,seen)
    else:
        for name in SPLITS:
            r=read(DEST/'g4'/(name+'.json'))
            print(name,r['rates'])
