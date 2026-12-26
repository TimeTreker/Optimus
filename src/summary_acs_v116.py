"""Re-read all exported masks, match old geometry and compute paired path-level effects."""
import csv
import time
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np,torch,cv2
from evaluate_acs_v116 import WEB,ROOT,read,save,OLD,NAMES,decode,aggregate,lines,width
from check_acs_v115 import stats

DIAG={561,832}


def metrics(c):
    s=stats(c)
    n=c['width_n']
    s.update(width=40*c['width_pred']/n if n else None,width_mae=40*c['width_error']/n if n else None)
    if c.get('p_n',0):
        s.update(brier=c['p_error']/c['p_n'],ece=sum(abs(c.get('cal_y'+str(i),0)-c.get('cal_p'+str(i),0)) for i in range(10))/c['p_n'])
    return s


def pairs(parts,ids,base):
    rng=np.random.default_rng(116)
    acc=defaultdict(list)
    for k in sorted(ids):
        item=parts['path-'+str(k)]
        x,y=metrics(item[base]),metrics(item['trial'])
        for key,v in x.items():
            if v is not None and y[key] is not None:acc[key].append(y[key]-v)
    result={}
    for name,d in acc.items():
        sign=-1 if name in ('gap','bad','fp','height','high','width_mae','brier','ece') else 1
        z=sign*np.array(d)
        ci=np.percentile(rng.choice(d,(5000,len(d))).mean(1),[2.5,97.5]).tolist() if len(d)>=5 else None
        result[name]=dict(n=len(d),improved=int((z>0).sum()),worse=int((z<0).sum()),delta=float(np.mean(d)),interval=ci)
    return result


def verify(tag):
    folder=WEB/'g4'/tag
    frames=read(folder/'frames.json')
    overlay=read(OLD.parent/'areas'/(tag+'.json'))
    zones=defaultdict(Counter)
    path=frames[0]['path']
    c=Counter()
    for r in frames:
        i=r['index']
        d=read(folder/f'{i}.json')
        raw=read(OLD/tag/f'{i}.json')
        assert all(d[k]==r[k] for k in r)
        assert raw['frame']==d['frame'] and raw['fixed']==d['fixed']
        y=decode(d['fixed'])
        core=(y&32)>0
        known=core&((y&3)>0)
        goal=(y&3)==2
        road=(y&4)>0
        p={k:decode(v) for k,v in d['masks'].items()}
        a,b,t=p['frozen'],p['previous'],p['trial']
        assert np.array_equal(a,decode(raw['masks']['previous'])&31)
        assert np.array_equal(b,decode(raw['masks']['trial'])&31)
        assert not ((b^t)&(4|16)).any()
        assert not (((t&3)==1)&((b&3)!=1)).any()
        if not r['fresh']:assert not ((t^b)&3).any()
        changes=np.flatnonzero((t^b)&3)
        assert [q[0] for q in d['evidence']]==changes.tolist()
        for j,h,flat,rise,score,old,new in d['evidence']:
            assert old==(b[j]&3) and new==(t[j]&3)
            assert (new==0 and old==2 and rise==0 and abs(h)<=.076) or (new==2 and h>=.229)
        if not r['valid']:continue
        assert overlay[i][0]==r['frame']
        land=decode(overlay[i][1])
        cuts=lines(y)
        for name,q in p.items():
            s=r['scores'][name]
            pos=(q&3)==2
            for k,sel in [('hit',goal&pos),('fp',~goal&pos),('in_fp',road&~goal&pos),('in_hit',road&goal&pos),('in_bad',road&goal&((q&3)==1))]:
                assert int((sel&known).sum())==s[k]
            assert all(s[k]==v for k,v in width(q,cuts).items())
        for k,x in [('道路',land==4),('人行道',land==1),('路肩',land==2),('停车带',land==3),('其他',(land==0)|(land>4))]:
            view=x&known
            z=zones[k]
            z.update(gt=int((view&goal).sum()),known=int(view.sum()))
            for n,q in p.items():
                area=view&((q&3)==2)
                z[n+'_tp']+=int((area&goal).sum())
                z[n+'_fp']+=int((area&~goal).sum())
        before=(b&3)==2
        after=(t&3)==2
        fail=known&road&~goal
        original=fail&before&((a&3)!=2)
        prior=fail&before&((a&3)==2)
        c.update(valid=1,extra=int(original.sum()),fixed=int((original&~after).sum()),
            prior=int(prior.sum()),other=int((prior&~after).sum()),new=int((fail&after&~before).sum()),
            lost=int((known&road&goal&before&~after).sum()),gain=int((known&road&goal&after&~before).sum()),
            improved=int((fail&before).sum()>(fail&after).sum()),worse=int((fail&before).sum()<(fail&after).sum()))
    return path,zones,c


def summarize(rows,parts,verified):
    areas=defaultdict(Counter)
    recovered=defaultdict(Counter)
    for path,z,c in verified:
        for k,v in z.items():areas[k].update(v)
        recovered[str(path)].update(c)
    for path in DIAG:assert recovered[str(path)]['extra']=={561:190,832:266}[path]
    tags={r['tag']:{k:r[k] for k in ('tag','path','split')} for r in rows}
    whole={r['path'] for r in rows}
    fresh={r['path'] for r in rows if r['split']=='new'}
    assert len(tags)==43 and len(whole)==22 and len(fresh)==17 and len(fresh-DIAG)==16
    groups={}; paired={}
    for name,ids in [('all',whole),('down',DIAG),('rest',whole-DIAG),('new',fresh),('hold',fresh-DIAG)]:
        group=defaultdict(Counter)
        for p in ids:
            for n,counts in parts[f'path-{p}'].items():group[n].update(counts)
        groups[name]=group
        paired[name]={n:pairs(parts,ids,n) for n in NAMES if n!='trial'}
    save(WEB/'g4/paired.json',paired)
    for name,c in groups['all'].items():
        assert sum(t[name+'_tp'] for t in areas.values())==c['hit']
        assert sum(t[name+'_fp'] for t in areas.values())==c['fp']
    cases={}; per=defaultdict(dict)
    def select(dst,key,task,metric,x,y,sign=1):
        if x is None or y is None:return
        v=(y-x)*sign
        if key not in dst or v>dst[key]['value']:
            dst[key]=dict(task=task,metric=metric,tag=r['tag'],frame=r['frame'],path=r['path'],prev=x,now=y,value=v)
    for r in rows:
        if not r['valid']:continue
        s=r['scores']; a,b=s['previous'],s['trial']
        x,y=metrics(a),metrics(b)
        trace=per[r['path']]
        trace['group']='down' if r['path'] in DIAG else 'other' if r['path'] in fresh else 'repeat'
        for key,sgn in [('gain',1),('loss',-1)]:select(trace,key,'occ','occIoU',x['occ'],y['occ'],sgn)
        select(trace,'gap','boundary','long',a['long'],b['long'],-1)
        select(trace,'inside','inside','in_fp',a['in_fp'],b['in_fp'],-1)
        if r['path'] in DIAG:
            select(cases,str(r['path']),'inside','in_fp',a['in_fp'],b['in_fp'],-1)
        if r['path'] not in DIAG:
            select(cases,'edge','boundary','long',a['long'],b['long'],-1)
            select(cases,'miss','boundary','long',a['long'],b['long'])
            if a['occ']>=10:select(cases,'regression','occ','occIoU',x['occ'],y['occ'],-1)
            select(cases,'lost','occ','hit',a['hit'],b['hit'],-1)
    for v in per.values():
        for k in ('gain','loss','gap','inside'):
            if k in v and v[k]['value']<=0:v[k]=None
    p=paired['hold']['previous']
    summary=groups['all']
    observed={k:metrics(v) for k,v in summary.items()}
    report=dict(groups=groups,paired=p,regions=areas,recovery=recovered,cases=cases,clips=list(tags.values()),
                by_path=per,observed=observed)
    save(WEB/'final.json',report)
    print('FINAL',p['occ'],p['gap'],cases,flush=True)


def main():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    baseline=read(OLD/'metrics.json')
    all_rows=read(WEB/'group-results.json')
    assert len(all_rows)==4
    save(WEB/'baseline.json',dict(clips=read(OLD.parent/'final.json')['clips'],
        **{k:dict(previous=baseline[k]['trial'],frozen=baseline[k]['previous']) for k in ('quick','positive','new','repeated')}))
    for g in range(1,5):
        folder=WEB/f'g{g}'
        rows=read(folder/'index.json')
        assert len(set((r['tag'],r['frame']) for r in rows))==len(rows)
        parts=aggregate(rows)
        assert parts==read(folder/'metrics.json')==all_rows[g-1]['metrics']
        for k in set(r['split'] for r in rows):
            for n,o in [('previous','trial'),('frozen','previous')]:
                for key in ('occ','hit','fp','road_tp','in_hit','in_fp','edge_hit','edge_pred','low_hit','long'):
                    assert parts[k][n].get(key)==baseline[k][o].get(key)
            if 'raw' in NAMES:
                raw=read(WEB.parent/f'g{g}'/'metrics.json')[k]['trial']
                assert parts[k]['raw']==raw
        target=folder/'frames.csv'
        with target.with_suffix('.tmp').open('w') as f:
            cols=['tag','frame','index','split','path','fresh']
            sums=['hit','in_fp','in_hit','in_bad','inside','long','edge_hit','edge_pred','removed_true','removed_false','added_true','added_false']
            w=None
            for r in rows:
                if r['valid']:
                    for n,c in r['scores'].items():
                        info=metrics(c)
                        info['in_fp_per_frame']=info.pop('fp')
                        info.update({k:c[k] for k in sums+['fp']})
                        info.setdefault('brier',None);info.setdefault('ece',None)
                        row={**{k:r[k] for k in cols},'model':n,**info}
                        if w is None:w=csv.DictWriter(f,fieldnames=list(row));w.writeheader()
                        w.writerow(row)
        target.with_suffix('.tmp').replace(target)
        print('CHECKED',g,len(rows),flush=True)
        if g==4:
            with ProcessPoolExecutor(max_workers=10,mp_context=get_context('fork')) as pool:
                checked=list(pool.map(verify,sorted(set(r['tag'] for r in rows))))
            summarize(rows,parts,checked)


if __name__=='__main__':main()
