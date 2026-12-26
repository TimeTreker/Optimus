"""Independent re-count of masks and paired intervals on routes, never cells."""
import csv,sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import cv2,torch,numpy as np
from evaluate_acs_v117 import WEB,ROOT,OLD,NAMES,read,save,decode
from summary_acs_v116 import metrics,pairs
from audit_acs_v114 import zones


def check(job):
    split,tag=job
    independent=split=='validation'
    root=WEB/'selective'/split/tag
    overlay=read((WEB/'areas17' if independent else Path('/v115/web/areas'))/(tag+'.json'))
    rows=read(root/'frames.json')
    for r in rows:
        i=r['index']
        d=read(root/f'{i}.json')
        assert d['frame']==r['frame']==overlay[i][0] and d['scores']==r['scores']
        p={k:decode(v)&31 for k,v in d['masks'].items()}
        a,b=p['previous'],p['trial']
        if not independent:
            orig=read(OLD/tag/f'{i}.json')
            assert orig['fixed']==d['fixed'] and np.array_equal(a,decode(orig['masks']['trial'])&31)
            assert np.array_equal(p['frozen'],decode(orig['masks']['frozen'])&31)
        assert not ((a^b)&28).any() and not (((b&3)==1)&((a&3)!=1)).any()
        change=np.flatnonzero(a!=b)
        assert list(change)==[q[0] for q in d['evidence']]
        if not r['fresh']:assert not len(change)
        if not r['valid']:continue
        t=decode(d['fixed'])
        known=((t&32)>0)&((t&3)>0)
        occ=(t&3)==2
        road=(t&4)>0
        land=decode(overlay[i][1])
        far=zones(t)[2]
        shoulder=land==2
        confirmed=[c['k'] for c in d['cells'] if c.get('raised')]
        for name,v in p.items():
            s=r['scores'][name]
            q=(v&3)==2
            hit=known&occ&q
            err=known&~occ&q
            assert int(hit.sum())==s['hit'] and int(err.sum())==s['fp']
            assert int((err&far).sum())==s['far_fp']
            assert int((hit&road).sum())==s['in_hit'] and int((err&road).sum())==s['in_fp']
            assert int(q[confirmed].sum())==s.get('raised_hit',0)
            assert int((known&occ&road).sum())==s['inside']
            s.update(shoulder=int((known&occ&shoulder).sum()),shoulder_tp=int((hit&shoulder).sum()),
                     shoulder_fp=int((err&shoulder).sum()),present=int(len(confirmed)>0))
            if name=='trial':
                assert all(s[k]==r['scores']['previous'][k] for k in ('edge_hit','edge_pred','long','road_tp','road_union'))
    return rows


def main(split):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    folder=WEB/'selective'/split
    independent=split=='validation'
    tags=read(WEB/'holdout.json')['entries'] if independent else read(OLD.parent/'final.json')['clips']
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context('fork')) as pool:
        rows=[r for batch in pool.map(check,[(split,t['tag']) for t in tags]) for r in batch]
    assert len(rows)==len(set((r['tag'],r['frame']) for r in rows))==(2654 if independent else 9598)
    parts=defaultdict(lambda:defaultdict(Counter))
    cases={};per=defaultdict(dict)
    def select(dst,key,metric,delta,x,y):
        if delta>0 and (key not in dst or dst[key]['delta']<delta):
            dst[key]=dict(tag=r['tag'],frame=r['frame'],path=r['path'],delta=delta,prev=x,now=y,metric=metric,stage=split)
    with (folder/'frames.csv').open('w') as f:
        keys='occ hit fp in_hit inside in_bad in_fp raised raised_hit raised_bad low low_hit shoulder shoulder_tp shoulder_fp far_fp far_tp long edge_hit edge_pred edge_gt removed_true removed_false added_true added_false'.split()
        writer=csv.writer(f)
        writer.writerow(['tag','path','index','frame','fresh','model',*keys])
        for r in rows:
            if not r['valid']:continue
            path=str(r['path'])
            groups=['all','path-'+path,r['split']]
            if r.get('separate'):groups.append('separate')
            if independent:groups.append(r['tag'].split('-')[0])
            elif r['path'] in (561,832):groups.append('diagnostic')
            else:groups.append('rest')
            for n,c in r['scores'].items():
                for group in groups:parts[group][n].update(c)
                writer.writerow([r['tag'],path,r['index'],r['frame'],r['fresh'],n,*[c.get(k,0) for k in keys]])
            a,b=[r['scores'][k] for k in ('previous','trial')]
            for k,stat,metric,orient in [('restore','shoulder_tp','shoulder_tp',1),('side_fp','shoulder_fp','shoulder_fp',1),
                    ('suppress','far_fp','far_fp',-1),('miss','hit','hit',-1),('gain','hit','hit',1),('false','fp','fp',1)]:
                x,y=a[stat],b[stat]
                select(cases,k,metric,(y-x)*orient,x,y)
            select(cases,'positive','raised_hit',b.get('raised',0),b.get('raised_hit',0),b.get('raised',0))
            select(cases,'hard','raised_hit',b.get('raised',0)-b.get('raised_hit',0),b.get('raised_hit',0),b.get('raised',0))
            x,y=metrics(a)['occ'],metrics(b)['occ']
            if x is not None and y is not None:
                for k,sign in [('improve',1),('decline',-1)]:
                    for dst in (cases,per[path]):select(dst,k,'occIoU',sign*(y-x),x,y)
    paths=sorted(k[5:] for k in parts if k.startswith('path-'))
    assert len(paths)==(9 if independent else 22)
    paired={n:pairs(parts,paths,n) for n in NAMES+['raw'] if n!='trial'}
    all_=parts['all']
    if independent:
        totals=read(WEB/'holdout.json')['totals']
        for src,dst in [('valid','n'),('confirmed','raised'),('low','low'),('ticks','present'),('corrected','inside')]:
            assert totals[src]==all_['trial'][dst],(src,totals[src],all_['trial'][dst])
    else:
        for n,o in [('previous','trial'),('frozen','frozen')]:
            cached=read(OLD.parent/'final.json')['groups']['all'][o]
            assert all(cached[k]==all_[n][k] for k in ('occ','hit','fp','long','in_hit','in_fp','raised_hit'))
    save(folder/'paired.json',paired)
    save(folder/'final.json',dict(groups=parts,paired=paired,cases=cases,by_path=per,paths=paths,
         clips=list({r['tag']:{k:r[k] for k in ('tag','split','path')} for r in rows}.values()),
         observed={k:metrics(v) for k,v in all_.items()}))
    print(split,[(n,v['hit'],v['fp'],v['shoulder_tp'],v['shoulder_fp'],v['far_fp'],v['raised_hit']) for n,v in all_.items()])


if __name__=='__main__':main(sys.argv[1])
