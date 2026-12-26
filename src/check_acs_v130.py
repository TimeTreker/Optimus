"""Cross-check exported masks against the archived arrays, independent of the input reader."""
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from evaluate_acs_v130 import BASE,MODELS,WEB,OLD,read,save,decode,calc,VARIABLE,digest,checkpoint,SNAP

OUT=WEB/'review/g4'


def clip(job):
    split,tag,n=job
    stats=Counter()
    src=(WEB if split=='blind' else OLD)/split/tag
    for i in range(n):
        raw=read(src/f'{i}.json')
        d=read(OUT/tag/f'{i}.json')
        for key in 'fixed frame tag index path valid fresh cells'.split():assert d[key]==raw[key]
        for a,b in zip(MODELS,BASE):
            assert np.array_equal(decode(d['masks'][a]),decode(raw['masks'][b])&31)
        original=decode(d['masks']['v17'])
        if d['fresh']:
            assert list(d['masks'])==MODELS[:3] and not d['probes'] and not d['evidence']
            stats['fresh_checked']+=1
            continue
        t=decode(d['fixed'])
        known=((t&32)>0)&((t&3)>0)
        for name in MODELS:
            p=decode(d['masks'][name]) if name in d['masks'] else original
            if name in MODELS[3:]:
                assert not ((p^original)&28).any()
                assert not (((original&3)==2)&((p&3)!=2)).any()
                assert not (((original&3)!=1)&((p&3)==1)).any()
            if not d['valid']:continue
            if name in MODELS[:3] or name in d['masks']:
                values=calc(t,p,d['cells'])
                for key in VARIABLE:
                    if not key.startswith('far_'):
                        assert d['scores'][name][key]==values[key],(tag,i,key,name,d['scores'][name][key],values[key])
            if name!='v30':continue
            old=original&3
            new=p&3
            assert np.array_equal(np.flatnonzero(new!=old),[v[0] for v in d['evidence']])
            yes=(new==2)&(old!=2)
            reject=(old==1)&(new==0)
            for kind,z in [('added',yes),('reject',reject),('wasfree',yes&(old==1))]:
                stats[kind+'_unscored']+=int((z&~known).sum())
                for code,cls in enumerate(('unknown','free','occupied','other')):
                    stats[kind+'_'+cls]+=int((z&known&((t&3)==code)).sum())
        stats['late_checked']+=1
    return stats


def main():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    for p,d in read(WEB/'review/freeze.json').items():assert digest(Path(p).read_bytes())==d
    for i in range(1,5):assert checkpoint(SNAP/f'group-{i:03d}.pt')[1]['frames']==10000*i
    audit=read(WEB/'audit/report.json')['rows']
    trace=read(OUT/'validation-trace.json')
    values={(r['tag'],r['frame'],r['key']):r for r in trace}
    solved=[{**row,**values[row['tag'],row['frame'],row['key']]} for row in audit]
    assert len(solved)==42 and all(x['v17']==x['state']!=2 for x in solved)
    with (WEB/'audit/resolved.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(solved[0]))
        w.writeheader();w.writerows(solved)
    reports={}
    with ProcessPoolExecutor(max_workers=12,mp_context=get_context('fork')) as pool:
        for split,n in [('g4',9598),('validation',2654),('blind',1240)]:
            s=read(OUT/(split+'.json'))
            assert sum(r['n'] for r in s['clips'])==n
            a,b=[s['groups']['all'][name] for name in ('v17','v30')]
            assert a['long']==b['long'] and a['edge_hit']==b['edge_hit'] and a['road_tp']==b['road_tp']
            jobs=[(split,r['tag'],r['n']) for r in s['clips']]
            c=Counter()
            for result in pool.map(clip,jobs):c.update(result)
            assert c['fresh_checked']+c['late_checked']==n
            assert b['hit']-a['hit']==c['added_occupied'] and b['fp']-a['fp']==c['added_free']+c['added_other']
            assert a['bad']-b['bad']==c['reject_occupied']+c['wasfree_occupied']
            reports[split]=c
            print(split,dict(c),flush=True)
    save(WEB/'comparison.json',dict(checked=reports,resolved=solved))


if __name__=='__main__':main()
