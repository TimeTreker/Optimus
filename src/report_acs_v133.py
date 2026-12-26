"""Compute a report from immutable offline audit files, never training inputs."""
from pathlib import Path
import json
import sys
import numpy as np
from collections import Counter

WEB=Path('/trial/web')
def read(p):
    return json.loads(p.read_bytes())

def put(path,x):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2))
    temp.replace(path)

FIELDS=dict(road_coverage=('road_tp','road_gt'),road_iou=('road_tp','road_union'),
    free_iou=('f_hit','f_union'),inside_recall=('in_hit','inside'),
    inside_false_free=('in_bad','inside'),raised_recall=('raised_hit','raised'),
    raised_false_free=('raised_bad','raised'),low_recall=('low_hit','low'),
    boundary_gaps=('long','samples'),occupancy_recall=('hit','occ'),
    occupancy_iou=('hit','occ_union'),inside_precision=('in_hit','in_pred'),
    abstain_rate=('abstain','known'))

def stats(r):
    r=dict(r,occ_union=r['occ']+r['fp'],in_pred=r['in_hit']+r['in_fp'])
    return {k: r[a]/r[b] if r[b] else None for k,(a,b) in FIELDS.items()}

def compare_paths(audit,clock):
    # Resample whole held-out paths, not grid cells. Same draws in each arm.
    paths=[p[clock] for p in audit['held_paths'].values()]
    assert len(paths)==12
    r=np.random.default_rng(133)
    multiplicities=r.multinomial(len(paths),np.full(len(paths),1/len(paths)),size=10000)
    out={}
    for k,(num,den) in FIELDS.items():
        def values(p,m):
            a=p[m]
            d=dict(a,occ_union=a['occ']+a['fp'],in_pred=a['in_hit']+a['in_fp'])
            return d[num],d[den]
        def aggregate(mat):
            a=mat[:,:,0]
            b=mat[:,:,1]
            ratios=np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
            return 100*(ratios[:,1]-ratios[:,0])
        matrix=np.array([[values(p,m) for m in ('initial','joint')] for p in paths],dtype=float)
        trials=aggregate((multiplicities@matrix.reshape(len(paths),4)).reshape(-1,2,2))
        paired=aggregate(matrix)
        usable=trials[np.isfinite(trials)]
        out[k]=dict(positive=int((paired>1e-7).sum()),negative=int((paired< -1e-7).sum()),
           ties=int((np.abs(paired)<=1e-7).sum()),paths=int(np.isfinite(paired).sum()),
           draws=len(usable),range95=np.quantile(usable,[.025,.975]).tolist() if len(usable) else None)
    return out

def extra(group,suffixes):
    agg=Counter()
    for suffix in suffixes:
        key='t'+str(group)+suffix
        p=WEB/'review'/key
        assert (p/'ready.json').exists()
        obj=read(p/(key+'.json'))
        agg.update(obj['auxiliary']['totals'])
    rows={}
    for field in sorted(agg):
        if not field.endswith('_gt'):continue
        key=field[:-3]
        a,b,c=agg[field],agg[key+'_tp'],agg[key+'_fp']
        rows[key]=dict(gt=a,tp=b,fp=c,precision=b/(b+c) if b+c else None,
                       recall=b/a if a else None,iou=b/(a+c) if a+c else None)
    return dict(tasks=rows,remembered_cells=agg['remembered_cells'],
        motion_proxy_epe=agg['moving_epe']/agg['moving_gt'] if agg['moving_gt'] else None)

def main(group):
    assert group in (4,45)
    a=read(WEB/f'audit-{group}.json')
    b=read(Path('/v132/web/audit-4.json'))
    runs={'31-004':(a,'v17'),'31-045':(a,'initial'),'32-004':(b,'joint')}
    if group==45:runs['33-004']=(read(WEB/'audit-4.json'),'joint')
    runs[f'33-{group:03}']=(a,'joint')
    results={}
    for cohort in ('held','validation','blind','g4'):
        results[cohort]={}
        for clock in ('all','fresh','late'):
            baseline=a[cohort][clock]['initial']
            row={}
            for name,(source,k) in runs.items():
                d=source[cohort][clock][k]
                assert all(d[t]==baseline[t] for t in ('n','inside','road_gt','occ','raised','known','low'))
                row[name]=dict(stats=stats(d),counts=d)
            results[cohort][clock]=row
    groups=read(WEB/'results.json')[:group]
    assert [d['group'] for d in groups]==list(range(1,group+1))
    total=sum(d['frames'] for d in groups)
    assert total==(440756 if group==45 else 40000)
    speed=read(WEB/'throughput-fixed.json')
    ck=read(WEB/'review'/f't{group}dev'/'checkpoint.json')
    assert ck['trained']==total
    if group==45:
        live=read(WEB/'live.json')
        assert live['phase']=='done' and live['frames']==live['total']==total and live['closed']==45
        assert live['memories']==0 and live['steps']==sum(d['updates'] for d in groups)
    obj=dict(group=group,frames=total,checkpoint=ck,mode=speed['selected'],metrics=results,
             paired={t:compare_paths(a,t) for t in ('all','fresh','late')},
             auxiliary={'held':extra(group,['a','b']),'dev':extra(group,['dev'])})
    put(WEB/f'report-{group}.json',obj)
    print('REPORT',group,total,speed['selected'],ck['sha'])
if __name__=='__main__':main(int(sys.argv[1]))
