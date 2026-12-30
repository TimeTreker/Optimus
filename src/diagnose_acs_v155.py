"""Measured replay only. All reference information stays outside training and live inference."""
import sys
import json
import numpy as np
from pathlib import Path
from route_acs_v153 import atomic

WEB=Path('/out55/web')


def diagnose(key,version,trace):
    mode=key[:-2]
    path=Path('/out54/web' if version=='v154' else '/out55/web')/mode/'06'
    summary=json.loads((path/'run.json').read_bytes())
    assert not summary['expert_used']
    turn=summary['navigation_map']['turns'][0]
    log=[json.loads(line) for line in (path/'run.jsonl').read_bytes().splitlines()]
    records=trace[version][key]['rows']
    assert len(records)==len(log)
    rows=[]
    for i,(r,b) in enumerate(zip(records,log)):
        assert r['frame']==b['frame']
        q=dict(r)
        q['remaining_right']=q['half_width']-q['lateral_right']
        if b.get('prediction'):
            p=b['prediction']
            x,y=q['aim_x'],q['aim_right']
            xy=np.asarray(p['path'])[:,:2]
            a=np.asarray(p['native']['road'])
            a=a[(a[:,8]>0)&(a[:,4]>=0)]
            length=np.hypot(x,y)
            # Match arc length continuously instead of rounding to the nearest 2 m.
            ref=float(np.interp(length,40*a[:,4],-40*a[:,1]))
            angle=np.deg2rad(q['heading_error_right'])
            q.update(road_y=ref,gap=y-ref,aim_distance=length,
                     tangent_y=float(x*np.sin(angle)+y*np.cos(angle)),
                     target_time=float(.5+.5*np.argmin(((xy-[x,y])**2).sum(1))) if length else None,
                     right_turn_visible=bool(a[:,6].any()),
                     turn_in_progress=bool(turn['start_m']<=q['along']<=turn['end_m']))
            for lag in (1,10):
                if i>=lag:
                    q['cross_change_'+str(lag)]=q['lateral_right']-records[i-lag]['lateral_right']
        rows.append(q)
    p=[q for q in rows if 'gap' in q and not q['no_forward']]
    def first(f):
        return next((r['t'] for r in p if f(r)),None)
    def summarize(a):
        if not a:return {}
        return dict(n=len(a),mean_gap=float(np.mean([r['gap'] for r in a])),
                    outward=sum(r['tangent_y']>0 for r in a),
                    weak=sum(r['gap']>0 for r in a),left=sum(r['steer']<0 for r in a),
                    right=sum(r['steer']>0 for r in a),
                    mean_heading=float(np.mean([r['heading_error_right'] for r in a])),
                    mean_steer=float(np.mean([r['steer'] for r in a])),
                    mean_lag=float(np.mean([r['lag_steps']*.05 for r in a])),
                    clipping=sum(abs(r['steer'])>=.479 for r in a),
                    modes=sorted(set(r['source'] for r in a)))
    if not p:return dict(rows=rows,stats={})
    cross=first(lambda r:abs(r['lateral_right'])>r['half_width'])
    end=cross if cross is not None else p[-1]['t']
    stats=dict(first_turn_token=first(lambda r:r['right_turn_visible']),
               first_turn=first(lambda r:r['turn_in_progress']),
               first_right_1m=first(lambda r:r['lateral_right']>=1),
               first_right_2m=first(lambda r:r['lateral_right']>=2),
               crossing=cross,side=next(('right' if r['lateral_right']>0 else 'left' for r in p if r['t']==cross),None),
               first_left_1m=first(lambda r:r['lateral_right']<=-1),full=summarize(p),
               last5=summarize([r for r in p if end-5<r['t']<=end]),
               last2=summarize([r for r in p if end-2<r['t']<=end]))
    print(version,key,stats)
    return dict(rows=rows,stats=stats)


if __name__=='__main__':
    version='v155' if 'final' in sys.argv else 'v154'
    source=WEB if version=='v155' else Path('/out54/web')
    if 'static' in sys.argv:
        from trace_acs_v154 import frames
        result=diagnose('drive06','v155',{'v155':{'drive06':frames('v155',WEB,'drive','06')}})
        atomic(WEB/'static-06.json',result)
        sys.exit(0)
    trace=json.loads((source/'comparison.json').read_bytes())
    atomic(WEB/('diagnosis.json' if version=='v154' else 'new-diagnosis.json'),
           {k:diagnose(k,version,trace) for k in ('drive06','rolling06')})
