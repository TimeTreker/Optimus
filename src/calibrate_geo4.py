"""Explore reliability thresholds on 12 of the 50 training clips only."""
from geometry_v3 import *
from keyframe_memory import KeyframeMemory,select
import copy
def one(c):
    raw,steps=data(c)
    ctrl=KeyframeMemory(b.meta['cuts'])
    scores=Counter()
    for j,(_,obs) in enumerate(raw):
        i=100*c+j
        if j==30:test=copy.deepcopy(ctrl)
        masked=30<=j<50
        arm=test if masked else ctrl
        apply(arm,steps[j],obs,i,masked)
        if arm is not ctrl:apply(ctrl,steps[j],obs,i,False)
        if j in (39,44) or j%4==0 and not 30<=j<50:
            scene='masked' if arm is not ctrl else 'clear'
            truth=b.data.references(i)[1]['center'].numpy()
            batch={'v3':arm.before,'fit':arm.fitted}
            batch.update({str(t):select(arm.fitted,t) for t in [.35,.42,.48,.54,.60,.66,.72,.78]})
            for key,g in batch.items():
                p=points(g);m=dist(p,truth)
                a,d=assignment(m)
                scores[scene,key,'n']+=len(truth);scores[scene,key,'p']+=len(p)
                scores[scene,key,'tp']+=len(a)
                scores[scene,key,'half']+=int((m[a,d]<=.5).sum())
                scores[scene,key,'joined']+=sum(l.get('added_m',0)>0 for l in g['lanes']+g['fragments'])
                scores[scene,key,'fit']+=sum(l.get('keys',0)>0 for l in g['lanes'])
    return scores
def main():
    tot=Counter()
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for x in pool.imap_unordered(one,range(12)):tot.update(x)
    rows={}
    for sc,key,_ in tot:
        x=rows.setdefault(sc,{}).setdefault(key,{})
        x[_]=tot[sc,key,_]
    for s in rows:
        for k,v in rows[s].items():
            v.update(pct=round(100*v['tp']/v['p'],2),recall=round(100*v['tp']/v['n'],2),
                     f1=round(200*v['tp']/(v['n']+v['p']),2))
            print(s,k,v['pct'],v['recall'],v['f1'],v['half'],v['joined'])
    atomic_json(OUT/'calibration.json',rows)
if __name__=='__main__':main()
