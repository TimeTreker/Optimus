"""Post-hoc diagnostic only. Do not use development labels to set thresholds."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import torch,cv2
import numpy as np
from evaluate_acs_v112 import inputs,WEB,ROOT,read,save,decode,calc,cloud,Stream,native
from acs_v112 import load_low,geometry,delivered,promote,detect,current_scan


def check(task):
    split,e,_=task
    tag=e['tag']
    clip=Stream(e,0,hold=-1,drop=False)
    counts={k:Counter() for k in ['gate','local','no_margin','no_rim']}
    totals=Counter()
    net=load_low(ROOT/'groups/group-004.pt')
    for i,f in enumerate(clip.steps):
        d=read(WEB/'frames'/tag/f'{i}.json')
        t,p=decode(d['fixed']),decode(d['base'])
        if not (t&32).any():continue
        state=p&3
        road=(p&4)>0
        edge=(p&8)>0
        if current_scan(f) is None:
            raw=sel=np.empty(0,dtype=int)
        else:
            xyz=delivered(f,native(cloud(clip.supervision.files[i]))[1])
            k,x,ok=geometry(xyz)
            raw=k[ok]
            sel=detect(net,xyz)
        naive,allids=promote(state,raw,road)
        local,add=promote(state,sel,road)
        assert sorted(add.tolist())==d['change']['local']
        inner=local.copy()
        inner[~road]=state[~road]
        no_edge=local.copy()
        no_edge[edge]=state[edge]
        valid=(t&32)>0
        known=(t&3)>0
        totals.update(frames=1,gate=int(valid[allids].sum()),learned=int(valid[add].sum()),
                      measurable=int((valid&known)[add].sum()),edge=int((valid&edge)[add].sum()),
                      road=int((valid&road)[add].sum()),road_obs=int(((t&36)==36)[add].sum()),
                      labeled=int((valid&known).sum()),core=int(valid.sum()))
        for name,z in [('gate',naive),('local',local),('no_margin',inner),('no_rim',no_edge)]:
            counts[name].update(calc(t,(p&252)|z,d['cells']))
    return split,counts,totals


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    results={}
    with ProcessPoolExecutor(max_workers=9) as pool:
        for split,c,t in pool.map(check,inputs()):
            r=results.setdefault(split,dict(total=Counter(),scores={k:Counter() for k in c}))
            r['total'].update(t)
            for k,v in c.items():r['scores'][k].update(v)
    scores=read(WEB/'scores.json')
    for split,r in results.items():
        assert r['scores']['local']==Counter(scores[split]['scores']['local']['fixed'])
        print(split,r['total'])
        for k,c in r['scores'].items():print(k,c['hit'],c['fp'],c['in_fp'],c['raised_hit'],c['low_hit'])
    save(WEB/'gates.json',results)
