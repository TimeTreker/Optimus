"""Replay evidence audit for matched variants. Run read-only in the replay container."""
from pathlib import Path
from collections import Counter
import base64
import json
import sys
import cv2
import numpy as np

WEB=Path('/job/web')


def read(path):
    return json.loads(path.read_bytes())


def unpack(data):
    a=cv2.imdecode(np.frombuffer(base64.b64decode(data),dtype=np.uint8),0)
    assert a.shape==(200,100)
    return a


def verify(truth,pred,c):
    core=(truth&32)!=0
    assert np.array_equal(core,(pred&32)!=0)
    if not c:
        assert not core.any()
        return
    for bit,name in [(4,'road'),(8,'boundary'),(16,'divider')]:
        t=((truth&bit)>0)&core
        p=((pred&bit)>0)&core
        for k,n in [('gt',t.sum()),('pred',p.sum()),('tp',(t&p).sum()),('union',(t|p).sum())]:
            assert c[name+k]==n
    t,p=(truth&3),(pred&3)
    n=np.bincount((t*4+p)[core],minlength=16)
    assert all(c[f'c{i//4}{i%4}']==v for i,v in enumerate(n))
    assert c['allfalse_free']==n[9]
    assert c['alloccupiedgt']==n[8:12].sum() and c['alloccupiedtp']==n[10]


def check(g,locked=False):
    names=['ref3','ref4',f'ref{g}','locked4' if locked else f'trial{g}']
    rows={k:read(WEB/k/'frames.json') for k in set(names)}
    assert all(len(f)==904 for f in rows.values())
    totals=Counter()
    samples=[]
    for i in range(904):
        data=[rows[k][i] for k in names]
        meta={(f['index'],f['frame'],f['tag'],f['valid']) for f in data}
        assert len(meta)==1
        j,frame,tag,ok=meta.pop()
        pics={k:read(WEB/k/tag/f'{j}.json') for k in rows}
        assert len({v['truth'] for v in pics.values()})==1
        assert all(v['frame']==frame for v in pics.values())
        truth=unpack(pics['ref4']['truth'])
        masks={k:unpack(v['pred']) for k,v in pics.items()}
        for k,t in masks.items():verify(truth,t,rows[k][i]['counts'])
        if not ok:continue
        valid=(truth&32)>0
        occ=valid&((truth&3)==2)
        road=occ&((truth&4)!=0)
        a,b,base,pred=[masks[k]&3 for k in names]
        lost=occ&(a==2)&(b!=2)
        prev=occ&(base==2)
        hits=occ&(pred==2)
        gain=hits&~prev
        drop=prev&~hits
        bad=occ&(pred==1)
        entry=Counter(n=1,total=int(occ.sum()),lost=int(lost.sum()),found=int((lost&hits).sum()),
            keep=int((prev&hits).sum()),gain=int(gain.sum()),drop=int(drop.sum()),
            road_occ=int(road.sum()),road_hit=int((road&hits).sum()),road_prev=int((road&prev).sum()),
            road_bad=int((road&bad).sum()),road_bad_old=int((road&(base==1)).sum()),
            bad=int(bad.sum()),bad_old=int((occ&(base==1)).sum()),
            distinct=int((((masks[names[-1]]^masks[names[-2]])&4)>0)[valid].sum()))
        for k in (0,1,3):
            entry[f'gain{k}']=int((gain&(base==k)).sum())
            entry[f'drop{k}']=int((drop&(pred==k)).sum())
        totals.update(entry)
        c,d=[t['counts'] for t in data[-2:]]
        def iou(r,k):
            return r[k+'tp']/r[k+'union'] if r[k+'union'] else None
        samples.append(dict(tag=tag,frame=frame,delta=entry['gain']-entry['drop'],
            before=int(prev.sum()),after=int(hits.sum()),before_bad=entry['bad_old'],after_bad=entry['bad'],
            delta_bad=entry['bad']-entry['bad_old'],true=int(occ.sum()),old_road=iou(c,'road'),new_road=iou(d,'road')))
    assert totals['n']==900 and totals['total']==32790 and totals['lost']==3819
    summary=read(WEB/names[-1]/'complete.json')['results']
    m=summary['overall']
    assert m['all']['hits']==totals['gain']+totals['keep']
    assert m['all']['false_free_count']==totals['bad']
    assert all(m[k]==summary['plain'][k] for k in ['road','road_coverage','road_spill','divider'])
    if locked:assert g==4 and totals['distinct']==0
    improvement=sum(x['delta']>0 for x in samples)
    worse=sum(x['delta']<0 for x in samples)
    return dict(group=g,totals=dict(totals),improved=improvement,regressed=worse,same=900-improvement-worse,
                gain=max(samples,key=lambda x:x['delta']),drop=min(samples,key=lambda x:x['delta']),
                bad=max(samples,key=lambda x:x['after_bad']),largest_fix=min(samples,key=lambda x:x['delta_bad']))


if __name__=='__main__':
    cv2.setNumThreads(1)
    print(json.dumps(check(int(sys.argv[1]),'--locked' in sys.argv),allow_nan=False))
