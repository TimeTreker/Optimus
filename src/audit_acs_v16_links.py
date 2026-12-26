"""Offline V1.6 endpoint audit. Uses saved display coordinates rounded to 1 mm.
Only reassign frames with >=2 official hits. Check against official counts.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path):
    return json.loads(path.read_bytes())


def run():
    web=Path('/job/web')
    entries={e['tag']:e for e in read(Path('/job/manifest.json'))['dev']}
    pairs=read(web/'paired-frames.json')
    assert len(pairs)==904 and not read(web/'comparison.json')['control_differences']
    t=np.load('/labels/frame.npy',mmap_mode='r')
    links=np.load('/labels/lane_links.npy',mmap_mode='r')
    counts=np.load('/labels/lane_count.npy',mmap_mode='r')
    totals=Counter()
    detail=[]
    prev=None
    for v in pairs:
        tag,i=v['tag'],v['index']
        s=v['V1.6']
        j=entries[tag]['begin']+i
        assert int(t[j])==v['frame']
        path=web/'pairs'/tag/(str(v['chunk'])+'.json')
        if prev!=path:
            data=read(path)['rows']
            prev=path
        r=data[v['within']]
        assert r['frame']==v['frame'] and r['stats']==s
        if not s:
            continue
        totals.update(frames=1,raw_links=len(r['links']))
        if len(r['lanes'])>=2:
            pred=np.array(r['lanes'])
            dist=np.linalg.norm(pred[:,None,-1]-pred[None,:,0],axis=-1)
            np.fill_diagonal(dist,np.inf)
            # A 1 mm display rounding error per axis for the difference.
            totals.update(possible_pairs=int((dist<=4.).sum()),
                          possible_frames=int(np.any(dist<=4.)),
                          near_threshold=int((abs(dist-4.)<=.0015).sum()))
        if not s['edges']:
            continue
        n=s['lanes']
        assert int(counts[j])==len(r['truth'])==n
        graph=links[j,1,:n,:n].astype(bool)
        assert int(graph.sum())==s['edges']
        c=Counter(edges=s['edges'],frames_with_edges=1)
        if s['matches']<2:
            c['fewer_than_two']=s['edges']
        else:
            c['frames_with_two']=1
            pred=np.array(r['lanes'])
            ref=np.array(r['truth'])
            mid=pred[:,5:7].mean(1)
            core=np.flatnonzero((mid[:,0]>=-8)&(mid[:,0]<28)&(abs(mid[:,1])<16))
            assert len(core)==s['proposals']
            cost=np.linalg.norm(pred[core,None]-ref[None],axis=-1).mean(-1)
            a,b=linear_sum_assignment(cost)
            hits={int(y):int(core[x]) for x,y in zip(a,b) if cost[x,y]<=1.}
            assert len(hits)==s['matches'],(v,len(hits))
            for u,w in zip(*np.where(graph)):
                if u not in hits or w not in hits:
                    c['unpaired']+=1
                else:
                    x,y=hits[u],hits[w]
                    gap=np.linalg.norm(pred[x,-1]-pred[y,0])
                    if [x,y] in r['links']:
                        c['correct']+=1
                    elif gap>4:
                        c['gap']+=1
                    else:
                        c['not_issued']+=1
            assert c['correct']==s['correct']
        totals.update(c)
        detail.append(dict(tag=tag,index=i,frame=v['frame'],hits=s['matches'],**c))
    assert totals['edges']==1757==sum(totals[k] for k in
        ['fewer_than_two','unpaired','gap','not_issued','correct'])
    print(totals)
    dest=web/'link-audit.json'
    dest.with_suffix('.part').write_text(json.dumps(dict(totals=totals,rows=detail,
        coordinates_mm=1,source='paired-frames.json'),allow_nan=False))
    dest.with_suffix('.part').replace(dest)


if __name__=='__main__':
    run()
