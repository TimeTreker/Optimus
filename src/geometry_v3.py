"""Causal vector memory experiments. Cached sensor branch only. Labels are read for scoring."""
from geometry_v2 import *
from topology_memory import TopologyMemory,crop_lane
from scipy.optimize import linear_sum_assignment
from collections import Counter
PREV=Path('/v2')
BLANK=np.zeros((5,64,64),'f4')
BLANK[0]=1.
def data(c):
    return load_clip(c),b.steps[100*c:100*c+100]
def apply(tracker,step,obs,i,masked):
    graph=dict(lanes=[],successors=[]) if masked else obs
    field=BLANK if masked else src.evidence[i].astype('f4')
    prior=tracker.read(step,[],field,graph,occluded=np.full((64,64),masked))
    tracker.update(prior,[],graph)
    return tracker.topology

def points(g):
    return np.asarray([l['center'] for l in g['lanes']]).reshape(-1,12,2)

def dist(a,y):
    return np.linalg.norm(a[:,None]-y[None],axis=-1).mean(-1)
def assignment(d):
    r,c=linear_sum_assignment(d)
    ok=d[r,c]<=1
    return r[ok],c[ok]

def reframe(p,steps):
    for _,x,y,theta in steps:
        co,si=np.cos(theta),np.sin(theta)
        p=(p-[x,y])@np.array([[co,-si],[si,co]])
    kept=[];indices=[]
    for i,xy in enumerate(p):
        q=crop_lane(dict(center=xy))
        if q:
            kept.append(q['center'])
            indices.append(i)
    return np.asarray(kept).reshape(-1,12,2),indices

def probe(c):
    raw,steps=data(c)
    total=Counter()
    for start in (30,60):
        track=TopologyMemory(b.meta['cuts'])
        t=start+9
        for j in range(t+1):
            current=apply(track,steps[j],raw[j][1],100*c+j,j>=start)
            if j==start-1:before=current
        y=b.data.references(100*c+t)[1]['center'].numpy()
        prev=b.data.references(100*c+start-1)[1]['center'].numpy()
        old=points(current)
        d=dist(old,y);r,k=assignment(d)
        p,ids=reframe(points(before),steps[start:t+1])
        q,_=reframe(prev,steps[start:t+1])
        past=np.concatenate([reframe(points(raw[j][1]),steps[j+1:t+1])[0] for j in range(start-9,start)])
        total['target']+=len(y);total['prev']+=len(prev)
        total['matched']+=len(r);total['predicted']+=len(old)
        total['prev_match']+=len(assignment(dist(points(before),prev))[0])
        total['reference_reprojected']+=len(assignment(dist(q,y))[0])
        total['reference_best']+=int((dist(q,y).min(0,initial=100)<=1.).sum())
        total['before_unfiltered']+=len(assignment(dist(p,y))[0])
        total['new_geometry']+=int((dist(q,y).min(0,initial=100)>1.).sum())
        for i,l in enumerate(current['lanes']):
            bucket='low' if l['confidence']*np.exp(l['age']/1.1)<.75 else 'mid' if l['confidence']*np.exp(l['age']/1.1)<.90 else 'high'
            total[bucket]+=1;total[bucket+'_hit']+=int(i in r)
        for m,line in enumerate(y):
            if m in k:continue
            if d[:,m].min(initial=100)<=1.:kind='assignment'
            elif dist(p,y[m:m+1]).min(initial=100)<=1:kind='filtered'
            elif dist(past,y[m:m+1]).min(initial=100)<=1:kind='previous_only'
            elif dist(q,y[m:m+1]).min(initial=100)>1:kind='changed'
            else:kind='geometry'
            total[kind]+=1
        if start==30:
            total['first_hit']+=len(r)
            total['first_target']+=len(y)
    return total

def main():
    assert digest(ROOT/'samples.json')==read(PREV/'location.json')['manifest']
    if '--stats' in sys.argv:
        from probe_tracks import run
        run()
    elif sys.argv[1]=='probe':
        with mp.get_context('fork').Pool(8,initializer=init) as pool:
            result=sum(pool.map(probe,range(50)),Counter())
        atomic_json(OUT/'probe.json',dict(result));print(result)
    elif sys.argv[1]=='test':
        from test_geo3 import run
        run()
    else:
        from audit_geo3 import run
        run()
if __name__=='__main__':main()
