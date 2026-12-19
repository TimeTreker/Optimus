"""Validate local junction consistency and short-term projections on development clips only."""
import multiprocessing as mp
import numpy as np
import report_metis_v5 as v5
from metis_map_v5 import LOW, HIGH
from memory_metis_v5 import History
from decode_metis_v2 import associations
from metis_v2 import relative, normalize
from refit_topology_v11 import align
from prepare_metis_v4 import OUT, read, digest, atomic_json

MODES = [(0., 0., 0.), (.5, 0., 0.), (1., 0., 0.), (1.45, 0., 0.),
         (0., .5, 0.), (0., 1., 0.), (.65, .7, 0.), (1., 1., 0.),
         (0., 0., .25), (0., 0., .45), (.5, 0., .35), (0., .7, .35), (.65, .7, .35)]


def components(q, links, trust, pose, last):
    n = len(q)
    tie, window, prior = [np.zeros_like(q) for _ in range(3)]
    if not n:
        return tie, window, prior
    u = normalize(q[:,-1]-q[:,-3])
    v = normalize(q[:,2]-q[:,0])
    gap = q[None,:,0]-q[:,None,-1]
    width = np.linalg.norm(gap,axis=2)
    allowed = links & (width <= 2.8) & (u@v.T > .35)
    a, b = np.where(allowed)
    weight = (trust[a]+.15)/(trust[a]+trust[b]+.3)
    t = np.linspace(0.,1.,12,dtype='f4')[None,:,None]
    for idx, other, diff, factor in ((a,b,gap[a,b]*(1.-weight[:,None]),t),
                                     (b,a,-gap[a,b]*weight[:,None],1.-t)):
        w = (.08+trust[other])/(.7+width[a,b])
        dist = np.zeros((n,2),'f4')
        np.add.at(dist,idx,diff*w[:,None])
        dist /= np.bincount(idx,weights=w,minlength=n).clip(.01)[:,None]
        tie += dist[:,None]*factor
    end = q[:,[0,-1]]
    margin = np.concatenate([end-LOW, HIGH-end],2)
    sides = margin.argmin(2)
    for j, direction, factor in ((0,-v,1.-t),(1,u,t)):
        axis = sides[:,j]%2
        mag = np.where(sides[:,j]<2,-1.,1.)*direction[np.arange(n),axis]
        s = margin[:,j].min(1)
        active = (mag>.5)&(s<1.25)
        d = np.where(active,s/np.maximum(.5,mag),0.)
        window += (direction*d[:,None])[:,None]*factor
    if last is not None:
        prev, stamp, p = last
        motion = relative(stamp,pose)
        a,b = associations(prev,q,motion,1.3)
        diff = align(prev[a],motion)-q[b]
        confidence = ((p[a]+.1)/(trust[b]+.1)).clip(.5,1.5)
        prior[b] = diff*confidence[:,None,None]
        # Avoid dragging the entering and exiting window boundaries.
        prior *= np.clip(np.minimum(q-LOW,HIGH-q).min(2,keepdims=True)/1.0,0.,1.)
    return tie, window, prior


def adjust(q, terms, mode):
    if not any(mode):
        return q
    t, w, p = terms
    a,b,c = mode
    return (q+t*a+w*b+p*c).clip(LOW,HIGH).astype('f4')


def score(q, links, target):
    y, known, positive = target
    d = np.linalg.norm(q[:,None]-y[None],axis=-1).mean(-1)
    h = np.linalg.norm(q.astype('f8')[:,None]-y[None],axis=-1).mean(-1)
    return v5.v4.fast_score(d,h,links,known,positive,np.arange(len(q)))


def run(entry):
    assert entry['split'] == 2
    values = np.zeros((len(MODES),8),'i8')
    blocked = np.zeros((2,3,8),'i8')
    last = None
    history = History()
    for j,(i,_,obs) in enumerate(v5.stream(entry)):
        q, adj, _, _, pose = obs
        delta, probability, quality = v5.refine(obs)
        moved = v5.apply_delta(q,delta,v5.plan['gain'])
        graph = v5.attach(moved,adj,probability,v5.plan['cut'])
        terms = components(moved, graph, quality[:,0], pose, last)
        last = moved,pose,quality[:,0]
        if j<30:
            history.observe(q,pose)
        target = v5.v4.reference(i)[0]
        for k,mode in enumerate(MODES):
            values[k] += score(adjust(moved,terms,mode),graph,target)
    for i,t,obs in v5.stream(entry,block=True):
        if t >= 20:
            break
        q,adj,_,_,pose = obs
        for k,s in enumerate((q,history.project(q,pose,False)[0],history.project(q,pose,True)[0])):
            change = score(s,adj,v5.v4.reference(i)[0])
            blocked[0,k] += change
            if t==9:
                blocked[1,k] += change
    return values,blocked


def select():
    v5.load()
    with mp.get_context('fork').Pool(10) as pool:
        main, blackout = map(sum,zip(*pool.imap(run,v5.v4.records(2))))
    grid = []
    for mode,row in zip(MODES,main):
        x = v5.v4.metrics(row)
        good = all(v>=u for v,u in zip(row[3:6],main[0,3:6])) and x['edge_precision']>=.96
        grid.append(dict(mode=mode, eligible=good, **x))
        print(mode, row[3:6])
    best = max((s for s in grid if s['eligible']),key=lambda s:s['true_edges']+.25*s['tp']+.2*s['half'])
    print('selected',best['mode'])
    print('projection validation',blackout[:,:,3:6])
    atomic_json(OUT/'correction.json',dict(selection=digest(OUT/'selection.json'),grid=grid,mode=best['mode'],
                                           occlusion=blackout.tolist()))


if __name__ == '__main__':
    select()
