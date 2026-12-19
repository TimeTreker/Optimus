"""Short-lived connected observation memory. Do not refresh or relabel a carried hypothesis."""
import multiprocessing as mp
from collections import Counter
import numpy as np
from metis_v2 import relative, normalize
from refit_topology_v11 import align
from decode_metis_v2 import Identity, associations
from score_metis_v2 import report, measure
from prepare_metis_v4 import OUT, read, digest, atomic_json
from smooth_metis_v5 import Filter, components, adjust
from metis_map_v5 import LOW, HIGH
import report_metis_v5 as v5

OPTIONS = [(alpha, age, threshold) for alpha in (.78,.86,.92) for age, threshold in
           ((0.,0.), (.1,.25), (.3,.25), (.3,.5), (.5,.10), (.5,.4))]


class Recent:
    def __init__(self, mode):
        alpha, self.lifetime, self.threshold = mode
        self.stable = Filter((alpha,.55,4.))
        self.past = None

    def __call__(self, observed, edges, pose, trust):
        q = self.stable.update(observed,pose,trust)
        n = len(q)
        links = edges.copy()
        score = trust.copy()
        stamps = np.full(n,pose[0])
        if n and self.past is not None and self.lifetime:
            old, adj, stamp, conf, last = self.past
            if len(old) and .001 < pose[0]-stamp[0] <= .35:
                motion = relative(stamp,pose)
                a,b = associations(old,q,motion,1.45)
                projected = align(old,motion)
                idx = np.full(len(old),-1)
                idx[a] = b
                connected = (adj | adj.T)[:,a].any(1)
                valid = (idx<0)&connected&(conf>=self.threshold)&(pose[0]-last<=self.lifetime+.0001)
                candidate = np.flatnonzero(valid)
                if len(candidate):
                    near = np.linalg.norm(projected[candidate,None]-q[None],axis=-1).mean(-1)
                    retain = (near.min(1)>.85)
                    in_window = ((projected[candidate]>=LOW)&(projected[candidate]<=HIGH)).all(-1)
                    chosen = candidate[retain&(in_window.sum(1)>=10)]
                    chosen = chosen[np.argsort(-conf[chosen])[:max(1,n//5)]]
                    idx[chosen] = n+np.arange(len(chosen))
                    q = np.concatenate([q,projected[chosen].clip(LOW,HIGH)])
                    stamps = np.r_[stamps,last[chosen]]
                    score = np.r_[score,conf[chosen]]
                    links = np.pad(links,((0,len(chosen)),)*2)
                # Project only historical edges with both endpoints re-associated or
                # one carried neighbor. Only direct observations enter the next graph.
                u,v = np.where(adj)
                live = (idx[u]>=0)&(idx[v]>=0)&((idx[u]<n)|(idx[v]<n))
                i,j = idx[u[live]],idx[v[live]]
                gap = np.linalg.norm(q[i,-1]-q[j,0],axis=1)
                c = (normalize(q[i,-1]-q[i,-3])*normalize(q[j,2]-q[j,0])).sum(1)
                ok = (gap<1.7)&(c>.45)&(~links[j,i])
                links[i[ok],j[ok]] = True
                take = np.arange(len(q))<n
                take |= links.any(1)|links.any(0)
                q,links = q[take],links[np.ix_(take,take)]
                stamps,score = stamps[take],score[take]
        # Prevent transitive promotion. Both a carried lane and a carried edge expire.
        memory = links.copy()
        memory[:n,:n] = edges
        self.past = q,memory,pose,score,stamps
        return q,links


def task(entry):
    assert entry['split']==2
    live = [Recent(option) for option in OPTIONS]
    tracks = [Identity() for _ in live]
    previous = [None]*len(live)
    sums = [Counter() for _ in live]
    last = None
    for i,_,obs in v5.stream(entry):
        q,adj,_,_,pose = obs
        shift,prob,confidence = v5.refine(obs)
        s = v5.apply_delta(q,shift,v5.plan['gain'])
        graph = v5.attach(s,adj,prob,v5.plan['cut'])
        terms = components(s,graph,confidence[:,0],pose,last)
        last = s,pose,confidence[:,0]
        moved = adjust(s,terms,v5.mode)
        results = [f(moved,graph,pose,confidence[:,0]) for f in live]
        y,known,edge = v5.v4.reference(i)[0]
        for j,(p,g) in enumerate(results):
            ids = tracks[j].publish(p,pose)
            cnt,previous[j] = measure(p,g,ids,y,known,edge,previous[j],pose)
            sums[j].update(cnt)
    return sums


def search():
    v5.load()
    v5.mode = read(OUT/'correction.json')['mode']
    trials = [Counter() for _ in OPTIONS]
    with mp.get_context('fork').Pool(16) as pool:
        for row in pool.imap(task,v5.v4.records(2)):
            for k,counts in enumerate(row):
                trials[k].update(counts)
    scores = []
    v4 = read(OUT/'sliding.json')['grid'][0]
    baseline = report(trials[0])
    for config, val in zip(OPTIONS,trials):
        r = report(val)
        print(config,r['pred'],r['tp'],r['half'],r['true_edges'],r['switches'],round(100*r['stable_rate'],2))
        ok = all(r[k]>=v4[k] for k in ('precision','f1','tp','half','true_edges','stable_rate'))
        ok &= (r['edge_precision'] >= max(.96,baseline['edge_precision']-.004)
               and r['stable_rate'] >= baseline['stable_rate'] and r['true_edges'] >= baseline['true_edges'])
        rank = r['successor_recall']+2.*r['stable_rate']+.3*r['f1']
        scores.append(dict(config=config,eligible=ok,rank=rank,**r))
    best = max((v for v in scores if v['eligible']),key=lambda v:v['rank'])
    print('selected',best['config'])
    atomic_json(OUT/'recent.json',dict(grid=scores,best=best,source=digest(OUT/'sliding.json')))


if __name__ == '__main__':
    search()
