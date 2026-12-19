"""Causal temporal geometry estimates. Reuse V5 weights, no additional fitting."""
from collections import defaultdict, Counter
import multiprocessing as mp
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

import report_metis_v5 as base
from metis_map_v5 import LOW, HIGH
from decode_metis_v2 import Identity, associations
from refit_topology_v11 import align
from metis_v2 import relative, normalize
from score_metis_v2 import measure, report
from prepare_metis_v4 import OUT, read, digest, atomic_json
from correct_metis_v5 import components, adjust

MODES = [(0.,0.,0.)]+[(alpha, anchor, compete)
                      for alpha in (.45,.65,.80,.90)
                      for anchor, compete in ((0.,0.),(.55,0.),(.55,1.),(.85,1.))]


class Filter:
    def __init__(self, config):
        self.alpha, self.anchor, self.compete = config
        self.last = None

    def update(self, q, pose, confidence):
        out = q.copy()
        if self.last is not None and self.alpha and len(q):
            point, stamp, prev = self.last
            if len(point) and .001 < pose[0]-stamp[0] <= .35:
                motion = relative(stamp,pose)
                a,b = associations(point,q,motion,1.6)
                before = align(point[a],motion)
                delta = before-q[b]
                if self.compete >= 2:
                    # A border intersection slides along its tangent as the vehicle moves.
                    # Transport the observed sub-interval before point-wise filtering.
                    grid = np.linspace(0.,1.,12,dtype='f4')[None,:,None]
                    for k, direction, blend in ((0,1,1.-grid),(-1,-1,grid)):
                        prev_end = point[a,k]
                        now_end = q[b,k]
                        prev_dist = np.concatenate([prev_end-LOW,HIGH-prev_end],1)
                        side = prev_dist.argmin(1)
                        cur_dist = np.concatenate([now_end-LOW,HIGH-now_end],1)
                        index = np.arange(len(a))
                        stable = (prev_dist[index,side]<.9)&(cur_dist[index,side]<.9)
                        tangent = normalize(before[:,k]-before[:,k+direction*3])
                        axis = side%2
                        speed = tangent[index,axis]
                        distance = (now_end-before[:,k])[index,axis]
                        shift = np.divide(distance,speed,out=np.zeros_like(speed),where=abs(speed)>.35)
                        shift = np.where(stable,shift.clip(-1.8,1.8),0.)
                        delta += (shift[:,None]*tangent)[:,None]*blend
                margin = np.minimum(q[b]-LOW,HIGH-q[b]).min(2)
                # Keep the window boundary mobile. Preserve meter-scale motion through odometry.
                weight = self.alpha*np.clip(margin/1.35,0.,1.)
                if self.anchor:
                    rel = prev[a]-confidence[b]
                    weight = np.clip(weight*(1.+self.anchor*rel[:,None]),0.,.94)
                if self.compete:
                    d = np.linalg.norm(q[:,None]-q[None],axis=-1).mean(-1)
                    close = (d[b]<1.75).sum(1)>1
                    weight[~close] *= {1.:.45,2.:.0,3.:.42,4.:.85}[self.compete]
                out[b] = (q[b]+weight[:,:,None]*delta).clip(LOW,HIGH)
        self.last = out, pose, confidence
        return out


def task(entry):
    assert entry['split'] == 2
    tracks = [Identity() for _ in range(len(MODES)+1)]
    strategies = [Filter(mode) for mode in MODES]
    previous = [None]*len(tracks)
    counts = [Counter() for _ in tracks]
    last = None
    for i,_,obs in base.stream(entry):
        q, adj, _, _, pose = obs
        delta, probability, trust = base.refine(obs)
        shifted = base.apply_delta(q,delta,base.plan['gain'])
        graph = base.attach(shifted,adj,probability,base.plan['cut'])
        terms = components(shifted,graph,trust[:,0],pose,last)
        last = shifted,pose,trust[:,0]
        moved = adjust(shifted,terms,base.mode)
        forecasts = [(q,adj)]+[(f.update(moved,pose,trust[:,0]),graph) for f in strategies]
        y, known, positive = base.v4.reference(i)[0]
        for j,(s,links) in enumerate(forecasts):
            ids = tracks[j].publish(s,pose)
            cnt, previous[j] = measure(s,links,ids,y,known,positive,previous[j],pose)
            counts[j].update(cnt)
    return counts


def search(sliding=False):
    global MODES
    if sliding:
        MODES = [(0.,0.,0.)]+[(alpha,.55,kind) for alpha in (.4,.55,.68,.78,.88) for kind in (2.,3.,4.)]
    base.load()
    base.mode = read(OUT/'correction.json')['mode']
    trials = [Counter() for _ in range(len(MODES)+1)]
    with mp.get_context('fork').Pool(16) as pool:
        for row in pool.imap(task,base.v4.records(2)):
            for a,b in zip(trials,row):
                a.update(b)
    scores = []
    prior = report(trials[0])
    for mode,r in zip([None]+MODES,trials):
        v = report(r)
        print(mode, v['tp'], v['half'], v['true_edges'], v['switches'], round(100*v['stable_rate'],3))
        ok = (v['edge_precision']>=.96 and v['stable_rate'] >= prior['stable_rate']
              and all(v[k]>=prior[k] for k in ('tp','half','true_edges','f1')))
        rank = (v['successor_recall']+v['f1']+.4*v['half']/v['target_lanes']
                +2.*min(.98,v['stable_rate']))
        scores.append(dict(mode=mode, eligible=ok, rank=rank, **v))
    candidates = [v for v in scores[1:] if v['eligible']]
    best = max(candidates or scores[1:],key=lambda v:v['rank'])
    print('selected',best['mode'],best['eligible'])
    atomic_json(OUT/('sliding.json' if sliding else 'smooth.json'),dict(grid=scores,mode=best['mode'],eligible=best['eligible'],
                                       source=digest(OUT/'correction.json')))


def chosen():
    files = [OUT/'smooth.json', OUT/'sliding.json']
    options = [read(f) for f in files]
    assert all(x['source'] == digest(OUT/'correction.json') for x in options)
    top = max((v for x in options for v in x['grid'] if v['eligible'] and v['mode']),
              key=lambda r:r['rank'])
    return dict(mode=top['mode'], eligible=True, source=options[0]['source'],
                policies=[digest(f) for f in files], best=top)


if __name__ == '__main__':
    search(sys.argv[1]=='sliding')
