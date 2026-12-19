"""Reproduce V5 outages, then attribute errors using isolated diagnostic references."""
import multiprocessing as mp
import numpy as np
from collections import Counter
import report_metis_v4 as frozen
from diagnose_metis_v5 import foundation, BASE
from prepare_metis_v4 import OUT, PARENT, read, digest, atomic_json
from metis_v2 import TrackBank, relative, align, tokens, Roads
from decode_metis_v2 import candidates
from memory_metis_v5 import History
from metis_map_v5 import encode, frame
from score_metis_v2 import measure, report


from pathlib import Path
import report_metis_v5 as five
from diagnose_metis_v5 import assign
from metis_v2 import normalize

FIVE = Path('/five')


def load():
    global roads
    five.OUT = FIVE
    five.load()
    five.mode = read(FIVE/'correction.json')['mode']
    five.smooth = dict(recent=read(FIVE/'recent.json')['best']['config'])
    assert five.smooth['recent'] == [.86, .3, .25]
    roads = Roads(frozen.OSM)


def outages(entry, expert):
    row = entry['index']
    folder = BASE/'reserve' if expert else PARENT/'features'
    poses = frozen.other_poses if expert else frozen.poses
    bank, memory = TrackBank(), History()
    with np.load(folder/f'{row}.npz') as r:
        x,q,conf,pairs,offsets,ptr,ids = (r[k] for k in ('x','q','conf','pairs','offsets','ptr','ids'))
    # No masked query reads any observation after its anchor. The intact stream is independent.
    for j,i in enumerate(ids[:-10]):
        a,b = offsets[j:j+2]
        u,v = ptr[j:j+2]
        p = pairs[u:v,:3].astype('i8')
        p[:,:2] -= a
        edges = np.zeros((b-a,b-a),bool)
        edges[p[:,0],p[:,1]] = p[:,2]
        f = x[a:b].astype('f4')
        bank.update(q[a:b],conf[a:b],edges,poses[i],f[:,:72])
        if j%10 not in (8,9):
            continue
        prediction = encode(f,q[a:b],p)
        observed = frame(prediction,p,0,b-a,0,v-u)[0]
        memory.observe(observed,poses[i])
        if j%10 == 8:
            continue
        dest = ids[j+10]
        pose = poses[dest]
        age = pose[0]-poses[i,0]
        assert age>0.
        moved = align(q[a:b],relative(poses[i],pose))
        z,_ = tokens(bank,roads,moved,conf[a:b],edges,pose,None,age)
        if age>1.5001:
            moved, edges, z = moved[:0], edges[:0,:0], z[:0]
        inputs = candidates(moved,edges)
        anchor = frozen.predictions(z.astype('f2').astype('f4'),moved,inputs)
        prior = frozen.views(*anchor,edges,1.,False)['full'][0]
        strict = memory.project(prior,pose,False)[0]
        full,extension = memory.project(prior,pose,True)
        yield j, dest, float(age), (full, edges), extension


def support(q, y):
    """Overlap proxy. Require close samples in lane order on at least half of the shorter line."""
    if not len(q) or not len(y):
        return np.zeros((len(q), len(y)), bool)
    from scipy.spatial.distance import cdist
    d = cdist(q.reshape(-1,2),y.reshape(-1,2)).reshape(len(q),12,len(y),12)
    same = normalize(q[:,-1]-q[:,0]) @ normalize(y[:,-1]-y[:,0]).T > .86
    return same & (((d.min(3)<1.15).sum(1)>=6) | ((d.min(1)<1.15).sum(2)>=6))


def why(q, adj, target, pose, history):
    y, _, pos = target
    c, match = assign(q, y, adj, pos)
    u,v = np.where(pos)
    dist = np.linalg.norm(q[:,None]-y,axis=-1).mean(-1)
    def possible(t):
        hit = dist <= t
        pair = hit[:,u,None] & hit.T[v][None]
        pair &= ~np.eye(len(q),dtype=bool)[:,None,:]
        return bool(pair.any()), bool((pair & adj[:,None,:]).any())
    loose, loose_edge = possible(2.5)
    either, linked = possible(1.)
    seen = np.zeros(len(y),bool)
    edge_seen = False
    age_first = None
    recent = False
    for lines, edges, t in reversed(history):
        if pose[0]-t[0] > 4.0001:
            break
        ok = support(align(lines,relative(t,pose)),y)
        seen |= ok.any(0)
        a,b = np.where(edges)
        if (ok[a][:,u] & ok[b][:,v]).any():
            edge_seen = True
            age_first = round(float(pose[0]-t[0]),3)
            recent = age_first <= 1.3001
            break
    overlap = bool((seen[u] & seen[v]).any())
    one = bool((seen[u] | seen[v]).any())
    category = ('assignment' if linked else 'link' if c['both'] else 'competition' if either
                else 'drift_linked' if loose_edge else 'drift' if loose else 'lost_link' if edge_seen
                else 'partial_pair' if overlap else 'single' if one else 'none')
    return dict(reason=category, counts=dict(c), history_pair=overlap, history_link=edge_seen, recent=recent,
                last_link_seconds=age_first, no_edges=not adj.any(), no_lanes=not len(q),
                competing=linked, within25=loose, edge25=loose_edge,
                duplicate=bool(len(q) and ((dist<=1).sum(0)>1).any()))


def diagnose(entry):
    hist, rows, total = [], [], Counter()
    live = five.Evaluation()
    stream = five.stream(entry)
    last = -1
    for j,dest,age,(q,adj),extension in outages(entry,False):
        for _ in range(last+1,j+1):
            i,_,obs = next(stream)
            a,b = live.observe(obs)[0]['full']
            hist = hist[-30:]+[(a,b,obs[-1])]
            y,_,positive = frozen.reference(i)[0]
            total.update(assign(a,y,b,positive)[0])
        last = j
        stamp = frozen.poses[dest]
        target,_,frame_id = frozen.reference(dest)
        cnt = measure(q,adj,np.arange(len(q)),*target)[0]
        parent = evidence[entry['index'],j+10]
        assert cnt == parent['counts']['full'] and frame_id == parent['frame']
        if j==29 or abs(age-1.)>=.01 or not cnt['target_edges'] or cnt['true_edges']:
            continue
        rows.append(dict(index=entry['index'],offset=j+10,frame=frame_id,anchor=int(i),
                         drive=round(float(np.linalg.norm(relative(obs[-1],stamp)[:2])),2),
                         **why(q,adj,target,stamp,hist)))
    for i,_,obs in stream:
        a,b = live.observe(obs)[0]['full']
        y,_,pos = frozen.reference(i)[0]
        total.update(assign(a,y,b,pos)[0])
    return rows,total


if __name__ == '__main__':
    load()
    evidence = {(r['index'],r['offset']):r for r in read(FIVE/'held-sweep.json')}
    failures, total = [], Counter()
    with mp.get_context('fork').Pool(14) as pool:
        for records, counters in pool.imap(diagnose,frozen.records(3)):
            failures.extend(records)
            total.update(counters)
    assert len(failures) == 173 and total['correct']==7575
    reasons = Counter(r['reason'] for r in failures)
    flags = Counter({k:sum(int(r[k]) for r in failures) for k in failures[0] if type(failures[0][k]) is bool})
    counts = sum((Counter(r['counts']) for r in failures),Counter())
    print(total,reasons,flags,counts)
    atomic_json(OUT/'diagnosis.json',dict(reasons=reasons,flags=flags,counts=counts,auto=total,
                                         sweep=digest(FIVE/'held-sweep.json'),windows=failures))
