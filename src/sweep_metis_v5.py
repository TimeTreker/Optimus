"""Extra one-second outages at a fixed stride, with index 39 reserved for exact replication."""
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


def trial(job):
    entry, expert = job
    row = entry['index']
    folder = BASE/'reserve' if expert else PARENT/'features'
    poses = frozen.other_poses if expert else frozen.poses
    bank, memory = TrackBank(), History()
    with np.load(folder/f'{row}.npz') as r:
        x,q,conf,pairs,offsets,ptr,ids = (r[k] for k in ('x','q','conf','pairs','offsets','ptr','ids'))
    # No masked query reads any observation after its anchor. The intact stream is independent.
    out = []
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
        target,_,stamp = frozen.reference(dest,expert)
        stats = {k:measure(lines,edges,np.arange(len(lines)),*target)[0]
                 for k,lines in [('base',prior),('strict',strict),('full',full)]}
        out.append(dict(index=row,offset=j+10,frame=stamp,elapsed=float(age),extra=len(extension),counts=stats))
    return out


if __name__ == '__main__':
    foundation()
    roads = Roads(frozen.OSM)
    summary = dict(weights=digest(OUT/'best.pt'), policy=digest(OUT/'recent.json'))
    for key, entries in [('held',frozen.records(3)), ('fresh', read(BASE/'audit.json')['reserve'])]:
        with mp.get_context('fork').Pool(12) as pool:
            results = [x for batch in pool.imap(trial, [(e,key=='fresh') for e in entries]) for x in batch]
        delta = [r['elapsed'] for r in results]
        print(key, 'time', min(delta),max(delta),'outside ±10ms',sum(abs(t-1.)>=.01 for t in delta))
        groups = {}
        for kind in ('anchor','additional','timed'):
            selected = [r for r in results if (r['offset']==39)==(kind=='anchor')]
            if kind=='timed':
                selected = [r for r in selected if abs(r['elapsed']-1.)<.01]
            groups[kind] = {}
            for k in ('base','strict','full'):
                counts = Counter()
                for record in selected:
                    counts.update(record['counts'][k])
                v = report(counts)
                v['any_hit'] = sum(r['counts'][k]['true_edges']>0 for r in selected)
                v['nonempty'] = sum(r['counts'][k]['target_edges']>0 for r in selected)
                if kind=='anchor':
                    parent = read(OUT/'linked'/(key+'.json'))['groups']['one_second'][k]
                    for field in ('frames','tp','half','target_edges','true_edges','pred','fp_known'):
                        assert parent[field] == v[field], (key,k,field,parent[field],v[field])
                groups[kind][k] = v
                print(key,kind,k,counts['frames'],counts['tp'],counts['half'],counts['true_edges'],counts['target_edges'],v['any_hit'])
        summary[key] = groups
        atomic_json(OUT/(key+'-sweep.json'),results)
    atomic_json(OUT/'outage-sweep.json',summary)

    import shutil
    from pathlib import Path
    times = {}
    for prefix, items, poses in [('path',frozen.records(3),frozen.poses),
                                 ('expert',read(BASE/'audit.json')['reserve'],frozen.other_poses)]:
        for r in items:
            first = r['begin']+30
            times[prefix+'-'+str(r['index'])] = (poses[first:first+20,0]-poses[first-1,0]).tolist()
    website = OUT/'linked'/'viewer'
    atomic_json(website/'sweep.json',dict(times=times,**summary))
    tmp = website/'sweep.tmp'
    shutil.copyfile(Path(__file__).with_name('metis_v5.html'),tmp)
    tmp.replace(website/'index.html')
