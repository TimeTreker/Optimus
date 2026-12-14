"""Replay with sensor-derived visibility, no synthetic occlusion or explicit mask."""
from geometry_v3 import *
from vector_memory import VectorMemory
from audit_geo3 import score

def one(c):
    raw,steps=data(c);mem=[TopologyMemory(b.meta['cuts']),VectorMemory(b.meta['cuts'])]
    results=[LaneGraphMetrics(),LaneGraphMetrics()]
    counts=Counter()
    for j,(_,graph) in enumerate(raw):
        i=c*100+j
        step=steps[j]
        field=src.evidence[i].astype('f4')
        outputs=[]
        for track in mem:
            prior=track.read(step,[],field,graph)
            track.update(prior,[],graph)
            outputs.append(track.topology)
        truth=b.data.references(i)[1]
        for g,v in zip(outputs,results):score(v,g,truth)
        for a,v in enumerate(outputs):
            counts[f'history{a}']+=sum(l['age']>.45 for l in v['lanes'])
        if graph_data(outputs[0])!=graph_data(outputs[1]):counts['changed']+=1
    return results,counts
def main():
    assert read(PREV/'location.json')['manifest']==digest(ROOT/'samples.json')
    total=[LaneGraphMetrics(),LaneGraphMetrics()]
    count=Counter()
    with mp.get_context('fork').Pool(8,initializer=init) as pool:
        for i,(results,c) in enumerate(pool.imap_unordered(one,range(50))):
            for a,v in zip(total,results):a.count.update(v.count)
            count.update(c)
            if i%10==9:print(i+1,'clips',flush=True)
    result={}
    for key,x in zip(['old','v51'],total):
        p=x.report()
        n=x.count
        p.update(f1=2*n['matched_lanes']/(n['target_lanes']+n['predicted_lanes']),tp=n['matched_lanes'],
                 pred=n['predicted_lanes'],side_m=n['side_sum']/n['side_points'],fragments=n['fragments'])
        result[key]=p
        print(key,p['tp'],p['pred'],p['f1'],p['successor_recall'])
    print(count)
    atomic_json(OUT/'automatic.json',dict(metrics=result,counts=dict(count),manifest=digest(ROOT/'samples.json')))
if __name__=='__main__':main()
