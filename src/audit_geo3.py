"""Fixed training clips, two blackout starts and a no-blackout control. Reports the unchanged V2 metric."""
from geometry_v3 import *
from vector_memory import VectorMemory
import copy
FAST='--sweep' in sys.argv
STABLE='--stable' in sys.argv
GATES=[.26,.31,.36,.41,.46,.51,.56,.61] if FAST else [VectorMemory({}).gate]
ARMS=['old']+['v'+str(round(g*100)) for g in GATES]
def score(metric,g,y):
    metric.update(g,y)
    metric.count['fragments']+=len(g.get('fragments',[]))
    # Also report a gated assignment. Never substitute this for the original metric.
    d=dist(points(g),y['center'].numpy())
    a,z=linear_sum_assignment(np.where(d<=1.,d,1000.))
    ok=d[a,z]<=1.
    metric.count['gated']+=int(ok.sum())
    metric.count['half']+=int((d[a,z]<=.5).sum())
    if g['lanes']:
        r,k=assignment(d)
        left=np.array([l['left'] for l in g['lanes']])[r]
        right=np.array([l['right'] for l in g['lanes']])[r]
        for side,q in [('left',left),('right',right)]:
            metric.count['side_sum']+=float(np.linalg.norm(q-y[side].numpy()[k],axis=-1).sum())
            metric.count['side_points']+=len(q)*12

def pack(g,truth):
    ref=truth['center'].numpy()
    a,z=assignment(dist(points(g),ref))
    pair={g['lanes'][i]['id']:int(j) for i,j in zip(a,z)}
    result=graph_data(g)
    result['fragments']=[np.rint(np.array(l['center'])*100).astype(int).tolist() for l in g.get('fragments',[])]
    for l,v in zip(result['lanes'],g['lanes']):
        l.update(c=round(v['confidence'],3),s=round(v['sigma_m'],3) if 'sigma_m' in v else None,
                 n=v['support'],ref=pair.get(v['id'],-1))
        for side in ('left','right'):
            l[side]=np.rint(np.asarray(v[side])*100).astype(int).tolist()
    assert all(a in {l['id'] for l in result['lanes']} and z in {l['id'] for l in result['lanes']} for a,z in result['links'])
    return result

def one(c):
    raw,steps=data(c)
    a=TopologyMemory(b.meta['cuts']);z=VectorMemory(b.meta['cuts'],stable=STABLE)
    Q={};records=[];times=[]
    with gzip.open(PREV/f'geo-{c:02d}.gz','rt') as f:prev=json.load(f)
    for j,(_,graph) in enumerate(raw):
        i=c*100+j;step=steps[j]
        if j in (30,60):
            cur=[copy.deepcopy(a)]+[copy.deepcopy(z) for _ in GATES]
            for arm,gate in zip(cur[1:],GATES):arm.gate=gate
            begin=j
        if FAST and j>=60:break
        old=apply(a,step,graph,i,False)
        t=time.perf_counter_ns()
        new=apply(z,step,graph,i,False)
        times.append((time.perf_counter_ns()-t)/1.e6)
        if STABLE:assert graph_data(old)==graph_data(new),('visible geometry changed',i)
        if FAST and j<30:continue
        if FAST and j>=45:break
        blocked=30<=j<50 or 60<=j<80
        graphs=[old,new]
        d=j-begin if j>=30 else -1
        if 0<=d<=25:
            graphs=[apply(track,step,graph,i,blocked) for track in cur]
            if blocked:
                for current in graphs:
                    assert all(l['source']=='history' and l['age']>=(d+1)/10-1.e-5 for l in current['lanes'])
                    if d>=15:assert not current['lanes']
            if begin==30:
                assert graph_data(graphs[0])==prev[j]['long'],('baseline drift',c,j)
        if FAST and d not in (4,9,14):continue
        truth=b.data.references(i)[1]
        if d in TIMES:
            for name,g in zip(ARMS,graphs):
                score(Q.setdefault((begin,d,name),LaneGraphMetrics()),g,truth)
        if FAST:continue
        for name,g in zip(ARMS,[old,new]):
            score(Q.setdefault((0,0,name),LaneGraphMetrics()),g,truth)
        actual=truth['center'].numpy()
        rec=dict(prev=pack(graphs[0],truth),now=pack(graphs[1],truth),blocked=blocked,
                 ref=np.rint(actual*100).astype(int).tolist(),
                 links=np.argwhere(truth['edges'].numpy()*truth['known'].numpy()>0).tolist())
        records.append(rec)
    if not FAST:
        with gzip.open(OUT/(('stable-' if STABLE else 'vectors-')+f'{c:02d}.gz'),'wt',compresslevel=2) as f:
            json.dump(records,f,separators=(',',':'),allow_nan=False)
    return Q,times

def run():
    start=time.monotonic();metrics={};times=[]
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for j,(q,t) in enumerate(pool.imap_unordered(one,range(50))):
            for k,x in q.items():metrics.setdefault(k,LaneGraphMetrics()).count.update(x.count)
            times+=t
            if j%10==9:print(j+1,'clips',round(time.monotonic()-start,2),flush=True)
    report={}
    previous=read(PREV/'location.json')
    for (begin,d,name),v in metrics.items():
        n=v.count;p=v.report()
        if begin and name=='old':
            assert previous['occlusion' if begin==30 else 'repeat'][str(d)]['long']['counts']['matched_lanes']==n['matched_lanes']
        pr=p['lane_precision'] or 0;rc=p['lane_recall'] or 0
        p.update(f1=2*pr*rc/max(pr+rc,1.e-9),tp=n['matched_lanes'],pred=n['predicted_lanes'],fragments=n['fragments'],
                 gated=n['gated'],half=n['half'],side_m=n['side_sum']/max(1,n['side_points']))
        report.setdefault(str(begin),{}).setdefault(str(d),{})[name]=p
        if d==9 or begin==0:print(begin,name,'hits',p['tp'],p['pred'],'P/R/F1/links',*[round(q,3) for q in [pr,rc,p['f1'],p['successor_recall'] or 0]],flush=True)
    atomic_json(OUT/('sweep.json' if FAST else 'stable.json' if STABLE else 'results.json'),dict(metrics=report,manifest=previous['manifest'],
       arms=ARMS,ms=np.percentile(times,[50,95,99]).tolist(),clips=50))
