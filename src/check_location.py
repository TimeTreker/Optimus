"""Town15 diagnostic. Baseline sensor data read-only, CPU-only classical matching."""
import sys, time, json, gzip, multiprocessing as mp
import numpy as np
from align5k import src,OUT,WORK,SD,OSM,ROOT,read,load_clip,atomic_json,digest,request,SCENES
import build_memory5k as b
from lane_graph_metrics import LaneGraphMetrics
from location_service import (LocationService,pack_topology,match_graph,translated,rotation,navigation_fix,server)
from geometric_location import observed_fields,match_scores,OffsetFilter
from sd_local_map import metric,MapMemory
from topology_memory import TopologyMemory,topology_layer

START=30
END=50
TIMES=(0,4,9,14,16,19,20,22)
MODES=('short','long')
def init():
    src.init();b.start_worker()

def graph_data(g):
    return dict(lanes=[dict(id=v['id'],p=np.rint(np.array(v['center'])*100).astype(int).tolist(),age=round(v.get('age',0),2))
                       for v in g['lanes']],links=[[e['from'],e['to']] for e in g['successors']])
def trace(c):
    raw=load_clip(c);poses=src.poses(c)
    est={k:OffsetFilter() for k in SCENES}
    mem=TopologyMemory(b.meta['cuts'])
    occl=TopologyMemory(b.meta['cuts'])
    short=MapMemory(b.meta['cuts'])
    results=[];report=[];scores=[]
    measure={t:{k:LaneGraphMetrics() for k in MODES} for t in TIMES}
    fields=np.zeros((5,64,64),'f4');fields[0]=1
    for j,(obs,graph) in enumerate(raw):
        i=c*100+j;step=b.steps[i];pose=poses[j]
        evidence=src.evidence[i].astype('f4')
        prior=mem.read(step,[],evidence,graph)
        mem.update(prior,[],graph)
        local=pack_topology(mem.topology,evidence)
        directed,fresh=match_graph(local)
        raster=observed_fields(evidence,directed)
        record={};metrics=[];heat=[]
        for mode in SCENES:
            roads,offset=request(pose,mode,c)
            likelihood=match_scores(raster,roads) if fresh or np.max(evidence[1])+np.max(evidence[3])>.05 else None
            fix=est[mode].estimate(likelihood,step,hold=bool(roads))
            q=translated(*pose[:2],offset@rotation(pose[2]).T)
            n=navigation_fix((*q,pose[2]),fix,i,j*.1,str(c))['navigation_fix']
            error=float(np.linalg.norm(metric(n['latitude'],n['longitude'])-metric(*pose[:2])))
            assert abs(error-np.linalg.norm(fix.shift-offset))<1e-5
            metrics.append([float(np.linalg.norm(offset)),error,fix.confidence,float(fix.decision=='move')])
            heat.append(likelihood if likelihood is not None else np.zeros((13,13),'f4'))
            if mode in ('clean','m3','m5','reverse','lateral','stale','broken'):
                record[mode]=dict(pre=np.rint(np.array([r['points'] for r in roads])*100).astype(int).tolist(),
                    bias=offset.tolist(),estimate=fix.serialize(),error=error)
        report.append(metrics);scores.append(heat)
        blocked=START<=j<END
        sensed=dict(graph,lanes=[],successors=[]) if blocked else graph
        m0=short.update(short.read(step),[],sensed)
        m1=occl.read(step,[],fields if blocked else evidence,sensed,occluded=np.full((64,64),blocked))
        occl.update(m1,[],sensed)
        graphs=dict(short=topology_layer(m0),long=occl.topology)
        if blocked:
            for lane in graphs['long']['lanes']:
                assert lane['source']=='history' and lane['support']>=2
                assert lane['age']>=(j-START+1)*.1-.0001
            if j>=START+15:assert not graphs['long']['lanes']
        if j-START in TIMES:
            _,target=b.data.references(i)
            for k in MODES:measure[j-START][k].update(graphs[k],target)
        results.append(dict(maps=record,topology=graph_data(mem.topology),
            short=graph_data(graphs['short']),long=graph_data(graphs['long']),blocked=blocked))
    with gzip.open(OUT/f'geo-{c:02d}.gz','wt',compresslevel=1) as f:json.dump(results,f,allow_nan=False,separators=(',',':'))
    np.save(OUT/f'geom-{c:02d}.npy',np.array(scores,'f4'))
    return c,measure,report

def aggregate(errors):
    report={}
    for k,mode in enumerate(SCENES):
        raw,y,conf,move=errors[:,:,k].reshape(-1,4).T
        v=dict(before=float(raw.mean()),mean=float(y.mean()),median=float(np.median(y)),p95=float(np.percentile(y,95)),
             improved=float((y<raw-.01).mean()),worse=float((y>raw+.01).mean()),worse1=float((y>raw+1.).mean()),
             first=float(y[::100].mean()),moved=float(move.mean()),within1=float((y<1).mean()))
        report[mode]=v
        print(mode,'avg med p95 worse moved',*[round(v[key],3) for key in ('mean','median','p95','worse','moved')],flush=True)
    return report

def evaluate():
    assert read(SD/'report.json')['manifest']==digest(ROOT/'samples.json')
    stats={t:{k:LaneGraphMetrics() for k in MODES} for t in TIMES}
    start=time.monotonic()
    errors=np.empty((50,100,len(SCENES),4))
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for j,(c,meas,report) in enumerate(pool.imap_unordered(trace,range(50))):
            errors[c]=report
            for t in TIMES:
                for k in MODES:stats[t][k].count.update(meas[t][k].count)
            if j%10==9:print('clips',j+1,round(time.monotonic()-start,1),flush=True)
    occ={str(t):{k:dict(metrics=stats[t][k].report(),counts={a:float(b) for a,b in stats[t][k].count.items()}) for k in MODES} for t in TIMES}
    scores=aggregate(errors)
    np.save(OUT/'location_errors.npy',errors)
    atomic_json(OUT/'location.json',dict(occlusion=occ,metrics=scores,frames=5000,manifest=digest(ROOT/'samples.json')))
    print('masked 1s',occ['9']['long']['metrics'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='occlusion':evaluate()
    else:
        from bench_location import bench
        bench()
