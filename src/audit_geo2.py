"""Matched replay and explicit geometry ablation. Both arms use exactly the same independent observations."""
from geometry_v2 import *
from topology_memory import TopologyMemory,crop_history
from geometric_location import ConsensusFilter,match_scores,observed_fields,RESET_M
from location_service import differences,match_graph,navigation_fix
from collections import Counter
ARMS=('short','crop','long')

def metrics():
    return {start:{t:{k:LaneGraphMetrics() for k in ARMS} for t in TIMES} for start in (30,60)}

def clip(c):
    raw=load_clip(c);poses=src.poses(c)
    mem=TopologyMemory(b.meta['cuts'])
    streams={m:ConsensusFilter() for m in SCENES}
    with gzip.open(OLD/f'geo-{c:02d}.gz','rt') as f:base=json.load(f)
    last=np.load(OLD/'location_errors.npy',mmap_mode='r')[c]
    tests={s:[TopologyMemory(b.meta['cuts'],refine=v) for v in (False,True)] for s in (30,60)}
    totals=metrics();counter=Counter()
    blank=np.zeros((5,64,64),'f4');blank[0]=1
    records=[];output=[]
    for j,(_,graph) in enumerate(raw):
        i=c*100+j;step=b.steps[i];pose=poses[j]
        field=src.evidence[i].astype('f4')
        memory=mem.read(step,[],field,graph)
        mem.update(memory,[],graph)
        topology=pack_topology(mem.topology,field)
        directed,fresh=match_graph(topology)
        raster=observed_fields(field,directed,validate=True)
        maps={};row=[]
        innovation=0. if not j else np.linalg.norm(metric(*pose[:2])-metric(*poses[j-1][:2])-step[1:3]@rotation(poses[j-1][2]).T)
        for level in (1.5,RESET_M):
            counter[('jump',str(level))]+=int(innovation>level)
        for k,mode in enumerate(SCENES):
            roads,offset=request(pose,mode,c)
            scores=match_scores(raster,roads,validate=True) if fresh or np.max(field[1])+np.max(field[3])>.05 else None
            filt=streams[mode]
            if innovation>RESET_M:
                filt.clear()
            est=filt.estimate(scores,step,hold=bool(roads))
            q=translated(*pose[:2],offset@rotation(pose[2]).T)
            fix=navigation_fix((*q,pose[2]),est,i,j*.1,str(c))['navigation_fix']
            err=float(np.linalg.norm(metric(fix['latitude'],fix['longitude'])-metric(*pose[:2])))
            assert abs(err-np.linalg.norm(est.shift-offset))<1.e-5
            row.append([float(np.linalg.norm(offset)),err,est.confidence,float(est.decision=='move')])
            counter[(mode,filt.reason)]+=1
            if mode in base[j]['maps']:
                old=base[j]['maps'][mode]
                assert abs(old['error']-last[j,k,1])<1.e-4
                maps[mode]=dict(pre=old['pre'],bias=offset.tolist(),estimate=est.serialize(),error=err,
                    prev=old['estimate']['shift'],old_error=old['error'],why=filt.reason,
                    diff=differences(topology,roads,est.shift))
        output.append(row)
        for start,arms in tests.items():
            if j>start+22 and start!=30:continue
            dt=j-start;blocked=0<=dt<20
            sensed=dict(graph,lanes=[],successors=[]) if blocked else graph
            for arm in arms:
                prior=arm.read(step,[],blank if blocked else field,sensed,occluded=np.full((64,64),blocked))
                arm.update(prior,[],sensed)
            g={'short':arms[0].topology,'long':arms[1].topology}
            if blocked:
                assert all(l['age']+1.e-5>=(dt+1)*.1 for l in g['long']['lanes'])
                if dt>=15:assert not g['long']['lanes']
            if dt in TIMES:
                _,target=b.data.references(i)
                g['crop']=crop_history(g['short'])
                for key in ARMS:totals[start][dt][key].update(g[key],target)
            if start==30:
                assert graph_data(g['short'])==base[j]['long'],('baseline changed',i)
                records.append(dict(maps=maps,topology=graph_data(mem.topology),short=graph_data(g['short']),
                                    long=graph_data(g['long']),blocked=blocked))
    with gzip.open(OUT/f'geo-{c:02d}.gz','wt',compresslevel=1) as f:
        json.dump(records,f,separators=(',',':'),allow_nan=False)
    return c,totals,output,counter

def run():
    old=read(OLD/'location.json')
    assert old['manifest']==digest(ROOT/'samples.json')==read(SD/'report.json')['manifest']
    totals=metrics();errors=np.empty((50,100,len(SCENES),4));stats=Counter()
    t0=time.monotonic()
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for n,(c,counts,values,counter) in enumerate(pool.imap_unordered(clip,range(50))):
            stats.update(counter);errors[c]=values
            for start in totals:
                for t in TIMES:
                    for k in ARMS:totals[start][t][k].count.update(counts[start][t][k].count)
            if n%10==9:print(n+1,'clips',round(time.monotonic()-t0,2),flush=True)
    summary={}
    for start,arm in totals.items():
        summary[start]={str(t):{k:dict(metrics=arm[t][k].report(),counts={x:float(y) for x,y in arm[t][k].count.items()}) for k in ARMS} for t in TIMES}
        print(start,'1s',[arm[9][k].count['matched_lanes'] for k in ARMS],flush=True)
    for t in TIMES:
        assert summary[30][str(t)]['short']['counts']['matched_lanes']==old['occlusion'][str(t)]['long']['counts']['matched_lanes']
    loc=aggregate(errors)
    np.save(OUT/'location_errors.npy',errors)
    atomic_json(OUT/'location.json',dict(occlusion=summary[30],repeat=summary[60],metrics=loc,baseline=old['metrics'],
         reasons={m:{k:v for (s,k),v in stats.items() if s==m} for m in [*SCENES,'jump']},frames=5000,manifest=old['manifest']))
