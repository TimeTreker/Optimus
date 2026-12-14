"""Paired evaluation on the 5,000 training frames only. No reference data in memory or inference."""
from collections import Counter
import multiprocessing as mp
import gzip, json, time
import numpy as np
import torch
import build_memory5k as builder
from memory5k_inputs import WORK,ROOT,CKPT,read,atomic_json,digest,weights,KINDS,base_scene
from train_fusion5k import amp,RIG
from temporal_map_feedback import MapReadout,TemporalBEVWithMap,read_map,emit,D
from local_map_memory import MapMemory,LocalMap,fuse_lanes,vertices
from train_town15_full_fit import VectorTotals
from train_bev_vectors import point_cost
from lane_graph_metrics import LaneGraphMetrics
from audit_continuity5k import hits,transform

MODES=['base','off','on']
CLASSES=[k for k in KINDS if k!='stop_line']
TEMPORAL=['traffic_control_signal','crosswalk','direction_arrow','lane_divider','edge_line','center_line','stop_slow_marking','stop_line']

def load_head():
    ck=weights(WORK/'feedback.pt')
    assert ck['base']==read(WORK/'observations.json')
    model=MapReadout().eval()
    model.load_state_dict(ck['model'])
    return model

def init():
    global head
    torch.set_num_threads(1)
    builder.start_worker()
    head=load_head()

def mode_stats():
    return (VectorTotals(CLASSES,dict.fromkeys(CLASSES,0.)),LaneGraphMetrics(),
            {k:Counter() for k in TEMPORAL})

def continuity(last,current,step,stats,example):
    path={}
    for k in TEMPORAL:
        ref=[v for v in current['reference'] if v['kind']==k]
        pred={m:[v for v in current[m] if v['kind']==k] for m in MODES}
        matches={m:hits(p,ref) for m,p in pred.items()}
        path[k]=(ref,matches)
        for m in MODES:
            events=stats[m][2][k]
            events['objects']+=len(ref);events['detected']+=len(matches[m])
            hist={i for i,v in enumerate(pred[m]) if v.get('source')=='history'}
            events['carried']+=len(hist)
            events['carried_correct']+=len(hist.intersection(matches[m].values()))
        if not last or not ref or not last[k][0]:continue
        old,old_matches=last[k]
        distance=point_cost(transform(old,step),ref)
        mask=distance<=.25
        for i,j in np.argwhere(mask&(mask.sum(1,keepdims=True)==1)&(mask.sum(0,keepdims=True)==1)):
            for m in MODES:
                z=stats[m][2][k]
                z['pairs']+=1
                seen=i in old_matches[m]
                yes=j in matches[m]
                if seen:
                    z['previous_hit']+=1
                    z['kept' if yes else 'lost']+=1
                if seen and yes:z['double_hit']+=1
                if i in old_matches['off'] and i in old_matches['on']:
                    z['common']+=1
                    if not yes:z['common_lost']+=1
                if i in old_matches['off'] and j not in matches['off'] and yes:z['recovered']+=1
            if i in old_matches['off'] and j not in matches['off']:
                example.append([k,'recovered' if j in matches['on'] else 'lost',ref[j]['points']])
            if j in matches['off'] and j not in matches['on']:
                example.append([k,'regressed',ref[j]['points']])
    return path

@torch.inference_mode()
def compute(clip):
    stats={m:mode_stats() for m in MODES}
    cuts=builder.meta['cuts']
    output=[];last=None
    with np.load(WORK/f'train-{clip:02d}.npz') as a:
        rows,offsets=a['a'],a['starts']
    for i,direct,graph,prior,corrected,entries,n,x,p in builder.causal_frames(clip):
        j=i%100
        start,end=offsets[j:j+2]
        assert np.array_equal(rows[start:end,:x.shape[1]],x)
        off=LocalMap()
        on,graph_on=read_map(head,direct,graph,prior,builder.features[i],builder.scores[i],builder.meta['order'])
        blank,graph_off=read_map(head,direct,graph,off,builder.features[i],builder.scores[i],builder.meta['order'])
        if j==0:assert on==blank and graph_on==graph_off
        current=dict(base=[v for v in direct if v['score']>=cuts[v['kind']]],on=on,off=blank)
        targets,lanes=builder.data.references(i)
        for m in MODES:
            totals,graphs,_=stats[m]
            totals.update([current[m]],[targets])
            graphs.update(graph_on if m=='on' else graph,lanes)
        current['reference']=targets
        events=[]
        last=continuity(last,current,builder.steps[i,1:],stats,events)
        output.append(dict(on=on,off=blank,events=events))
    with gzip.open(WORK/f'pred-{clip:02d}.json.gz','wt',compresslevel=1) as f:
        json.dump(output,f,allow_nan=False,separators=(',',':'))
    return clip,stats

def stream_test():
    torch.set_num_threads(16)
    torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts=base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).eval()
    scene.encoder.image.cpu_bf16=True
    net=TemporalBEVWithMap.from_files(scene,CKPT,WORK/'feedback.pt')
    mem=net.new_stream()
    outcomes=[];changes=[]
    data=builder.data
    with torch.inference_mode():
        for i in range(10):
            ids=np.array([i])
            inds=np.stack((data.previous[ids],ids),axis=1)
            with amp('cpu'):
                result=net.step(mem,builder.steps[i],data.take('rgb',inds),data.take('lidar',inds),
                                data.take('motion',ids),data.take('returns',ids).float(),
                                calibration=scene.encoder.camera_parameters(RIG))
            assert all(v['age']>0 for v in result['prior_map'].elements)
            assert all(torch.isfinite(v).all() for v in result['traffic']['vectors'].values())
            if i==0 or i==5:
                with amp('cpu'):
                    empty=net(data.take('rgb',inds),data.take('lidar',inds),data.take('motion',ids),
                              data.take('returns',ids).float(),calibration=scene.encoder.camera_parameters(RIG),
                              local_map=LocalMap())
                assert result['observation_map'].elements==empty['observation_map'].elements
                changed=empty['map'].elements!=result['map'].elements
                changes.append(changed)
            outcomes.append([len(result[key].elements) for key in ('prior_map','observation_map','map','corrected_map')])
    assert not outcomes[0][0] and any(x[0] for x in outcomes[1:])
    assert changes==[False,True],changes
    print('identical sensor inputs, empty vs real memory changed frame 0 and frame 5:',changes,flush=True)
    print('raw streaming',outcomes,flush=True)
    return outcomes

def evaluate():
    torch.set_num_threads(1)
    started=time.monotonic()
    meta=read(WORK/'observations.json')
    training=read(WORK/'training.json')
    assert digest(WORK/'feedback.pt')==training['checkpoint']
    assert digest(ROOT/'samples.json')==meta['manifest'] and digest(CKPT)==meta['checkpoint']
    all_modes={m:mode_stats() for m in MODES}
    with mp.get_context('fork').Pool(10,initializer=init) as pool:
        for j,(c,metrics) in enumerate(pool.imap_unordered(compute,range(50))):
            for m in MODES:
                v,g,e=all_modes[m]
                cv,cg,ce=metrics[m]
                for k in CLASSES:v.counts[k].update(cv.counts[k])
                g.count.update(cg.count)
                for k in TEMPORAL:e[k].update(ce[k])
            if j%5==4:print('evaluated',j+1,round(time.monotonic()-started,1),flush=True)
    report={}
    base=read(ROOT/'fit/report.json')['final']
    for m in MODES:
        v,g,e=all_modes[m]
        elements=v.report()
        graph=g.report()
        for key in ('junction_lane_recall','intersection_successor_recall'):graph.pop(key,None)
        assert graph['frames']==5000
        if m=='base':
            for k in CLASSES:
                for key in ('matched','predicted','targets'):
                    assert elements['classes'][k][key]==base['vectors']['classes'][k][key],(k,key)
            assert abs(graph['successor_f1']-base['graph']['successor_f1'])<1e-8
            assert e['stop_line']['detected']==base['painted_stop']['matched']
            assert e['traffic_control_signal']['lost']==123 and e['crosswalk']['lost']==401
        for k in CLASSES:assert e[k]['detected']==elements['classes'][k]['matched']
        report[m]=dict(vectors=elements,graph=graph,temporal={k:dict(z) for k,z in e.items()})
        print(m,elements['macro_f1'],graph['successor_f1'],e['traffic_control_signal'],e['crosswalk'],flush=True)
    atomic_json(WORK/'scores.json',report)
    builder.start_worker()
    raw=stream_test()
    atomic_json(WORK/'report.json',dict(metrics=report,streaming=raw,training=training,meta=meta))
