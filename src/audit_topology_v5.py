"""Matched-frame comparisons. Metrics and images are downstream of the sensor-only streams."""
import base64
import copy
import gzip
import json
import multiprocessing as mp
import sys
import time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from lane_graph_metrics import LaneGraphMetrics
from temporal_topology import TemporalTopology, TopologyHead, correct
from topology_v5_data import (OUT,V4,ROOT,Inputs,Targets,MANIFEST,CKPT,read,digest,atomic_json,provenance)

VIEW = Path('/viewer')
RESULTS = OUT/'paired'
ARMS = ('fit','protected','supervised','geometry','fresh','temporal')
CODES = ('tp','pred','half','true_edges','target_lanes','target_edges')
BLANK = np.zeros((5,64,64),'f4')
BLANK[0] = 1.


def compact(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def init():
    global data,truth,supervised,temporal
    torch.set_num_threads(1)
    data,truth = Inputs(),Targets()
    source = digest(CKPT)
    supervised,temporal = [TopologyHead.load(OUT/(k+'.pt'),source) for k in ('supervised','temporal')]


def infer(stream,step,field,raw,blocked=None):
    if blocked:
        field,raw = BLANK,dict(lanes=[],successors=[])
    mask = None if blocked is None else np.full((64,64),blocked)
    p = stream.observe(step,field,raw,occluded=mask)
    return dict(fit=stream.memory.fitted,protected=p.graph,supervised=correct(supervised,p),
                geometry=correct(temporal,p,geometry_only=True),fresh=correct(temporal,p,fresh_only=True),
                temporal=correct(temporal,p))


def cm(p):
    return np.rint(np.asarray(p)*100).astype(int).tolist()


def match(pred,truth):
    d = np.linalg.norm(pred[:,None]-truth[None],axis=-1).mean(-1)
    rows,cols = linear_sum_assignment(d)
    keep = d[rows,cols]<=1.
    return rows[keep],cols[keep],d[rows[keep],cols[keep]]


def score(g,y,pack):
    metric = LaneGraphMetrics()
    metric.update(g,y)
    cnt = metric.count
    lanes = g['lanes']
    pred = np.asarray([l['center'] for l in lanes],float).reshape(-1,12,2)
    ref = y['center'].numpy()
    # Preserve the V4 half-metre calculation and float32 LaneGraphMetrics readout.
    cnt['half'] = int((match(pred,ref)[2]<=.5).sum())
    a,b,dist = match(pred.astype('f4'),ref)
    mapping = {lanes[i]['id']:int(k) for i,k in zip(a,b)}
    assert len(mapping)==cnt['matched_lanes']
    known,edges = y['known'].numpy(),y['edges'].numpy()
    links,confirmed,added = [],set(),[]
    for e in g['successors']:
        u,v = e['from'],e['to']
        links.append([u,v])
        i,j = mapping.get(u),mapping.get(v)
        valid = i is not None and j is not None and known[i,j]
        if valid and edges[i,j]:
            confirmed.add((i,j))
        if 'votes' in e:
            added.append([u,v])
            cnt['added'] += 1
            cnt['new_tp' if valid and edges[i,j] else 'new_fp' if valid else 'new_unknown'] += 1
    assert len(confirmed)==cnt['true_edges']
    state = ({int(k):pred[i] for i,k in zip(a,b)},confirmed)
    if not pack:
        return cnt,state,None
    result = dict(lanes=[],links=links,added=added,half=cnt['half'],hits=len(confirmed),
                  fragments=[cm(v['center']) for v in g.get('fragments',[])])
    half_ids = {lanes[i]['id'] for i,d in zip(a,dist) if d<=.5}
    for l in lanes:
        result['lanes'].append(dict(id=l['id'],ref=mapping.get(l['id'],-1),half=l['id'] in half_ids,
                p=cm(l['center']),left=cm(l['left']),right=cm(l['right']),age=round(l['age'],2),
                shift=round(l.get('shift_m',0),3)))
    return cnt,state,result


def continuity(previous,current,step,counts):
    before,then = previous
    now,today = current
    _,dx,dy,yaw = map(float,step)
    c,s = np.cos(yaw),np.sin(yaw)
    def move(q):
        return (q-[dx,dy])@np.array([[c,-s],[s,c]])
    d = np.linalg.norm(move(before['center'].numpy())[:,None]-now['center'].numpy()[None],axis=-1).mean(-1)
    ok = d<=.25
    ids = dict(np.argwhere(ok & (ok.sum(1,keepdims=True)==1) & (ok.sum(0,keepdims=True)==1)))
    positive = (now['known'] & now['edges'].bool()).numpy()
    for name,(past,links) in then.items():
        output,confirmed = today[name]
        cnt = counts[name]
        cnt['pairs'] += 1
        cnt['stable'] += len(ids)
        for i,j in ids.items():
            if i in past:
                cnt['previous_hit'] += 1
                if j not in output:
                    cnt['drop'] += 1
                else:
                    cnt['motion_error'] += float(np.linalg.norm(move(past[i])-output[j],axis=-1).mean())
        for i,j in links:
            if i in ids and j in ids and positive[ids[i],ids[j]]:
                cnt['previous_edge'] += 1
                cnt['drop_edge'] += int((ids[i],ids[j]) not in confirmed)


def assess(c):
    auto,clear = [TemporalTopology(data.cuts) for _ in range(2)]
    counts = defaultdict(Counter)
    pairs = defaultdict(Counter)
    frames = []
    prev = None
    for i,step,field,graph in data.clip(c):
        j = i%100
        sensor = infer(auto,step,field,graph)
        if j in (30,60):
            branch,start = copy.deepcopy(clear),j
        d = j-start if j>=30 else -1
        visible = infer(clear,step,field,graph,False)
        manual = infer(branch,step,field,graph,d<20) if 0<=d<26 else visible
        if 0<=d<20:
            for key in ('lanes','successors'):
                assert manual['protected'][key]==manual['fresh'][key]
            for g in manual.values():
                assert all(l['age']>=(d+1)*.1-1.e-5 for l in g['lanes'])
                if d>=15:
                    assert not g['lanes'] and not g['successors']
        y = truth(i)
        row = dict(ref=cm(y['center'].numpy()),links=np.argwhere((y['edges'].bool() & y['known']).numpy()).tolist(),
                   blocked=0<=d<20,phase=d if 0<=d<26 else -1)
        for mode,maps in [('sensor',sensor),('block',manual)]:
            groups = ['automatic'] if mode=='sensor' else []
            if mode=='block' and 0<=d<26:
                groups += [f'{start}-{d}',f'phase-{d}','blackout' if d<20 else 'recovery']
            states,packed = {},{}
            for name,g in maps.items():
                cnt,states[name],v = score(g,y,name!='geometry')
                for group in groups:
                    counts[group,name].update(cnt)
                if mode=='block':
                    clear_cnt = cnt if manual is visible else score(visible[name],y,False)[0]
                    counts['clear',name].update(clear_cnt)
                    if 20<=d<26:
                        counts[f'unmasked-{d}',name].update(clear_cnt)
                if v is not None:
                    packed[name] = v
            row[mode] = packed
            if mode=='sensor':
                if prev is not None:
                    continuity(prev,(y,states),step,pairs)
                prev = (y,states)
        frames.append(row)
    with gzip.open(RESULTS/f'replay-{c:02d}.gz','wt',compresslevel=1) as f:
        f.write(compact(frames))
    return c,counts,pairs


def report(cnt):
    metric = LaneGraphMetrics()
    metric.count.update(cnt)
    r = metric.report()
    tp,pred = cnt['matched_lanes'],cnt['predicted_lanes']
    r.update(tp=tp,pred=pred,f1=2*tp/max(1,pred+cnt['target_lanes']),
             **{key:cnt[key] for key in ('half','true_edges','added','new_tp','new_fp','new_unknown')})
    return r


def evaluate():
    RESULTS.mkdir(exist_ok=True)
    assert read(OUT/'check.json')['inputs']==provenance()
    hashes = {k:digest(OUT/(k+'.pt')) for k in ('temporal','supervised')}
    for k,h in hashes.items():
        assert h==read(OUT/(k+'.json'))['checkpoint']
    start = time.monotonic()
    total,pairs = defaultdict(Counter),defaultdict(Counter)
    byclip = {}
    with mp.get_context('fork').Pool(12,initializer=init) as pool:
        for j,(c,counts,stable) in enumerate(pool.imap_unordered(assess,range(50)),1):
            for k,cnt in counts.items():
                total[k].update(cnt)
            for k,cnt in stable.items():
                pairs[k].update(cnt)
            byclip[c] = {k:report(counts['automatic',k]) for k in ARMS}
            if j%10==0:
                print(j,'clips',round(time.monotonic()-start,2),'s')
    metrics = {}
    for (group,arm),cnt in sorted(total.items()):
        metrics.setdefault(group,{})[arm] = report(cnt)
    for name,cnt in pairs.items():
        assert cnt['pairs']==4950
        cnt.update(dict(lane_drop=cnt['drop']/cnt['previous_hit'],edge_drop=cnt['drop_edge']/cnt['previous_edge'],
                        jitter_m=cnt['motion_error']/(cnt['previous_hit']-cnt['drop'])))
    for group in ['automatic','phase-9','phase-20','phase-25']:
        for arm in ARMS:
            rec = metrics[group][arm]
            print(group,arm,*[rec[k] for k in CODES],*[round(rec[k] or 0,5) for k in ('f1','successor_recall')])
    # Directly verify both baselines against prior runs, without training on them.
    for name,arm,group,ref in [('automatic','fit','automatic','automatic'),
                               ('protected','protected','automatic','automatic'),
                               ('results','fit','clear','clear'),('results','fit','phase-9','both')]:
        expected = read(V4/(name+'.json'))['all'][ref][arm]
        for k in CODES:
            assert expected[k]==metrics[group][arm][k],(k,expected[k],metrics[group][arm][k])
    if (OUT/'metrics.json').exists():
        for group,arms in read(OUT/'metrics.json')['groups'].items():
            assert all(metrics[group][name]==old for name,old in arms.items())
    atomic_json(RESULTS/'metrics.json',dict(manifest=MANIFEST,models=hashes,groups=metrics,continuity=pairs))
    atomic_json(RESULTS/'clips.json',dict(sorted(byclip.items())))
    print('PASS identical V4 counts')


def export_one(c):
    samples = read(ROOT/'samples.json')[100*c:100*c+100]
    with gzip.open(RESULTS/f'replay-{c:02d}.gz','rt') as f:
        frames = json.load(f)
    assert len(frames)==100
    events = []
    sums = defaultdict(Counter)
    for j,(row,sample) in enumerate(zip(frames,samples,strict=True)):
        photo = (Path(sample['folder'])/sample['files']['front']).read_bytes()
        assert photo.startswith(b'\xff\xd8') and photo.endswith(b'\xff\xd9')
        row.update(photo='data:image/jpeg;base64,'+base64.b64encode(photo).decode(),frame=sample['frame'])
        for mode in ('sensor','block'):
            for name,g in row[mode].items():
                ids = {v['id']:v['ref'] for v in g['lanes']}
                refs = [v for v in ids.values() if v>=0]
                assert len(set(refs))==len(refs) and all(k<len(row['ref']) for k in refs)
                assert sum([ids[a],ids[b]] in row['links'] for a,b in g['links'])==g['hits']
                g['tp'] = len(refs)
                if mode=='sensor' or row['phase']==9:
                    sums[mode,name].update(tp=g['tp'],pred=len(ids),half=g['half'],true_edges=g['hits'])
            a,b = row[mode]['protected'],row[mode]['temporal']
            delta = [b[k]-a[k] for k in ('tp','half','hits')]
            ids = {v['id']:v['ref'] for v in b['lanes']}
            added = sum([ids[u],ids[v]] in row['links'] for u,v in b['added'])
            if any(delta) or added:
                events.append([mode,j,*delta,added,row['phase']])
    body = base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    name = f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    return dict(route=sample['route'],weather=sample['weather'],index=c,file=name,events=events),sums


def write(path,text):
    tmp = path.with_suffix('.part')
    tmp.write_text(text)
    tmp.replace(path)


def export():
    metrics = read(RESULTS/'metrics.json')
    assert metrics['manifest']==digest(ROOT/'samples.json')
    key = digest(RESULTS/'metrics.json')[:12]
    clips,sums = [],defaultdict(Counter)
    with mp.get_context('fork').Pool(8) as pool:
        for clip,stats in pool.imap(export_one,range(50)):
            clips.append(clip)
            for k,cnt in stats.items():
                sums[k].update(cnt)
    for (mode,name),cnt in sums.items():
        expected = metrics['groups']['automatic' if mode=='sensor' else 'phase-9'][name]
        assert all(cnt[k]==expected[k] for k in ('tp','pred','half','true_edges'))
    payload = dict(key=key,clips=clips,metrics=metrics)
    atomic_json(OUT/'export.json',dict(key=key,clips=clips))
    html = Path('topology_v5.html').read_text()
    assert html.count('/*DATA*/null')==1
    write(VIEW/'index.html',html.replace('/*DATA*/null',compact(payload).replace('</','<\\/')))
    print('PASS 5000 original photos, paired maps, directed links and aggregate scores')


if __name__=='__main__':
    if sys.argv[1]=='evaluate':
        evaluate()
    elif sys.argv[1]=='export':
        export()
    else:
        raise ValueError(sys.argv[1])
