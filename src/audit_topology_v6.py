"""Compare frozen V4 and V5 with V6 under matched sensor and interruption streams."""
import base64
import copy
from collections import Counter,defaultdict
from dataclasses import replace
from pathlib import Path
import gzip
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import torch

from audit_topology_v5 import (cm,score,report,continuity,compact,write,VIEW,CODES)
from topology_v5_data import OUT,ROOT,CKPT,Targets,Inputs,read,digest,MANIFEST,atomic_json,provenance
from diagnose_topology_v6 import V5,observe,verify
from train_topology_v6 import BASE,reliability
from point_topology import PointReadout,render
from temporal_topology import TemporalTopology,correct

ARMS = ('protected','supervised','threshold','calibration','mask','points','combined','guarded')
SHOW = ('protected','supervised','combined','guarded')


def init():
    global model,data,truth
    torch.set_num_threads(1)
    data,truth = Inputs(),Targets()
    model = PointReadout.load(BASE,OUT/'point.pt',digest(CKPT))


def infer(p):
    pred = model.predict(p)
    common = dict(calibrate=False,guard=False)
    raw = replace(pred,calibrated=pred.raw)
    masked = replace(pred,point_delta=pred.old_delta)
    arms = dict(
        protected=p.graph,supervised=correct(model.base,p),
        threshold=render(p,raw,pointwise=False,guard=False),
        calibration=render(p,pred,pointwise=False,guard=False),
        mask=render(p,masked,**common),points=render(p,pred,**common),
        combined=render(p,pred,guard=False),guarded=render(p,pred))
    return arms,pred


def check_points(p,g):
    old = {l['id']:l for l in p.graph['lanes']}
    count = Counter()
    for v in g['lanes']:
        before = old[v['id']]
        assert v['age']==before['age'] and v['support']==before['support']
        count['held'] += int(v.get('held',False))
        if 'moved' not in v:
            continue
        count['adjusted'] += 1
        count['history_adjusted'] += int(v['age']>0)
        count['moved_points'] += sum(v['moved'])
        for j,ok in enumerate(v['supported']):
            if not ok:
                assert all(v[k][j]==before[k][j] for k in ('center','left','right'))
                count['unchanged_unsupported'] += 1
    return count


def assess(c):
    auto,clear = TemporalTopology(data.cuts),TemporalTopology(data.cuts)
    counts,pairs,actions = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    cal = defaultdict(list)
    frames,previous = [],None
    for i,step,field,graph in data.clip(c):
        j = i%100
        sensor = observe(auto,step,field,graph)
        if j in (30,60):
            branch,start = copy.deepcopy(clear),j
        d = j-start if j>=30 else -1
        visible = observe(clear,step,field,graph,False)
        test = observe(branch,step,field,graph,d<20) if 0<=d<26 else visible
        row = dict(blocked=0<=d<20,phase=d if 0<=d<26 else -1)
        for mode,p in [('sensor',sensor),('block',test)]:
            arms,pred = infer(p)
            if mode=='block' and row['blocked']:
                assert all(l['age']>=(d+1)*.1-1.e-5 for l in p.graph['lanes'])
                for g in arms.values():
                    if d>=15:
                        assert not g['lanes'] and not g['successors']
                held = arms['guarded']
                assert held['successors']==p.graph['successors'] and len(held['lanes'])==len(p.graph['lanes'])
                for a,b in zip(held['lanes'],p.graph['lanes'],strict=True):
                    assert all(a[k]==b[k] for k in ('id','center','left','right','age','support'))
            groups = ['automatic'] if mode=='sensor' else []
            if mode=='block' and row['phase']>=0:
                groups = [f'phase-{d}',f'{start}-{d}','blackout' if d<20 else 'recovery']
            if not groups:
                groups = ['outside_window']
            y = truth(i)
            states,packed = {},{}
            for name,g in arms.items():
                if mode=='block' and row['phase']<0 and name not in SHOW:
                    continue
                cnt,states[name],v = score(g,y,name in SHOW)
                if name in ('guarded','combined'):
                    checks = check_points(p,g)
                    for group in groups:
                        actions[group,name].update(checks)
                for group in groups:
                    counts[group,name].update(cnt)
                if v is not None:
                    if name in ('combined','guarded'):
                        for dst,l in zip(v['lanes'],g['lanes'],strict=True):
                            if l['age']>0:
                                dst.update(prob=round(l['match_score'],3),raw=round(l['raw_match_score'],3),
                                           held=l['held'])
                            if 'supported' in l:
                                dst['mask'] = sum(1<<j for j,b in enumerate(l['supported']) if b)
                    packed[name] = v
            row[mode] = packed
            if mode=='sensor':
                if previous is not None:
                    continuity(previous,(y,states),step,pairs)
                previous = (y,states)
            # Fixed pre-correction assignment, including lanes that may be removed.
            for idx,v in enumerate(packed['protected']['lanes']):
                if v['age']<=0:
                    continue
                example = [float(pred.raw[idx]),float(pred.calibrated[idx]),int(v['ref']>=0)]
                for group in groups:
                    cal[group].append(example)
        row.update(ref=cm(y['center'].numpy()),links=np.argwhere((y['edges'].bool() & y['known']).numpy()).tolist())
        frames.append(row)
    with gzip.open(OUT/f'replay-{c:02d}.gz','wt',compresslevel=1) as f:
        f.write(compact(frames))
    return c,counts,pairs,actions,cal


def evaluate():
    verify()
    assert provenance()==read(OUT/'check.json')['inputs']
    train = read(OUT/'training.json')
    assert train['checkpoint']==digest(OUT/'point.pt') and train['base']==digest(BASE)
    start = time.monotonic()
    total,pairs,actions = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    cal = defaultdict(list)
    clips = {}
    with mp.get_context('fork').Pool(12,initializer=init) as pool:
        for j,(c,counts,stable,a,data) in enumerate(pool.imap_unordered(assess,range(50)),1):
            for k,cnt in counts.items():
                total[k].update(cnt)
            for k,cnt in stable.items():
                pairs[k].update(cnt)
            for k,cnt in a.items():
                actions[k].update(cnt)
            for group,values in data.items():
                cal[group].extend(values)
            clips[c] = {g:{k:report(counts[g,k]) for k in ARMS}
                        for g in ('automatic','blackout','phase-9','recovery')}
            if j%10==0:
                print(j,'clips',round(time.monotonic()-start,1),'s')
    metrics,quality,detail = {},{},{}
    for (group,arm),cnt in sorted(total.items()):
        if group!='outside_window':
            metrics.setdefault(group,{})[arm] = report(cnt)
    for (group,arm),cnt in actions.items():
        if group!='outside_window':
            detail.setdefault(group,{})[arm] = dict(cnt)
    for group,values in cal.items():
        if group!='outside_window':
            raw,adjusted,y = np.asarray(values).T
            quality[group] = dict(raw=reliability(raw,y),calibrated=reliability(adjusted,y))
    for name,cnt in pairs.items():
        assert cnt['pairs']==4950
        cnt.update(dict(lane_drop=cnt['drop']/cnt['previous_hit'],edge_drop=cnt['drop_edge']/cnt['previous_edge'],
                        jitter_m=cnt['motion_error']/(cnt['previous_hit']-cnt['drop'])))
    prev = read(V5/'paired/metrics.json')
    for group,arms in metrics.items():
        for name in ('protected','supervised'):
            for key in CODES:
                assert arms[name][key]==prev['groups'][group][name][key],(group,name,key)
        if group.startswith('phase-') and int(group[6:])<20:
            assert arms['protected']==arms['guarded']
    for group in ('automatic','phase-9','blackout','recovery'):
        for arm in ARMS:
            r = metrics[group][arm]
            print(group,arm,*[r[k] for k in CODES],*[round(r[k],5) for k in ('f1','successor_recall')])
    atomic_json(OUT/'metrics.json',dict(manifest=MANIFEST,checkpoint=train['checkpoint'],groups=metrics,
                                      continuity=pairs,calibration=quality,actions=detail))
    atomic_json(OUT/'clips.json',dict(sorted(clips.items())))
    print('PASS paired V4 and V5 controls across',len(metrics),'groups')


def export_one(c):
    samples = read(ROOT/'samples.json')[100*c:100*c+100]
    with gzip.open(OUT/f'replay-{c:02d}.gz','rt') as f:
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
            for left,right in [('supervised','combined'),('protected','combined'),('supervised','guarded')]:
                a,b = row[mode][left],row[mode][right]
                delta = [b[k]-a[k] for k in ('tp','half','hits')]
                if any(delta):
                    events.append([mode,j,*delta,left,right,row['phase']])
    body = base64.b64encode(gzip.compress(compact(frames).encode(),compresslevel=2,mtime=0)).decode()
    assert len(json.loads(gzip.decompress(base64.b64decode(body))))==100
    name = f'map-{c:02d}.js'
    write(VIEW/name,'window.vectorClip('+str(c)+',"'+body+'");')
    return dict(route=sample['route'],weather=sample['weather'],index=c,file=name,events=events),sums


def export():
    metrics = read(OUT/'metrics.json')
    assert metrics['manifest']==digest(ROOT/'samples.json')
    key = digest(OUT/'metrics.json')[:12]
    clips,sums = [],defaultdict(Counter)
    with mp.get_context('fork').Pool(8) as pool:
        for clip,stats in pool.imap(export_one,range(50)):
            clips.append(clip)
            for k,cnt in stats.items():
                sums[k].update(cnt)
    for (mode,name),cnt in sums.items():
        expected = metrics['groups']['automatic' if mode=='sensor' else 'phase-9'][name]
        assert all(cnt[k]==expected[k] for k in ('tp','pred','half','true_edges'))
    payload = dict(key=key,clips=clips,metrics=metrics,diagnosis=read(OUT/'diagnosis.json')['counts'])
    atomic_json(OUT/'export.json',dict(key=key,clips=clips))
    html = Path('topology_v6.html').read_text()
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
