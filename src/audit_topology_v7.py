"""Matched V5, guarded V6 and observation-driven V7. Targets are scoring only."""
import base64
import copy
import gzip
import json
import multiprocessing as mp
from collections import Counter,defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch

from audit_topology_v5 import cm,score,report,continuity,compact,write,VIEW,CODES
from audit_topology_v6 import check_points
from topology_v5_data import OUT,ROOT,Inputs,Targets,read,digest,MANIFEST,atomic_json,provenance
from diagnose_topology_v6 import V5,observe
from diagnose_topology_v7 import V6,check_sources
from train_topology_v7 import load
from point_topology import render
from temporal_topology import correct
from recovery_topology import RecoveryTopology,fuse

VARIANTS = ('anchor','masked','learned','blend','quarter','support','fresh','confirmed','confidence',
            'lateral','longitudinal','translation','shape')
ARMS = ('supervised','guarded')+VARIANTS


def init():
    global model,data,truth
    torch.set_num_threads(1)
    data,truth = Inputs(),Targets()
    model = load()


def infer(p,stream):
    pred = model.point.predict(p)
    weight = stream.reentry.weight
    arms = dict(supervised=correct(model.point.base,p),guarded=render(p,pred))
    estimate = model.estimate(p,stream.direct) if weight else None
    for k in VARIANTS:
        if not weight and k!='learned':
            arms[k] = arms['guarded']
            continue
        g = fuse(p,pred,weight,stream.direct,estimate,k)
        v6 = arms['guarded']
        assert g['successors']==v6['successors']
        assert [v['id'] for v in g['lanes']]==[v['id'] for v in v6['lanes']]
        if not weight:
            assert g==v6
        arms[k] = g
    return arms


def assess(c):
    auto,clear = RecoveryTopology(data.cuts,model),RecoveryTopology(data.cuts,model)
    counts,pairs,actions = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    frames,previous = [],{}
    for i,step,field,graph in data.clip(c):
        j = i%100
        sensor = observe(auto,step,field,graph)
        if j in (30,60):
            branch,start = copy.deepcopy(clear),j
        d = j-start if j>=30 else -1
        visible = observe(clear,step,field,graph,False)
        test = observe(branch,step,field,graph,d<20) if 0<=d<26 else visible
        row = dict(blocked=0<=d<20,phase=d if 0<=d<26 else -1)
        for mode,p,stream in [('sensor',sensor,auto),('block',test,branch if 0<=d<26 else clear)]:
            arms = infer(p,stream)
            weight = stream.reentry.weight
            if mode=='block' and row['blocked']:
                assert not weight
                assert all(l['age']>=(d+1)*.1-1.e-5 for l in p.graph['lanes'])
                if d>=15:
                    assert not p.graph['lanes'] and not p.graph['successors']
                held = arms['guarded']
                assert held['successors']==p.graph['successors']
                for a,b in zip(held['lanes'],p.graph['lanes'],strict=True):
                    assert all(a[k]==b[k] for k in ('id','center','left','right','age','support'))
            groups = ['automatic'] if mode=='sensor' else []
            if mode=='block' and row['phase']>=0:
                groups = [f'phase-{d}',f'{start}-{d}','blackout' if d<20 else 'recovery']
            y = truth(i)
            states,packed = {},{}
            results = {}
            for name,g in arms.items():
                if name in VARIANTS and not weight:
                    cnt,states[name],v = results['guarded']
                else:
                    cnt,states[name],v = score(g,y,True)
                    results[name] = cnt,states[name],v
                    if name!='supervised':
                        v['weight'] = weight if name in VARIANTS else 0.
                        for dst,l in zip(v['lanes'],g['lanes'],strict=True):
                            if l['age']>0:
                                dst.update(prob=round(l['match_score'],3),raw=round(l['raw_match_score'],3),
                                           held=l['held'])
                            if 'supported' in l:
                                dst['mask'] = sum(1<<j for j,b in enumerate(l['supported']) if b)
                if name!='supervised' and (weight or name=='guarded'):
                    checks = check_points(p,g)
                    if name!='guarded':
                        checks['gate_frames'] = int(weight>0)
                        checks['changed'] = sum(a['center']!=b['center'] for a,b in
                                                zip(g['lanes'],arms['guarded']['lanes'],strict=True))
                    else:
                        base_checks = checks
                elif name in VARIANTS:
                    checks = base_checks
                for group in groups:
                    counts[group,name].update(cnt)
                    if name!='supervised':
                        actions[group,name].update(checks)
                if name not in VARIANTS or weight:
                    packed[name] = v
            row[mode] = packed
            if mode=='sensor' or 20<=d<26:
                if mode in previous and (mode=='sensor' or d>20):
                    temp = defaultdict(Counter)
                    continuity(previous[mode],(y,states),step,temp)
                    for name,cnt in temp.items():
                        pairs[mode,name].update(cnt)
                previous[mode] = (y,states)
        row.update(ref=cm(y['center'].numpy()),links=np.argwhere((y['edges'].bool() & y['known']).numpy()).tolist())
        frames.append(row)
    with gzip.open(OUT/f'replay-{c:02d}.gz','wt',compresslevel=1) as f:
        f.write(compact(frames))
    return c,counts,pairs,actions


def evaluate():
    assert check_sources()==provenance()
    train = read(OUT/'training.json')
    assert train['checkpoint']==digest(OUT/'recovery.pt') and train['point']==digest(V6/'point.pt')
    start = time.monotonic()
    total,pairs,actions = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    clips = {}
    with mp.get_context('fork').Pool(12,initializer=init) as pool:
        for j,(c,counts,stable,a) in enumerate(pool.imap_unordered(assess,range(50)),1):
            for src,dst in [(counts,total),(stable,pairs),(a,actions)]:
                for k,cnt in src.items():
                    dst[k].update(cnt)
            clips[c] = {g:{k:report(counts[g,k]) for k in ARMS}
                        for g in ('automatic','blackout','phase-9','recovery')}
            if j%10==0:
                print(j,'clips',round(time.monotonic()-start,1),'s')
    metrics,detail,stability = {},{},{}
    for (group,arm),cnt in sorted(total.items()):
        metrics.setdefault(group,{})[arm] = report(cnt)
    for (group,arm),cnt in actions.items():
        detail.setdefault(group,{})[arm] = dict(cnt)
    for (mode,name),cnt in pairs.items():
        assert cnt['pairs']==(4950 if mode=='sensor' else 500)
        cnt.update(dict(lane_drop=cnt['drop']/cnt['previous_hit'],edge_drop=cnt['drop_edge']/cnt['previous_edge'],
                        jitter_m=cnt['motion_error']/(cnt['previous_hit']-cnt['drop'])))
        stability.setdefault(mode,{})[name] = cnt
    prior = dict(supervised=read(V5/'paired/metrics.json'),guarded=read(V6/'metrics.json'))
    assert len(metrics)==81
    for group,arms in metrics.items():
        for name,prev in prior.items():
            for key in CODES:
                assert arms[name][key]==prev['groups'][group][name][key],(group,name,key)
        if group.startswith('phase-') and int(group[6:])<20:
            for name in VARIANTS:
                assert arms[name]==arms['guarded']
    for group in ('automatic','phase-9','blackout','recovery'):
        for arm in ARMS:
            r = metrics[group][arm]
            print(group,arm,*[r[k] for k in CODES],*[round(r[k],5) for k in ('f1','successor_recall')])
    atomic_json(OUT/'metrics.json',dict(manifest=MANIFEST,checkpoint=train['checkpoint'],groups=metrics,
                                      continuity=stability,actions=detail))
    atomic_json(OUT/'clips.json',dict(sorted(clips.items())))
    print('PASS paired V5 and V6 controls across',len(metrics),'groups')


def export_one(c):
    causes = {r['index']:r['changes']['overall'] for r in read(OUT/'diagnosis.json')['frames'] if r['clip']==c}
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
        if row['phase']>=20:
            entry = causes[100*c+j]
            lost = entry['lost']['lanes']
            row['cause'] = [len(lost),sum(l['reason']=='over_1m' for l in lost),
                            sum(l['reason']=='reassigned' for l in lost),
                            len(entry['lost']['edges']),len(entry['gained']['edges'])]
        for mode in ('sensor','block'):
            # Identical geometries share a single stored copy in the player.
            for name in ARMS:
                g = row[mode].get(name,row[mode]['guarded'])
                ids = {v['id']:v['ref'] for v in g['lanes']}
                refs = [v for v in ids.values() if v>=0]
                assert len(set(refs))==len(refs) and all(k<len(row['ref']) for k in refs)
                assert sum([ids[a],ids[b]] in row['links'] for a,b in g['links'])==g['hits']
                g['tp'] = len(refs)
                groups = ['automatic'] if mode=='sensor' else []
                if mode=='block' and row['phase']>=0:
                    groups = ['phase-'+str(row['phase']),'blackout' if row['phase']<20 else 'recovery']
                for group in groups:
                    sums[group,name].update(tp=g['tp'],pred=len(ids),half=g['half'],true_edges=g['hits'])
            for left,right in [('supervised','guarded')]+[(base,v) for base in ('supervised','guarded') for v in VARIANTS]:
                a,b = row[mode][left],row[mode].get(right,row[mode]['guarded'])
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
        expected = metrics['groups'][mode][name]
        assert all(cnt[k]==expected[k] for k in ('tp','pred','half','true_edges'))
    payload = dict(key=key,clips=clips,metrics=metrics,diagnosis=read(OUT/'diagnosis.json')['counts'])
    atomic_json(OUT/'export.json',dict(key=key,clips=clips))
    html = Path('topology_v7.html').read_text()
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
