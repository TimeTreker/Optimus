"""Validate the complete aligned corpus before publishing cross-model differences."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import time
import numpy as np
import torch
from metis_joint_data import splits,table
from score_metis_query import ARMS,PUB,ROOT,TARGET
from score_metis_v2 import report, associations
from bev_policy import relative_pose
from town15_scene_targets import sensor_motion
from town15_fit_cache import atomic_json


def load(path):
    return json.loads(path.read_bytes())


def confidence(run,ref,clips):
    # Clip-cluster bootstrap. Sample whole recordings with replacement, never individual frames.
    draws=np.random.default_rng(55040).integers(0,len(clips),(5000,len(clips)))
    def metrics(arm):
        keys=('true_edges','target_edges','half','target_lanes','tp','pred')
        data=np.array([[clip[arm][k] for k in keys] for clip in clips])
        a,b,c,d,e,f=data[draws].sum(1).T
        return np.stack((a/b,c/d,2*e/(d+f)),1)
    delta=100*(metrics(run)-metrics(ref))
    return dict(zip(('connection','half_rate','lane'),np.quantile(delta,[.025,.975],axis=0).T.round(3).tolist()))


def matched(graph):
    lane=graph['m']
    return {(lane[i],lane[j]) for i,j,flag in graph['edges'] if flag==1}


def why(pairs,graph):
    assigned=set(graph['m'])
    return Counter('bothMissing' if a not in assigned and b not in assigned else
                   'sourceMissing' if a not in assigned else 'destinationMissing' if b not in assigned else
                   'edgeMissing' for a,b in pairs)


def endpoint_distance(pairs,graph,ref):
    # One occurrence per missing end of a directed reference link. Published lane geometry
    # in the viewer is rounded to cm, so reserve a 1 cm band around each decision point.
    assigned=set(graph['m'])
    indices=[i for edge in pairs for i in edge if i not in assigned]
    if not indices:
        return Counter()
    if not graph['p']:
        return Counter(noLane=len(indices))
    curves=np.asarray(graph['p'],dtype='f8')/100
    d=np.linalg.norm(ref[indices,None]-curves[None,:],axis=-1).mean(-1).min(1)
    return Counter('assignment' if v<.99 else 'boundary' if v<=1.01 else
                   'near' if v<1.49 else 'boundary' if v<=1.51 else 'far' for v in d)


def slots(graph,n):
    ids=np.full(n,-1,'i8')
    for idx,match in zip(graph['ids'],graph['m'],strict=True):
        if match>=0:
            assert ids[match]==-1
            ids[match]=idx
    return ids


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def compare():
    _,dev=splits()
    spec=load(ROOT/'experiment.json')
    assert sum(b-a for _,a,b in spec['windows'])==2024 and len(spec['windows'])==256
    summary={arm:load(PUB/(arm+'.json')) for arm in ARMS}
    assert digest(ROOT/'start.pt')==spec['sha']
    checkpoints=[]
    for arm in ARMS:
        s=summary[arm]
        assert s['complete'] and s['frames']==9598 and s['step']==TARGET
        assert digest(ROOT/(arm+'.pt'))==s['model']
        state=torch.load(ROOT/(arm+'.pt'),map_location='meta',weights_only=True)['state']
        checkpoints.append([state[k] for k in ('epoch','slot','offset','frames','steps')])
        assert {v['tag']:v['sha'] for v in s['clips']}=={e['tag']:e['sha'] for e in dev}
    assert checkpoints[0]==checkpoints[1]==checkpoints[2]
    byclip=[]
    counts={arm:defaultdict(Counter) for arm in ARMS}
    audit=defaultdict(Counter)
    distances=defaultdict(Counter)
    missed=defaultdict(Counter)
    continuity=defaultdict(Counter)
    frames=0
    best=defaultdict(list)
    changes=defaultdict(Counter)
    for e in dev:
        tag=e['tag']
        sets={}
        for arm in ARMS:
            with gzip.open(PUB/arm/(tag+'.json.gz'),'rt') as f:
                group=json.load(f)
            assert group['sha']==e['sha'] and group['step']==TARGET and group['model']==summary[arm]['model']
            sets[arm]=group['rows']
        raw=(Path(e['folder'])/'samples.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==e['sha']
        sensors=[json.loads(line) for line in raw.splitlines()]
        sensor_motion(sensors)
        prev=None
        local={arm:Counter() for arm in ARMS}
        assert len(sets['base'])==e['end']-e['begin']
        for idx,rows in enumerate(zip(*sets.values(),strict=True)):
            frames+=1
            data=dict(zip(ARMS,rows))
            frame=int(table('dev','frame')[e['begin']+idx])
            assert all(r['frame']==frame and r['index']==idx and r['time']==rows[0]['time'] for r in rows)
            truth=rows[0]['truth']
            valid={tuple(x) for x in truth['edges']}
            assert sensors[idx]['frame']==frame and sensors[idx]['sim_time_s']==rows[0]['time']
            n=len(truth['p'])
            j=e['begin']+idx
            ref=table('dev','lane_geometry')[j,:n,0].astype('f4')
            assert n==int(table('dev','lane_count')[j])
            assert valid==set(zip(*np.where(table('dev','lane_links')[j,1,:n,:n])))
            now={arm:slots(r['fused'],n) for arm,r in data.items()}
            if prev is not None and 0<rows[0]['time']-sensors[idx-1]['sim_time_s']<=.35:
                motion=relative_pose(sensors[idx-1],sensors[idx])
                u,v=associations(prev[0],ref,motion,.5)
                for arm in ARMS:
                    old_ids,new_ids=prev[1][arm][u],now[arm][v]
                    both=(old_ids>=0)&(new_ids>=0)
                    continuity[arm].update(possible=len(u),both=int(both.sum()),
                                           switches=int((both&(old_ids!=new_ids)).sum()))
            prev=(ref,now)
            for arm,row in data.items():
                assert ('projected' in row)==('projected' in rows[0])
                for k in ('direct','fused','projected','before','geometry','links'):
                    if k not in row:
                        continue
                    values=row[k]
                    if 'counts' in values:
                        g=values
                        values=g['counts']
                        good=matched(g)
                        assert good<=valid and len(good)==values['true_edges'] and len(g['p'])==values['pred']
                    assert values['target_edges']==len(valid) and values['target_lanes']==len(truth['p'])
                    counts[arm][k].update(values)
                    if k=='fused':
                        local[arm].update(values)
                        missed[arm].update(why(valid-good,g))
            new=data['query']['fused']
            for arm,old in (('base',data['base']['fused']),('protected',data['protected']['fused']),
                            ('before',data['query']['before'])):
                win=matched(new)-matched(old)
                lost=matched(old)-matched(new)
                audit[arm+'Gained'].update(why(win,old))
                audit[arm+'Lost'].update(why(lost,new))
                distances[arm].update(endpoint_distance(lost,new,ref))
                for k in ('half','true_edges','tp'):
                    d=new['counts'][k]-old['counts'][k]
                    changes[arm+'_'+k].update(dict(net=d,up=int(d>0),down=int(d<0),tied=int(d==0),
                        plus=max(0,d),minus=max(0,-d)))
                    if d:
                        best[arm+'_'+k+('_up' if d>0 else '_down')].append([abs(d),tag,idx,frame])
        byclip.append(dict(tag=tag,**{arm:report(v) for arm,v in local.items()}))
        print('checked',tag,frames,flush=True)
    assert frames==9598
    for arm in ARMS:
        assert {k:report(v) for k,v in counts[arm].items()}==summary[arm]['summary']
    for arm in ('base','protected','before'):
        failure=audit[arm+'Lost']
        assert sum(distances[arm].values())==failure['sourceMissing']+failure['destinationMissing']+2*failure['bothMissing']
        delta=changes[arm+'_true_edges']['net']
        assert sum(audit[arm+'Gained'].values())-sum(audit[arm+'Lost'].values())==delta
    for arm in ARMS:
        m=summary[arm]['summary']['fused']
        assert sum(missed[arm].values())+m['true_edges']==m['target_edges']
    estimates={}
    for name in ('start','query'):
        path=PUB/('estimates-'+name+'.json')
        if path.is_file():
            item=load(path)
            assert item['sha']==digest(ROOT/(name+'.pt'))
            estimates[name]=item
    sensitivity={}
    for name in ('start','query'):
        path=PUB/('calibration-'+name+'.json')
        if path.is_file():
            item=load(path)
            assert item['sha']==digest(ROOT/(name+'.pt'))
            sensitivity[name]=item
    result=dict(endpoint_distance=distances,continuity=continuity,missed=missed,estimates=estimates,sensitivity=sensitivity,
                step=TARGET,created=time.time(),frames=frames,clips=byclip,origin=spec,checkpoint=checkpoints[0],
                summary={arm:summary[arm]['summary'] for arm in ARMS},changes=changes,causes=audit,
                sha={arm:summary[arm]['model'] for arm in ARMS},
                ci={arm:confidence('query',arm,byclip) for arm in ('base','protected')},
                cases={k:sorted(v,reverse=True)[:50] for k,v in best.items()})
    atomic_json(PUB/'paired-summary.json',result)
    print('verified',frames,changes,audit,flush=True)


if __name__=='__main__':
    compare()
