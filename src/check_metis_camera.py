"""Audit paired map-read runs against the two frozen controls before publishing."""
from collections import Counter, defaultdict
from pathlib import Path
import base64
import gzip
import hashlib
import json
import time

import numpy as np
import torch

from bev_policy import relative_pose
from check_metis_query import load, confidence, matched, why, endpoint_distance, slots, digest
from metis_joint_data import splits, table
from score_camera_calibration import combine, KEYS as ARMS, CASES, VIEW as PUB, PARENT, ROOT, CAL, TARGET
from score_metis_v2 import report, associations
from town15_scene_targets import sensor_motion
from town15_fit_cache import atomic_json

MODELS=dict(base=PARENT, query=PARENT, camera=Path('/isolated'), context=ROOT)
SCORES={a: (PARENT/'viewer' if a in ('base','query') else PUB) for a in ARMS}
REFERENCES=('base','query','camera','without_read')


def assess_calibration(control,summary,manifest):
    assert control['complete'] and control['frames']==9598 and control['step']==TARGET
    assert control['model']=={k:summary[k]['model'] for k in ('base','query')}
    assert len(control['clips'])==len(manifest)
    assert {v['tag']:v['sha'] for v in control['clips']}==manifest
    result=combine(control['clips'])
    assert result==control['summary']
    for k in ('camera','context'):
        result.update(combine(summary[k]['clips']))
    assert set(result)==set(ARMS)|{'camera_internal','context_internal'}
    for measurements in result.values():
        assert tuple(measurements)==CASES
        for v in measurements.values():
            assert v['n']==38392 and 0<=v['active']<=v['n'] and 0<=v['improved']<=v['n']
            assert np.isfinite(list(v.values())).all()
    return result


def compare():
    _,dev=splits()
    manifest={e['tag']:e['sha'] for e in dev}
    assert len(manifest)==43
    spec=load(ROOT/'experiment.json')
    assert sum(b-a for _,a,b in spec['windows'])==2024 and len(spec['windows'])==256
    assert len({t for t,_,_ in spec['windows']})==8
    summary={arm:load(SCORES[arm]/(arm+'.json')) for arm in ARMS}
    checkpoints=[]
    for arm in ARMS:
        root=MODELS[arm]
        if arm!='base':
            cfg=load(root/'experiment.json')
            assert all(cfg[key]==spec[key] for key in ('start','end','sha','windows','startFrames'))
            assert cfg['arm']==arm and digest(root/'start.pt')==spec['sha']
        s=summary[arm]
        assert s['complete'] and s['frames']==9598 and s['step']==TARGET and s['arm']==arm
        assert digest(root/(arm+'.pt'))==s['model']
        state=torch.load(root/(arm+'.pt'),map_location='meta',weights_only=True)['state']
        checkpoints.append([state[k] for k in ('epoch','slot','offset','frames','steps')])
        assert len(s['clips'])==len(dev) and {v['tag']:v['sha'] for v in s['clips']}==manifest
        assert all(v['model']==s['model'] and v['step']==TARGET for v in s['clips'])
    assert checkpoints==[[1,1765,88,433862,55040]]*len(ARMS)
    calibration=assess_calibration(load(PUB/'control-calibration.json'),summary,manifest)
    mass={k:np.zeros(4) for k in ('camera','context')}
    active={k:np.zeros((3,4),dtype=int) for k in mass}
    yaw={k:np.zeros((3,4)) for k in ARMS}
    response={k:np.zeros((4,4)) for k in mass}
    fallback={k:np.zeros((3,4)) for k in mass}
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
            with gzip.open(SCORES[arm]/arm/(tag+'.json.gz'),'rt') as f:
                group=json.load(f)
            assert group['sha']==e['sha'] and group['step']==TARGET and group['model']==summary[arm]['model']
            sets[arm]=group['rows']
        with gzip.open(CAL/(tag+'.json.gz'),'rt') as f:
            ctrl=json.load(f)
        assert len(ctrl)==len(sets['base'])
        raw=(Path(e['folder'])/'samples.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==e['sha']
        sensors=[json.loads(line) for line in raw.splitlines()]
        sensor_motion(sensors)
        prev=None
        local={arm:Counter() for arm in (*ARMS,'without_read','camera_off')}
        assert len(sets['base'])==e['end']-e['begin']
        for idx,rows in enumerate(zip(*sets.values(),strict=True)):
            frames+=1
            data=dict(zip(ARMS,rows))
            frame=int(table('dev','frame')[e['begin']+idx])
            assert all(r['frame']==frame and r['index']==idx and r['time']==rows[0]['time'] for r in rows)
            assert ctrl[idx]['frame']==frame
            for arm in ARMS:
                row=data[arm]
                angles=np.asarray(ctrl[idx][arm] if arm in ctrl[idx] else row['yaw'])
                assert angles.shape==(3,4) and np.isfinite(angles).all()
                err=np.abs((angles-[0,-90,90,180]+180)%360-180)
                yaw[arm]+=err
                if arm in mass:
                    image=np.frombuffer(base64.b64decode(row['mass'],validate=True),np.uint8).reshape(4,1024)
                    trace=np.frombuffer(base64.b64decode(row['trace'],validate=True),np.uint8).reshape(4,1024,11)
                    delta=trace[:,:,:9].astype('i2').sum(2)-image
                    assert np.abs(delta).max()<=5 and not image[trace[:,:,9]==255].any()
                    flags=np.array(row['active'])
                    assert flags.shape==(3,4) and np.isin(flags,[0,1]).all()
                    assert idx or not (image.any() or flags.any())
                    mass[arm]+=image.sum(1)
                    active[arm]+=flags
                    coarse=np.array([[0,-90,90,180],[1,-91,91,179],[1,-91,91,179]])
                    residual=(angles-coarse+180)%360-180
                    # Holding the nominal suggestion fixed isolates camera-specific bias.
                    fixed_error=np.abs(residual[0]+np.array([1,-1,1,-1]))
                    response[arm]+=np.stack((residual[0],residual[1],
                                            np.abs(residual[1]-residual[0]),fixed_error))
                    fallback[arm]=np.maximum(fallback[arm],np.abs(angles-coarse)*(1-flags))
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
                for k in ('direct','fused','projected','before','geometry','links','without_read'):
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
                    if k=='without_read':
                        local['camera_off' if arm=='camera' else 'without_read'].update(values)
                    if k=='fused':
                        local[arm].update(values)
                        missed[arm].update(why(valid-good,g))
            new=data['context']['fused']
            controls={k:data[k]['fused'] for k in REFERENCES[:-1]}
            controls['without_read']=data['context']['without_read']
            for arm,old in controls.items():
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
    for arm in REFERENCES:
        failure=audit[arm+'Lost']
        assert sum(distances[arm].values())==failure['sourceMissing']+failure['destinationMissing']+2*failure['bothMissing']
        delta=changes[arm+'_true_edges']['net']
        assert sum(audit[arm+'Gained'].values())-sum(audit[arm+'Lost'].values())==delta
    for arm in ARMS:
        m=summary[arm]['summary']['fused']
        assert sum(missed[arm].values())+m['true_edges']==m['target_edges']
    detail={}
    for k in ARMS:
        per_camera=yaw[k]/frames
        for i,c in enumerate(CASES):
            assert abs(per_camera[i].mean()-calibration[k][c]['yaw_deg'])<.0002
            if k in mass:
                assert active[k][i].sum()==calibration[k][c]['active']
                assert fallback[k].max()<.0002
        detail[k]=dict(yaw_mae=per_camera.tolist())
        if k in mass:
            detail[k].update(yaw_response=dict(zip(
                ('nominal_signed','perturbed_signed','absolute_change','frozen_nominal_mae'),
                (response[k]/frames).tolist(),strict=True)))
            detail[k].update(active=active[k].tolist(),mass=(mass[k]/(frames*1024*255)).tolist())
    panel=load(PUB/'context-panel.json') if (PUB/'context-panel.json').exists() else None
    if panel is not None:
        assert panel['model']==summary['query']['model'] and panel['step']==TARGET
        assert all(v['frames']==192 for v in panel['summary'].values())
    result=dict(panel=panel,endpoint_distance=distances,continuity=continuity,missed=missed,
                calibration=calibration,per_camera=detail,
                step=TARGET,created=time.time(),frames=frames,clips=byclip,origin=spec,checkpoint=checkpoints[0],
                summary={arm:summary[arm]['summary'] for arm in ARMS},changes=changes,causes=audit,
                sha={arm:summary[arm]['model'] for arm in ARMS},
                ci={arm:confidence('context',arm,byclip) for arm in REFERENCES},
                additional_ci={k+'-'+r:confidence(k,r,byclip) for k,r in (
                    ('camera','camera_off'),('camera','query'),('camera','base'))},
                cases={k:sorted(v,reverse=True)[:50] for k,v in best.items()})
    atomic_json(PUB/'paired-summary.json',result)
    print('verified',frames,changes,audit,flush=True)


if __name__=='__main__':
    compare()
