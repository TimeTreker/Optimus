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
from score_camera_calibration import combine, CASES, VIEW as PUB, PARENT, ROOT, TARGET
from score_lidar_alignment import BIAS
from guarded_probes import SOURCES, MAP_RUNS
from score_metis_v2 import report, associations
from town15_scene_targets import sensor_motion
from town15_fit_cache import atomic_json

MODELS=dict(base=PARENT,query=PARENT,context=Path('/parent'),guarded=ROOT)
ARMS=tuple(MODELS)
SCORES={k:v/'viewer' for k,v in MODELS.items()}
REFERENCES=('base','query','context','without_read','past_off')
NOMINAL=np.array([0.,-90.,90.,180.])


def check_motion(row,totals):
    traces=row['feature']
    assert set(traces)==set(MAP_RUNS)
    assert not traces['slip']['used'] and not traces['slam']['bias']
    assert traces['slip']['bias']==traces['relocated']['bias']
    for mode,t in traces.items():
        d=np.asarray(t['change'])
        s=t['bias']
        initial=s*np.array([.16,.32,.65])
        new=initial+d
        if t['used']:
            assert t['n']>=50 and t['check']>=16
            assert sum(t['after'])<sum(t['before'])
        else:
            assert not d.any()
        if mode=='slam':
            layer=np.frombuffer(base64.b64decode(t['layer'],validate=True),'u1').reshape(3,32,32)
            assert row['index'] or not layer[0].any()
            totals['exposure'].update(fresh=t['fresh'],seen=t['seen'])
        info=totals[mode+('_perturbed' if s else '_ordinary')]
        info.update(frames=1,used=int(t['used']),dx=float(abs(d[0])),dy=float(abs(d[1])),
                    trans=float(np.linalg.norm(new[:2])),yaw=float(abs(new[2])),
                    before=float(np.linalg.norm(initial[:2])),before_deg=float(abs(initial[2])),
                    closer=int(np.linalg.norm(new[:2])<np.linalg.norm(initial[:2])),
                    farther=int(np.linalg.norm(new[:2])>np.linalg.norm(initial[:2])))


def trajectory(poses,rows,totals,drift_examples,tag):
    # Offline evaluator only. The inference process never gets label_pose.
    def matrix(x,y,a):
        c,s=np.cos(a),np.sin(a)
        return np.array([[c,-s,x],[s,c,y],[0.,0.,1.]])
    ref=np.stack([matrix(*r['label_pose']['xyz_m'][:2],r['label_pose']['yaw_rad']) for r in poses])
    stamps=np.asarray([r['sim_time_s'] for r in poses])
    assert len(rows)==len(poses) and (np.diff(stamps)>0).all()
    valid=np.cumsum(np.r_[0,np.diff(stamps)>.35])
    tracks={}
    skip_count=np.cumsum([int(t['feature']['relocated']['bias']!=0 and
                              not t['feature']['relocated']['used']) for t in rows])
    signed=np.cumsum([t['feature']['relocated']['bias'] for t in rows])
    for name in ('guarded',*MAP_RUNS,'translation','rotation'):
        path=[np.eye(3)]
        for i in range(1,len(rows)):
            odom=relative_pose(poses[i-1],poses[i]).astype('f8')
            if name!='guarded':
                t=rows[i]['feature']['relocated' if name in ('translation','rotation') else name]
                # Integrate the saved corrections on the same path. No second model inference.
                axes={'translation':[1,1,0],'rotation':[0,0,1]}.get(name,[1,1,1])
                delta=np.array(t['change'])*axes+np.array([.16,.32,.65])*t['bias']
                delta[2]=np.deg2rad(delta[2])
                odom+=delta
            path.append(path[-1]@matrix(*odom))
        tracks[name]=np.stack(path)
    for horizon in (1,5):
        f=np.searchsorted(stamps,stamps+horizon-.025)
        a=np.flatnonzero(f<len(stamps))
        b=f[a]
        ok=(np.abs(stamps[b]-stamps[a]-horizon)<.025)&(valid[a]==valid[b])
        a,b=a[ok],b[ok]
        exact=np.linalg.inv(ref[a])@ref[b]
        dist={}
        for name,path in tracks.items():
            err=np.linalg.inv(exact)@np.linalg.inv(path[a])@path[b]
            d=np.linalg.norm(err[:,:2,2],axis=1)
            ang=np.abs(np.rad2deg(np.arctan2(err[:,1,0],err[:,0,0])))
            assert np.isfinite(d).all() and np.isfinite(ang).all()
            totals[name+'_'+str(horizon)].update(samples=len(a),meters=float(d.sum()),deg=float(ang.sum()))
            if name!='guarded':
                groups=dict(skipped=skip_count[b]>skip_count[a],all_accepted=skip_count[b]==skip_count[a],
                            opposite=signed[b]==signed[a],unbalanced=signed[b]!=signed[a])
                for group,select in groups.items():
                    totals[name+'_'+str(horizon)+'_'+group].update(
                        samples=int(select.sum()),meters=float(d[select].sum()),deg=float(ang[select].sum()))
            dist[name]=d
        for old,new in (('guarded','slam'),('slip','relocated')):
            for j,i in enumerate(b):
                delta=dist[old][j]-dist[new][j]
                if abs(delta)>.00001:
                    drift_examples[new+'_'+str(horizon)+('_up' if delta>0 else '_down')].append(
                        [round(abs(float(delta)),5),tag,int(i),rows[i]['frame'],int(a[j]),
                         round(float(dist[old][j]),5),round(float(dist[new][j]),5)])


def unpack(tag,name):
    with gzip.open(PUB/name/(tag+'.json.gz'),'rt') as f:
        return json.load(f)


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
    prior=load(SCORES['context']/'paired-summary.json')
    assert all(prior['sha'][k]==summary[k]['model'] for k in ARMS[:3])
    calibration={k:prior['calibration'][k] for k in ARMS[:3]}
    calibration.update(combine(summary['guarded']['clips']))
    inputs={k:np.zeros(4) for k in SOURCES}
    final={k:np.zeros(4) for k in SOURCES}
    pose=defaultdict(Counter)
    old=load(PUB/'losses.json')['losses']
    trajectory_stats=defaultdict(Counter)
    windows=defaultdict(list)
    losses={}
    rescued={}
    maintained={}
    manifest_lost=[(r['tag'],r['index'],tuple(r['edge'])) for r in old]
    yaw=np.zeros((3,4))
    active=np.zeros((3,4))
    max_shift=0.
    displaced=0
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
        ctrl=unpack(tag,'alignment')
        sub=unpack(tag,'submap')
        assert ctrl['sha']==sub['sha']==e['sha'] and ctrl['tag']==sub['tag']==tag
        assert len(ctrl['rows'])==len(sub['rows'])==len(sets['base'])
        with np.load(PUB/'guarded'/(tag+'.features.npz'),allow_pickle=False) as z:
            assert z['model'].item()==summary['guarded']['model'] and z['source'].item()==e['sha']
            assert z['frame'].tolist()==[r['frame'] for r in sets['base']]
            a=z['alpha'].astype('f4')
            b=z['support'].astype('f4')
            assert a.min()>=0 and a.max()<=1. and not b[0].any()
            observed=z['observed'].astype('f4')
            diff=z['innovation'].astype('f4')
            assert observed.shape==diff.shape==(len(sets['base']),21,32,32)
            assert np.isfinite(diff).all() and np.isfinite(observed).all()
            assert np.array_equal(diff[0],observed[0])
            assert not (observed.transpose(0,2,3,1)[a==0]).any()
        raw=(Path(e['folder'])/'samples.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==e['sha']
        sensors=[json.loads(line) for line in raw.splitlines()]
        sensor_motion(sensors)
        trajectory(sensors,sets['guarded'],trajectory_stats,windows,tag)
        prev=None
        local={arm:Counter() for arm in (*ARMS,'without_read','past_off',*SOURCES,*MAP_RUNS)}
        assert len(sets['base'])==e['end']-e['begin']
        for idx,rows in enumerate(zip(*sets.values(),strict=True)):
            frames+=1
            data=dict(zip(ARMS,rows))
            frame=int(table('dev','frame')[e['begin']+idx])
            assert all(r['frame']==frame and r['index']==idx and r['time']==rows[0]['time'] for r in rows)
            row=data['guarded']
            check_motion(row,pose)
            assert ctrl['rows'][idx]['frame']==sub['rows'][idx]['frame']==frame
            assert row['alignment']==ctrl['rows'][idx]['readings']
            directions=np.array(row['yaw'])
            flags=np.array(row['active'])
            assert directions.shape==flags.shape==(3,4)
            assert np.isfinite(directions).all() and np.isin(flags,[0,1]).all()
            assert (np.abs(directions-NOMINAL-BIAS[[0,1,1]])*(1-flags)).max()<.0002
            yaw+=np.abs((directions-NOMINAL+180)%360-180)
            active+=flags
            assert set(row['final_yaw'])==set(SOURCES)
            for name in SOURCES:
                trial=0 if name=='clean' else 1
                source=sub['rows'][idx] if name=='submap' else ctrl['rows'][idx]
                change=0 if name=='drifted' else np.array([c['delta'] for c in source['readings'][trial]])
                inputs[name]+=np.abs(BIAS[trial]+change)
                final[name]+=np.abs((np.array(row['final_yaw'][name])-NOMINAL+180)%360-180)
            mass=np.frombuffer(base64.b64decode(row['mass'],validate=True),'u1').reshape(4,1024)
            weights=np.frombuffer(base64.b64decode(row['writing'],validate=True),'u1').reshape(4,1024)
            trace=np.frombuffer(base64.b64decode(row['trace'],validate=True),'u1').reshape(4,1024,11)
            assert weights.sum(0).max()<=257 and np.abs(trace[:,:,:9].astype('i2').sum(2)-mass).max()<=5
            assert idx or not (mass.any() or flags.any())
            g,h=row['fused'],row['without_read']
            assert g['ids']==h['ids'] and [v[:2] for v in g['edges']]==[v[:2] for v in h['edges']]
            if g['p']:
                delta=np.asarray(g['p'])-h['p']
                assert not delta[:,[0,-1]].any()
                delta=np.linalg.norm(delta,axis=-1)
                max_shift=max(max_shift,float(delta.max()))
                displaced+=int((delta>0).sum())
            for pair in matched(data['context']['without_read'])-matched(data['context']['fused']):
                key=(tag,idx,pair)
                losses[key]=pair in matched(g)
                rescued[key]=pair in matched(h)
            for pair in matched(data['context']['fused'])-matched(data['context']['without_read']):
                maintained[(tag,idx,pair)]=pair in matched(g)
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
                for k in ('direct','fused','projected','before','geometry','links','without_read','fixed_write',*SOURCES,*MAP_RUNS):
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
                        local['past_off' if arm=='context' else 'without_read'].update(values)
                    if k in (*SOURCES,*MAP_RUNS):
                        local[k].update(values)
                    if k=='fused':
                        local[arm].update(values)
                        missed[arm].update(why(valid-good,g))
            row=data['guarded']
            g,h=row['fused'],row['without_read']
            pairs={k:(data[k]['fused'],g) for k in REFERENCES[:3]}
            pairs.update(without_read=(h,g),past_off=(data['context']['without_read'],g),
                         align_reference_rig=(g,row['submap']),align_drifted=(row['drifted'],row['submap']),
                         align_aligned=(row['aligned'],row['submap']),map_guarded=(g,row['slam']),
                         map_slip=(row['slip'],row['relocated']))
            for arm,(old_graph,new) in pairs.items():
                win=matched(new)-matched(old_graph)
                lost=matched(old_graph)-matched(new)
                audit[arm+'Gained'].update(why(win,old_graph))
                audit[arm+'Lost'].update(why(lost,new))
                distances[arm].update(endpoint_distance(lost,new,ref))
                for k in ('half','true_edges','tp'):
                    d=new['counts'][k]-old_graph['counts'][k]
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
        r=summary['guarded']['summary']['fused']
        ctrl=(summary[arm]['summary']['fused'] if arm in ARMS else
              summary['context' if arm=='past_off' else 'guarded']['summary']['without_read'])
        for k in ('true_edges','tp','half'):
            assert changes[arm+'_'+k]['net']==r[k]-ctrl[k]
        assert sum(audit[arm+'Gained'].values())-sum(audit[arm+'Lost'].values())==delta
    for arm in ARMS:
        m=summary[arm]['summary']['fused']
        assert sum(missed[arm].values())+m['true_edges']==m['target_edges']
    assert len(losses)==len(manifest_lost)==90 and set(losses)==set(manifest_lost)
    assert len(maintained)==51 and max_shift<14
    for i,key in enumerate(CASES):
        m=calibration['guarded'][key]
        assert m['n']==4*frames and m['active']==int(active[i].sum())
        assert abs(m['yaw_deg']-yaw[i].mean()/frames)<.0002
    projection={k:dict(input=float(inputs[k].mean()/frames),final=float(final[k].mean()/frames),
                       cameras=(final[k]/frames).tolist()) for k in SOURCES}
    ci={k:confidence('guarded',k,byclip) for k in REFERENCES[:4]}
    for k,u,v in (('子图减持续偏差','submap','drifted'),('子图减单帧','submap','aligned'),
                  ('特征配准减里程计','slam','guarded'),('偏差下特征配准减里程计','relocated','slip')):
        ci[k]=confidence(u,v,byclip)
    result=dict(endpoint_distance=distances,continuity=continuity,missed=missed,
                calibration=calibration,projection=projection,motion=pose,drift=trajectory_stats,
                windows={k:sorted(v,reverse=True)[:100] for k,v in windows.items()},
                recovered=[losses[k] for k in manifest_lost],without=[rescued[k] for k in manifest_lost],
                retained=sum(maintained.values()),moved=displaced,max_cm=max_shift,
                step=TARGET,created=time.time(),frames=frames,clips=byclip,origin=spec,checkpoint=checkpoints[0],
                summary={arm:summary[arm]['summary'] for arm in ARMS},changes=changes,causes=audit,
                sha={arm:summary[arm]['model'] for arm in ARMS},ci=ci,
                cases={k:sorted(v,reverse=True)[:50] for k,v in best.items()})
    atomic_json(PUB/'paired-summary.json',result)
    print('verified',frames,sum(losses.values()),sum(maintained.values()),flush=True)


if __name__=='__main__':
    compare()
