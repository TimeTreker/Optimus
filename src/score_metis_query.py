"""Complete same-step Town15 scoring. Sequential per recording, restartable by recording."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import base64
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from bev_policy import relative_pose
from metis_inference import load_checkpoint
from metis_joint_data import Sensors, Clip, splits, table
from refit_topology_v11 import align
from score_metis_v2 import measure, report
from train_metis_joint import graph_stats
from town15_fit_cache import atomic_json

ROOT=Path('/joint')
PUB=ROOT/'viewer'
ARMS=('base','protected','query')
TARGET=55040


def ref(e,idx,frame):
    j=e['begin']+idx
    assert table('dev','frame')[j]==frame
    n=int(table('dev','lane_count')[j])
    return (table('dev','lane_geometry')[j,:n,0].astype('f4'),*table('dev','lane_links')[j,:,:n,:n])


def pack(graph,truth):
    lanes=graph['lanes']
    p=np.asarray([v['center'] for v in lanes],dtype='f4').reshape(-1,12,2)
    ids=np.array([v['id'] for v in lanes],dtype='i8')
    index={n:i for i,n in enumerate(ids)}
    edges=[[index[k['from']],index[k['to']]] for k in graph['successors']]
    adj=np.zeros((len(ids),len(ids)),bool)
    for a,b in edges:
        adj[a,b]=True
    cnt,_=measure(p,adj,ids,*truth)
    y,known,pos=truth
    dist=np.linalg.norm(p[:,None]-y[None],axis=-1).mean(-1)
    a,b=linear_sum_assignment(dist)
    match=np.full(len(p),-1,'i8')
    ok=dist[a,b]<=1.
    match[a[ok]]=b[ok]
    links=[]
    for i,j in edges:
        u,v=match[i],match[j]
        code=0
        if min(u,v)>=0:
            code=1 if pos[u,v] else -1 if known[u,v] else 0
        links.append([i,j,code])
    assert sum(k[2]==1 for k in links)==cnt['true_edges']
    return dict(p=np.rint(100*p).astype('i4').tolist(),ids=ids.tolist(),edges=links,m=match.tolist(),
                counts=dict(cnt))


def init_model(path,sha,arm,threads):
    global net, sensor, signature, label
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    net,step=load_checkpoint(path)
    assert step==TARGET and not net.training and not any(v.requires_grad for v in net.parameters())
    assert (net.detail_fusion is None)==(arm=='base')
    assert (getattr(net,'query_refine',None) is not None)==(arm in ('query','camera','context','guarded'))
    if arm in ('camera','context','guarded'):
        assert net.camera_map is not None and net.scene.encoder.camera_lift.keep_view_context==(arm in ('context','guarded'))
    sensor=Sensors()
    signature=sha
    label=arm


def without_map_read(model,x,out):
    # Disable only the new camera-to-map readout, keeping ordinary temporal and map fusion.
    from metis_sensors import graph_logits
    m=out['camera']
    if 'before_read' in m:
        return m['before_read']
    layers=torch.stack((m['current'],out['history'],x['sd']),1)
    features=model.map(m['prior_shared'],layers)
    raw=graph_logits(model.scene,features,out['detail'])
    return model.query_refine(raw,m['sensor'],out['bank'])


def process_clip(e):
    start=time.monotonic()
    tag=e['tag']
    directory=PUB/label
    path=directory/(tag+'.json.gz')
    summary=directory/(tag+'.json')
    if summary.is_file() and path.is_file():
        entry=json.loads(summary.read_bytes())
        assert entry['model']==signature and entry['sha']==e['sha']
        return entry
    clip=Clip(e,sensor,inputs_only=True)
    assert not hasattr(clip,'labels')
    memory=None
    saved=[]
    rows=[]
    totals={name:Counter() for name in ('direct','fused','projected')}
    dec=net.scene.traffic.graph
    cameras=label in ('camera','context','guarded')
    if cameras:
        from score_camera_calibration import legacy_capture,simulated,new_diagnostics,patch_trace
        rigs=simulated(net)
        captured,hook=legacy_capture(net)
        cal={}
        if label=='guarded':
            from guarded_probes import AlignmentProbe,SOURCES,MAP_RUNS
            added=[]
            from unittest.mock import patch
            probe=AlignmentProbe(clip)
            totals.update({k:Counter() for k in (*SOURCES,*MAP_RUNS,'fixed_write')})
        totals['without_read']=Counter()
    with torch.inference_mode():
        for a in range(0,clip.size,8):
            b=min(clip.size,a+8)
            x=clip.batch(a,b,'cpu')
            if label=='guarded':
                # All variants have identical image bytes; cache only the image backbone.
                enc=net.scene.encoder
                cached=enc.encode_camera_images(x['rgb'].flatten(0,1).float()/255)
                with patch.object(enc,'encode_camera_images',lambda images:cached):
                    out=net(x,memory)
            else:
                out=net(x,memory)
            memory=out['memory']
            if cameras:
                neutral=without_map_read(net,x,out)
                trace=patch_trace(net,out['camera'])
                actual,internal,heat=new_diagnostics(net,x,out,captured,rigs)
                for key,values in ((label,actual),(label+'_internal',internal)):
                    cal[key]=cal.get(key,0)+np.array(values['metrics'])
                if not a:
                    assert not heat[0].any() and not any(actual['active'][0][0])
            if label=='guarded':
                hook.remove()
                with patch.object(enc,'encode_camera_images',lambda images:cached):
                    variants,online,mapping,measurements=probe.branches(net,x,out,a,b)
                    added.append(measurements)
                captured,hook=legacy_capture(net)
                writing=torch.round(out['camera']['writes'][:,:,0].clamp(0,1)*255).byte().numpy()
                assert not (out['camera']['writes'].sum(1)>1.0001).any()
                difference=out['fused']['traffic']['lanes']['center']-neutral['center']
                assert not difference[:,:,[0,-1]].any() and difference.norm(dim=-1).max()<=.12001
            for i,j in enumerate(range(a,b)):
                info=clip.rows[j]
                frame=info['frame']
                stamp=info['sim_time_s']
                truth=ref(e,j,frame)
                row=dict(index=j,frame=frame,time=stamp)
                if label=='base':
                    row['truth']=dict(p=np.rint(truth[0]*100).astype('i4').tolist(),
                                      edges=np.column_stack(np.where(truth[2])).tolist())
                for key in ('direct','fused'):
                    graph=dec.decode(out[key]['traffic']['lanes'],i)
                    row[key]=pack(graph,truth)
                    totals[key].update(row[key]['counts'])
                if cameras:
                    row['without_read']=pack(dec.decode(neutral,i),truth)
                    totals['without_read'].update(row['without_read']['counts'])
                    row['yaw']=actual['yaw'][i]
                    row['active']=actual['active'][i]
                    row['trace']=base64.b64encode(trace[i].tobytes()).decode('ascii')
                    row['mass']=base64.b64encode(heat[i].tobytes()).decode('ascii')
                if label=='guarded':
                    assert row['without_read']['ids']==row['fused']['ids']
                    row['writing']=base64.b64encode(writing[i].tobytes()).decode('ascii')
                    row['feature']={k:v[i] for k,v in mapping.items()}
                    row['alignment']=probe.trace[j]['readings']
                    row['final_yaw']={k:value[i] for k,value in online.items()}
                    for k,prediction in variants.items():
                        graph_variant=dec.decode(prediction,i)
                        if k=='fixed_write':
                            cnt=graph_stats(graph_variant,truth)
                            row[k]=dict(cnt)
                        else:
                            row[k]=pack(graph_variant,truth)
                            cnt=row[k]['counts']
                        totals[k].update(cnt)
                if label=='query':
                    # Last readout only. Upstream features and recurrent history remain unchanged.
                    pred=out['fused']['traffic']['lanes']
                    raw=dict(pred,center=pred['proposal'],edges=pred['prior_scores'],
                             left=pred['proposal_left'],right=pred['proposal_right'])
                    for kind,inputs in [('before',raw),('geometry',dict(pred,edges=pred['prior_scores'])),
                                        ('links',dict(pred,center=pred['proposal']))]:
                        probe=dec.decode(inputs,i)
                        counts=graph_stats(probe,truth)
                        totals.setdefault(kind,Counter()).update(counts)
                        if kind=='before':
                            row['before']=pack(probe,truth)
                            assert row['before']['ids']==row['fused']['ids']
                            for side in ('left','right'):
                                poly=np.asarray([v[side] for v in probe['lanes']])
                                row['before'][side]=np.rint(100*poly).astype('i4').tolist()
                        else:
                            row[kind]=counts
                saved.append((stamp,j,graph))
                while saved and stamp-saved[0][0]>=.975:
                    t,old,g=saved.pop(0)
                    if stamp-t<=1.025:
                        motion=relative_pose(clip.rows[old],info)
                        lanes=[dict(v,center=align(np.asarray(v['center']),motion)) for v in g['lanes']]
                        cnt=graph_stats(dict(g,lanes=lanes),truth)
                        totals['projected'].update(cnt)
                        row['projected']=dict(cnt)
                rows.append(row)
            if a%32==0:
                atomic_json(directory/(tag+'.partial.json'),dict(n=b,at=time.time()))
    assert len(rows)==clip.size and totals['fused']['frames']==clip.size
    item=dict(tag=tag,sha=e['sha'],n=len(rows),model=signature,step=TARGET,
              seconds=round(time.monotonic()-start,3),counts=totals)
    if cameras:
        hook.remove()
        item['metrics']={k:v.tolist() for k,v in cal.items()}
    if label=='guarded':
        values=np.concatenate(added)
        assert values.shape==(clip.size,44,32,32) and np.isfinite(values).all()
        frames=directory/(tag+'.features.npz')
        with frames.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,observed=values[:,:21],innovation=values[:,21:42],
                                alpha=values[:,42],support=values[:,43],
                                frame=[r['frame'] for r in rows],model=signature,source=e['sha'])
        frames.with_suffix('.part').replace(frames)
    tmp=path.with_suffix('.part')
    with gzip.open(tmp,'wt',compresslevel=1) as f:
        json.dump(dict(rows=rows,tag=tag,sha=e['sha'],model=signature,step=TARGET),f,separators=(',',':'))
    tmp.replace(path)
    atomic_json(summary,item)
    return item


def wait_for_checkpoint(arm,path):
    # The control trainer atomically replaces latest.pt. Always read from one inode.
    if arm=='protected':
        src=Path('/control/latest.pt')
        last=None
        while not path.exists():
            current=src.stat().st_ino,src.stat().st_mtime_ns
            if current!=last:
                checkpoint=torch.load(src,map_location='cpu',weights_only=True)
                s=checkpoint['state']
                print('control snapshot',s['steps'],flush=True)
                assert s['arm']==arm and s['steps']<=TARGET
                if s['steps']==TARGET:
                    assert s['frames']==433862
                    tmp=path.with_suffix('.part')
                    torch.save(dict(model=checkpoint['model'],state=s),tmp)
                    tmp.replace(path)
                del checkpoint
                last=current
            if not path.exists():
                time.sleep(15)
    elif arm in ('query','camera','context','guarded'):
        print('waiting for immutable',path,flush=True)
        while not path.exists():
            time.sleep(15)


def score(arm,workers,threads):
    assert arm in (*ARMS,'camera','context','guarded')
    path=(Path('/isolated') if arm=='camera' else ROOT)/(arm+'.pt')
    wait_for_checkpoint(arm,path)
    with path.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    state=torch.load(path,map_location='meta',weights_only=True)['state']
    assert (state['steps'],state['frames'],state['epoch'])==(TARGET,433862,1)
    entries=splits()[1]
    assert len({e['sha'] for e in entries})==len(entries)
    directory=PUB/arm
    directory.mkdir(exist_ok=True)
    entries.sort(key=lambda e:(e['tag'] not in ('dev-308','dev-1240','dev-1051'),e['tag']))
    print(arm,len(entries),state['steps'],sha,flush=True)
    started=time.time()
    def update(done):
        totals={name:Counter() for name in ('direct','fused','projected')}
        for item in done:
            for name,c in item['counts'].items():
                totals.setdefault(name,Counter()).update(c)
        count=sum(item['n'] for item in done)
        complete=len(done)==len(entries)
        if complete:
            assert count==9598 and len({r['tag'] for r in done})==len(entries)
        atomic_json(PUB/(arm+'.json'),dict(arm=arm,model=sha,step=TARGET,frames=count,complete=complete,
              clips=done,total=9598,started=started,time=time.time(),
              summary={k:report(v) for k,v in totals.items()}))
        print(arm,len(done),count,round(time.time()-started,2),flush=True)
    done=[]
    update(done)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(workers,initializer=init_model,initargs=(path,sha,arm,threads)) as pool:
        jobs={pool.submit(process_clip,e):e for e in entries}
        for job in as_completed(jobs):
            result=job.result()
            assert result['sha']==jobs[job]['sha']
            done.append(result)
            update(done)


if __name__=='__main__':
    score(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
