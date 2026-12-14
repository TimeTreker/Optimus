"""Static full-clip replay. Assets are same-directory scripts, usable over HTTP or file."""
import gzip,base64,json,time,sys
from pathlib import Path
import multiprocessing as mp
import numpy as np
import torch
from memory5k_inputs import WORK,ROOT,read,atomic_json,digest,CKPT,KINDS
import build_memory5k as builder
from local_map_memory import fuse_lanes
from train_fusion5k import RIG
from export_scene_samples import CameraOverlay, image_uri
from town15_element_targets import ELEMENTS

VIEW=Path('/viewer')
from sd5k import SD
from eval_sd5k import EXPORT
def compact(v):
    return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)

def write(path,body):
    temp=path.with_suffix('.part')
    temp.write_text(body)
    temp.replace(path)

def encoded(points,scale=100):
    return np.rint(np.asarray(points)*scale).astype('i4').tolist()

def layer(items,overlay):
    rows=[]
    for obj in items:
        paths=[] if obj['geometry']=='Point' else overlay.project(obj['points'],obj['geometry'])
        rows.append([KINDS.index(obj['kind']),encoded(obj['points']),obj.get('style',''),
                     [encoded(p,2) for p in paths],round(obj.get('score',1),3),
                     obj.get('source')=='history',obj.get('id'),round(obj.get('age',0),2),obj.get('support',0)])
    return rows

def graph(g,truth=False):
    if truth:
        array=np.stack([g[k].numpy() for k in ('center','left','right')],1)
        links=np.argwhere(g['edges'].numpy()).tolist()
    else:
        array=[[v['center'],v['left'],v['right']] for v in g['lanes']]
        ids={v['id']:i for i,v in enumerate(g['lanes'])}
        links=[[ids[e['from']],ids[e['to']]] for e in g['successors']]
    return [encoded(array),links]

def run_clip(c):
    with gzip.open(SD/f'pred-{c:02d}.gz','rt') as f:pred=json.load(f)
    with gzip.open(SD/f'map-{c:02d}.gz','rt') as f:roads=json.load(f)
    out=[];events=[];changes={'recovered':0,'regressed':0}
    for i,observed,g,prior,corrected,entries,n,x,p in builder.causal_frames(c):
        row=builder.data.rows[i]
        folder=Path(row['folder'])
        overlay=CameraOverlay.from_recording(row,RIG,folder)
        target,gt=builder.data.references(i)
        estimates=pred[i%100]
        groups=dict(truth=target,prior=prior.elements,updated=corrected.elements,**estimates['vectors'])
        assert sorted(estimates['vectors'])==sorted(EXPORT)
        traces={name:[[r['id'],encoded(r['points']),r['state'],round(r['trust'],2),r['support'],r['successors']]
                 for r in data] for name,data in roads[i%100].items()}
        marker=[]
        for k,what,pts in estimates['events']:
            if k!='stop_line':changes[what]+=1
            mark=[KINDS.index(k),what,encoded(pts)]
            if mark[:2] not in [e[:2] for e in marker]:
                center=np.mean(pts,axis=0)
                events.append([i,*mark[:2],bool(5<center[0]<20 and abs(center[1])<5)])
                marker.append(mark)
        rec=dict(roads=traces,frame=row['frame'],photo=image_uri((folder/row['files']['front']).read_bytes(),'jpeg'),
            vectors={name:layer(items,overlay) for name,items in groups.items()},
            graphs=dict(truth=graph(gt,True),base=graph(g),prior=graph(prior.graph()),updated=graph(corrected.graph()),
                        on=graph(fuse_lanes(g,prior)[0])),events=marker,
            drift=encoded(corrected.adjustment_m,1000),time=round(corrected.time_s,2))
        out.append(rec)
    assert len(out)==100
    encoded_data=base64.b64encode(gzip.compress(compact(out).encode(),compresslevel=2,mtime=0)).decode()
    filename=f'clip-{c:02d}.js'
    write(VIEW/filename,'window.loadMemoryClip('+str(c)+',"'+encoded_data+'");')
    return dict(c=c,route=row['route'],weather=row['weather'],events=events,file=filename,bytes=len(encoded_data),changes=changes)

def verify(clip):
    text=(VIEW/clip['file']).read_text()
    header='window.loadMemoryClip('+str(clip['c'])+',"'
    assert text.startswith(header) and text.endswith('");')
    records=json.loads(gzip.decompress(base64.b64decode(text[len(header):-3],validate=True)))
    assert len(records)==100
    assert not records[0]['vectors']['prior'] and not records[0]['graphs']['prior'][0]
    for i,rec in enumerate(records):
        assert rec['time']==round(i/10,2)
        assert rec['photo'].startswith('data:image/jpeg;base64,')
        assert base64.b64decode(rec['photo'].split(',',1)[1],validate=True)[:2]==b'\xff\xd8'
        assert 'both' in rec['roads'] and 'stale' in rec['roads']
        for key in EXPORT:assert key in rec['vectors']
        for roads in rec['roads'].values():
            ok={r[0] for r in roads if r[3]>0}
            assert all(set(r[-1])<=ok for r in roads)
        for paths,edges in rec['graphs'].values():
            assert all(0<=a<len(paths) and 0<=b<len(paths) for a,b in edges)
        for key in ('prior','updated'):
            ids=[v[6] for v in rec['vectors'][key]]
            assert len(ids)==len(set(ids))
            if key=='prior' and i:
                assert set(ids)<=set(v[6] for v in records[i-1]['vectors']['updated'])
    return len(records)


def main():
    torch.set_num_threads(1)
    report=read(SD/'report.json')
    assert digest(SD/'roads.pt')==report['training']['sha'] and digest(WORK/'feedback.pt')==report['history_sha']
    key=report['training']['sha']
    manifest=SD/'replay.json'
    if manifest.exists() and read(manifest)['key']==key and all((VIEW/f'clip-{i:02d}.js').exists() for i in range(50)):
        clips=read(manifest)['clips']
    else:
        clips=[];t=time.monotonic()
        with mp.get_context('fork').Pool(10,initializer=builder.start_worker) as pool:
            for v in pool.imap_unordered(run_clip,range(50)):
                clips.append(v)
                if len(clips)%5==0:print('clip',len(clips),round(time.monotonic()-t,2),flush=True)
        clips.sort(key=lambda v:v['c'])
        atomic_json(manifest,dict(key=key,clips=clips))
    with mp.get_context('fork').Pool(6) as pool:
        assert sum(pool.map(verify,clips))==5000
    obj=dict(clips=clips,report=report,classes=[ELEMENTS[k].zh for k in KINDS],kinds=KINDS)
    page=Path('sd5k.html').read_text()
    assert '/*DATA*/null' in page and len(clips)==50
    write(VIEW/'index.html',page.replace('/*DATA*/null',compact(obj).replace('</','<\\/')))
    print('frames',len(clips)*100,'events',sum(len(q['events']) for q in clips),'bytes',sum(q['bytes'] for q in clips))
if __name__=='__main__':main()
