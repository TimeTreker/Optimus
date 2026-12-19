"""Paired, frozen evaluation of the complete model and its pre/post-adapter features."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import metis_reconstruction as reconstruction
from metis_inference import load_checkpoint
from metis_joint_data import Sensors, Clip, splits, table
from score_metis_v2 import report
from town15_fit_cache import atomic_json
from train_metis_joint import compact, graph_stats

RUN = Path('/joint')
OUT = Path('/trial')
REF = Path('/probe')
WEB = Path('/publish')
OLD = Path('/fixed')
STAGES = ('bank', 'head')


def read(path):
    return json.loads(path.read_bytes())


def source():
    base = read(REF/'dataset.json')
    rows = [r for r in base['records'] if r['split'] in ('train', 'dev')]
    assert Counter(r['split'] for r in rows)=={'train':40,'dev':8}
    assert len({r['sha'] for r in rows})==48
    return rows


def get_truth(entry, frame, index):
    k = entry['begin'] + index
    assert int(table('dev','frame')[k]) == frame
    n = int(table('dev','lane_count')[k])
    y = table('dev','lane_geometry')[k,:n,0].astype('f4')
    return (y,*table('dev','lane_links')[k,:,:n,:n])


def score_frame(net, out, entry, row, i):
    truth = get_truth(entry,row['frame'],row['index'])
    result = dict(row)
    for name in ('direct','fused'):
        graph = net.scene.traffic.graph.decode(out[name]['traffic']['lanes'],i)
        result[name] = dict(compact(graph),counts=dict(graph_stats(graph,truth)))
    pos = truth[2]
    result['truth'] = dict(lanes=[dict(id=j,p=p.astype('f8').round(3).tolist()) for j,p in enumerate(truth[0])],
                           edges=np.column_stack(np.where(pos)).tolist())
    return result


def save_feature(tag, k, blocks):
    v = np.concatenate(blocks)
    assert np.isfinite(v).all()
    np.save(OUT/'cache'/(tag+'-'+k+'.npy'),v)


@torch.inference_mode()
def extract_group(task):
    part, records, sha = task
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    net,step = load_checkpoint(RUN/('latest.pt' if sys.argv[1]=='detailpilot' else 'paired.pt'))
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    entries = {e['tag']:e for values in splits() for e in values}
    sensor = Sensors()
    for done,r in enumerate(records):
        tag = r['tag']
        info = OUT/'cache'/(tag+'.json')
        if info.exists():
            assert read(info)['model']==sha
            continue
        e = entries[tag]
        assert r['sha']==e['sha'] and (r['split']=='dev')==(e['name']=='dev')
        clip = Clip(e,sensor,inputs_only=True)
        begin = r['start']
        last = begin+r['count']
        assert [t['frame'] for t in r['rows']]==[t['frame'] for t in clip.rows[begin:last]]
        memory = None
        values = {k:[] for k in ('bank','detail','temporal')}
        results = []
        for a in range(begin-4,last,8):
            b = min(last,a+8)
            x = clip.batch(a,b,'cpu')
            output = net(x,memory)
            memory = output['memory']
            first = max(begin,a)
            for k in values:
                values[k].append(output[k][first-a:].float().numpy().astype('f2'))
            if r['split']=='dev':
                for j in range(first,b):
                    row = score_frame(net,output,e,r['rows'][j-begin],j-a)
                    if output['weights'] is not None:
                        weights = output['weights'][j-a].float()
                        row['gate'] = [float(w.mean()) for w in (weights[:12],weights[12:])]
                        row['sigma'] = float(weights.std())
                    results.append(row)
        for key, blocks in values.items():
            save_feature(tag,key,blocks)
        atomic_json(info,dict(tag=tag,step=step,model=sha,rows=results))
        atomic_json(OUT/('worker-'+str(part)+'.json'),dict(done=done+1,tag=tag))
        print('features',part,done+1,tag,len(results),flush=True)


def extract():
    records = sorted(source(),key=lambda r:r['split'])
    step = read(RUN/'experiment.json')['end']
    sha = reconstruction.checksum(RUN/'paired.pt')
    (OUT/'cache').mkdir(exist_ok=True)
    (OUT/'outputs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract_group,[(i,records[i::3],sha) for i in range(3)]))
    for r in records:
        assert read(OUT/'cache'/(r['tag']+'.json'))['step']==step
        r['referenceStep'] = r['step']
        r['step'] = step
    atomic_json(OUT/'dataset.json',dict(step=step,sha=sha,records=records))


def feature(r,stage):
    def load(k):
        return torch.from_numpy(np.load(OUT/'cache'/(r['tag']+'-'+k+'.npy'))).float()
    base = F.interpolate(load('temporal'),size=64,mode='bilinear',align_corners=False)
    fine = load('detail' if stage=='head' else 'bank')
    if stage=='bank' and fine.shape[1]==24:
        # Identical probe parameters. No extra information in the fixed model's empty channels.
        fine = torch.cat([F.pad(v,(0,0,0,0,0,44)) for v in fine.chunk(2,1)],1)
    z = torch.cat((fine,base),1)
    assert z.shape==(r['count'],72 if stage=='head' else 160,64,64)
    return z


def fit(stage):
    return reconstruction.fit_one(stage,root=OUT,reader=feature)


def check():
    torch.set_num_threads(4)
    dataset = read(OUT/'dataset.json')
    for stage in STAGES:
        ckpt = torch.load(OUT/(stage+'.pt'),map_location='cpu',weights_only=True)
        assert ckpt['step']==dataset['step'] and ckpt['sha']==dataset['sha']
        d = reconstruction.Decoder(ckpt['channels'])
        d.load_state_dict(ckpt['net'])
        d.eval()
        r = next(v for v in dataset['records'] if v['split']=='dev')
        with torch.no_grad():
            z = feature(r,stage)
            z = ((z-ckpt['mean'][None,:,None,None])/ckpt['std'][None,:,None,None]).clamp(-7,7)
            pred = d(z).clamp(0,1).permute(0,2,3,1).mul(255).round().numpy()
            assert np.max(abs(pred-np.load(OUT/'outputs'/(r['tag']+'-'+stage+'.npy'))))<=1


def execute():
    extract()
    with ProcessPoolExecutor(max_workers=2) as pool:
        logs = list(pool.map(fit,STAGES))
    check()
    atomic_json(OUT/'fit.json',logs)



def validate_pair():
    control, gated = [read(k/'experiment.json') for k in (OLD, RUN)]
    arm = gated.pop('arm')
    assert control.pop('arm')=='fixed' and arm in ('gated','protected') and control==gated
    processed = sum(b-a for _,a,b in gated['windows'])
    for k in (OLD, RUN):
        snapshot = torch.load(k/'paired.pt',map_location='meta',weights_only=True)
        s = snapshot['state']
        assert s['steps']==gated['end'] and s['frames']==gated['startFrames']+processed
    return dict(gated,arm=arm,processed=processed)


def short_report(cnt):
    info = report(cnt)
    return {k:info[k] for k in ('frames','f1','half','pred','tp','target_lanes','true_edges','target_edges',
                                 'successor_recall','edges','repeated','fp_known')}


def feature_scores(rgb,preds,mask,band):
    return np.stack([[reconstruction.metrics(rgb,im,mask,band,t) for t in (12,4,8)] for im in preds])


def publish():
    cv2.setNumThreads(1)
    spec = validate_pair()
    locations = [OLD/'detail-v1', OUT]
    traces = [read(k/'fit.json') for k in locations]
    sizes = [[(t['stage'],t['params']) for t in arm] for arm in traces]
    assert sizes[0]==sizes[1]==[('bank',59608),('head',53976)]
    manifests = [read(k/'dataset.json') for k in locations]
    assert all(v['step']==spec['end'] for v in manifests)
    assert manifests[0]['records']==manifests[1]['records']
    sums = np.zeros((4,3,10))
    scores = {name:[Counter(),Counter()] for name in ('direct','fused')}
    data = []
    byclip = []
    marked = 0
    for r in manifests[0]['records']:
        if r['split']!='dev':
            continue
        tag = r['tag']
        folder = WEB/'frames'/tag
        folder.mkdir(exist_ok=True,parents=True)
        arms = [read(k/'cache'/(tag+'.json')) for k in locations]
        assert all(v['model']==m['sha'] for v,m in zip(arms,manifests,strict=True))
        ref = np.load(REF/'cache'/(tag+'-target.npy'))
        band = reconstruction.lane_region(r)
        images = [np.load(k/'outputs'/(tag+'-'+stage+'.npy')) for stage in STAGES for k in locations]
        c = [Counter(),Counter()]
        subtotal = np.zeros_like(sums)
        for i,(a,b,target,neighborhood) in enumerate(zip(arms[0]['rows'],arms[1]['rows'],ref,band,strict=True)):
            assert a['truth']==b['truth'] and a['frame']==b['frame']==r['rows'][i]['frame']
            assert a['index']==b['index']==r['start']+i and a['time']==b['time']
            row = dict(tag=tag,frame=a['frame'],index=a['index'],time=a['time'],truth=a['truth'],
                       gate=b['gate'],sigma=b['sigma'])
            for name,counts in scores.items():
                row[name]=[a[name],b[name]]
                for j,g in enumerate(row[name]):
                    counts[j].update(g['counts'])
                    if name=='fused':
                        c[j].update(g['counts'])
            mask = target[:,:,3]>0
            rgb = target[:,:,:3]
            preds = [img[i] for img in images]
            vals = feature_scores(rgb,preds,mask,neighborhood)
            marked += int(vals[0,0,2]>0)
            subtotal += vals
            row['metrics'] = [reconstruction.summarize(v[0]) for v in vals]
            row['coverage'] = round(100*mask.mean(),1)
            # One synchronized PNG for reference + the two model pairs, heading up.
            strip = np.concatenate([rgb,*preds],1)[::-1].copy()
            valid = np.tile(mask[::-1],(1,5))
            strip[~valid] = 0
            rgba = np.dstack([strip,valid.astype('u1')*255])
            img = folder/(str(a['index'])+'.png')
            assert cv2.imwrite(str(img),rgba[:,:,[2,1,0,3]],[cv2.IMWRITE_PNG_COMPRESSION,2])
            if not i:
                assert np.array_equal(cv2.imread(str(img),-1)[:,:,[2,1,0,3]],rgba)
            data.append(row)
        sums += subtotal
        byclip.append(dict(tag=tag,fused=[short_report(t) for t in c],
                           metrics=[reconstruction.summarize(v[0]) for v in subtotal]))
        print('published',tag,len(data),flush=True)
    assert len(data)==192 and marked==168
    summary = {name:[short_report(v) for v in counters] for name,counters in scores.items()}
    metrics = [[reconstruction.summarize(t) for t in rows] for rows in sums]
    web = dict(spec=spec,created=time.time(),models=[m['sha'] for m in manifests],probes=traces,
               metrics=metrics,summary=summary,clips=byclip,marked=marked,rows=data)
    atomic_json(WEB/'comparison.json',web)
    print(summary,metrics,flush=True)



def compare_forks():
    """Publish compact, verified three-way stats on the protected model's review site."""
    first = read(Path('/first.json'))
    second = read(WEB/'comparison.json')
    s1,s2 = first['spec'].copy(),second['spec'].copy()
    assert s1.pop('arm')=='gated' and s2.pop('arm')=='protected' and s1==s2
    assert first['models'][0]==second['models'][0] and len(second['rows'])==192
    for a,b in zip(first['rows'],second['rows'],strict=True):
        assert all(a[k]==b[k] for k in ('tag','frame','index','time','truth','coverage'))
        assert all(a[k][0]==b[k][0] for k in ('direct','fused'))
        assert a['metrics'][::2]==b['metrics'][::2]
    variants = {}
    for key,src,i in [('fixed',first,0),('gated',first,1),('protected',second,1)]:
        vals = {name:src['summary'][name][i] for name in ('direct','fused')}
        vals['bank'] = src['metrics'][i][0]
        vals['head'] = src['metrics'][i+2][0]
        for field in ('half','true_edges'):
            delta = [r['fused'][i]['counts'][field]-r['fused'][0]['counts'][field] for r in src['rows']]
            vals[field] = dict(up=sum(v>0 for v in delta),down=sum(v<0 for v in delta),
                               plus=sum(max(0,v) for v in delta),minus=sum(max(0,-v) for v in delta))
        variants[key] = vals
        print(key,vals['half'],vals['true_edges'])
    atomic_json(WEB/'full.json',dict(spec=second['spec'],models=second['models'],variants=variants))


def pilot():
    r = next(v for v in source() if v['tag']=='dev-308')
    r.update(count=4,rows=r['rows'][:4])
    (OUT/'cache').mkdir(exist_ok=True)
    extract_group((0,[r],reconstruction.checksum(RUN/'latest.pt')))
    row = read(OUT/'cache'/'dev-308.json')['rows'][0]
    assert row['frame']==r['rows'][0]['frame'] and row['fused']['counts']['target_lanes']==len(row['truth']['lanes'])
    for k in STAGES:
        z = feature(r,k)
        assert torch.isfinite(z).all()
        print('verified',k,z.shape,row['fused']['counts'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='detailcompare':
        compare_forks()
    if sys.argv[1]=='detailpilot':
        pilot()
    if sys.argv[1]=='detailprobe':
        execute()
    if sys.argv[1]=='detailreport':
        publish()
