"""No-gradient, input-only paired replay. Original per-frame float scores are retained."""
from collections import Counter
from pathlib import Path
import base64
import gzip
import json
import sys
import time

import numpy as np
import torch

from acs_bev import ACS, inputs
from acs_points import WEB, ROOT, SOURCE, manifest
from bev_policy import relative_pose
from check_metis_query import digest, slots, confidence, matched, why
from metis_joint_data import Clip, Sensors
from score_metis_query import ref, pack
from score_metis_v2 import associations, report
from town15_fit_cache import atomic_json

FROZEN = {'base':Path('/paired'),'protected':Path('/paired'),'guarded':SOURCE/'viewer'}
NEW = ('e4','e6')


def archive(e, key):
    path = FROZEN[key]
    label = json.loads((path/(key+'.json')).read_bytes())
    with gzip.open(path/key/(e['tag']+'.json.gz'),'rt') as f:
        run = json.load(f)
    assert run['model']==label['model'] and run['sha']==e['sha'] and run['step']==55040
    return run['rows']


def write_pack(path, obj):
    with gzip.open(path.with_suffix('.part'),'wt',compresslevel=1) as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'))
    path.with_suffix('.part').replace(path)


def load_models(spec,preview):
    nets,ident = {},{}
    if preview:
        ckpt = torch.load(ROOT/'preview.pt',map_location='cpu',weights_only=True)
        step = ckpt['step']
    else:
        step = spec['end']
    for key in NEW:
        net = ACS(key=='e6')
        if preview:
            net.load_state_dict(ckpt['models'][key])
        else:
            path = ROOT/(key+'.pt')
            values = torch.load(path,map_location='cpu',weights_only=True)
            meta = values['state']
            assert meta['steps']==step and meta['arm']==key and meta['source']==spec['sha']
            ident[key] = digest(path)
            net.load_state_dict(values['model'])
        nets[key] = net.requires_grad_(False).eval()
    return step,nets,ident


@torch.inference_mode()
def sequence(e,nets,sensors,limit=None):
    clip = Clip(e,sensors,inputs_only=True)
    assert not hasattr(clip,'labels')
    memory = {k:None for k in nets}
    frozen = {} if limit else {k:archive(e,k) for k in FROZEN}
    keys = [*frozen,*nets]
    totals = {k:Counter() for k in keys}
    previous = None
    rows = []
    n = min(clip.size,limit or clip.size)
    for a in range(0,n,8):
        b = min(a+8,n)
        x = inputs(clip.batch(a,b,'cpu'),clip,a,b)
        # Neither lane truth nor privileged teacher tensors exist in these calls.
        outputs = {}
        for key,net in nets.items():
            out = net(x,memory[key])
            assert torch.isfinite(out['memory']).all()
            memory[key] = out['memory']
            for field in ('center','edges','presence'):
                assert torch.isfinite(out['fused']['traffic']['lanes'][field]).all()
            outputs[key] = out
        for i,j in enumerate(range(a,b)):
            frame = clip.rows[j]['frame']
            truth = ref(e,j,frame)
            y = truth[0]
            graphs = {}
            for key,stream in frozen.items():
                assert stream[j]['frame']==frame and stream[j]['time']==clip.rows[j]['sim_time_s']
                graphs[key] = stream[j]['fused']
            for key,out in outputs.items():
                dec = nets[key].scene.traffic.graph
                graphs[key] = pack(dec.decode(out['fused']['traffic']['lanes'],i),truth)
            now = {k:slots(g,len(y)) for k,g in graphs.items()}
            if previous is not None:
                u,v = associations(previous[0],y,relative_pose(clip.rows[j-1],clip.rows[j]),.5)
            for key,g in graphs.items():
                counts = Counter(g['counts'])
                assert counts['target_lanes']==len(y) and counts['target_edges']==int(truth[2].sum())
                if previous is not None:
                    p,q = previous[1][key][u],now[key][v]
                    both = (p>=0)&(q>=0)
                    counts.update(possible=len(u),both=int(both.sum()),stable=int((both&(p==q)).sum()))
                totals[key].update(counts)
            previous = (y,now)
            has = outputs['e6']['sources']['observed'][i].to(torch.uint8).numpy()
            assert torch.equal(outputs['e6']['sources']['observed'][i],outputs['e4']['sources']['observed'][i])
            grid = (has*np.array([1,2,4,8,16],dtype='u1')[:,None,None]).sum(0,dtype='u1')
            rows.append(dict(frame=frame,graphs=graphs,truth=np.rint(y*100).astype('i4').tolist(),
                             sources=base64.b64encode(grid.tobytes()).decode('ascii')))
        if not limit:
            atomic_json(WEB/'partial.json',dict(tag=e['tag'],n=b,at=time.time()))
    return rows,totals


def aggregate(done, ident):
    metrics = {k:Counter() for k in (*FROZEN,*NEW)}
    reasons = Counter()
    for item in done:
        for k,counts in item['totals'].items():
            metrics[k].update(counts)
        reasons.update(item['reasons'])
    n = metrics['e6']['frames']
    complete = len(done)==43
    if complete:
        assert n==9598 and len({row['tag'] for row in done})==43
        for k in FROZEN:
            frozen = json.loads((FROZEN[k]/(k+'.json')).read_bytes())['summary']['fused']
            assert all(metrics[k][m]==frozen[m] for m in ('tp','half','true_edges','target_edges','fp_known'))
    summary = {k:report(v) for k,v in metrics.items()}
    ci = ({a+'-'+b:confidence(a,b,[item['totals'] for item in done])
           for a,b in [('e6','e4'),('e6','base'),('e4','base'),('e6','protected'),('e4','protected')]}
          if complete else {})
    atomic_json(WEB/'scores.json',dict(step=55040,frames=n,complete=complete,model=ident,
                clips=[item['tag'] for item in done],summary=summary,ci=ci,reasons=reasons))


def evaluate(device):
    assert device=='cpu'
    torch.set_num_threads(4)
    spec,_,dev = manifest()
    step,nets,ident = load_models(spec,False)
    sensors = Sensors()
    directory = WEB/'results'
    directory.mkdir(exist_ok=True)
    done = []
    for e in sorted(dev,key=lambda x:(x['tag']!='dev-308',x['tag'])):
        tag = e['tag']
        path = directory/(tag+'.json.gz')
        info = directory/(tag+'.json')
        if path.exists() and info.exists():
            item = json.loads(info.read_bytes())
            assert item['hash']==ident and item['sha']==e['sha']
        else:
            rows,totals = sequence(e,nets,sensors)
            reasons = Counter()
            for row in rows:
                old,new = [row['graphs'][k] for k in NEW]
                lost = matched(old)-matched(new)
                reasons.update(gained=len(matched(new)-matched(old)),lost=len(lost))
                reasons.update(why(lost,new))
            item = dict(tag=tag,sha=e['sha'],hash=ident,totals=totals,reasons=reasons)
            write_pack(path,dict(tag=tag,step=step,rows=rows))
            atomic_json(info,item)
        done.append(item)
        aggregate(done,ident)
        print('scored',tag,len(done),flush=True)


def preview():
    torch.set_num_threads(3)
    spec,_,dev = manifest()
    e = next(item for item in dev if item['tag']=='dev-308')
    step,nets,_ = load_models(spec,True)
    rows,totals = sequence(e,nets,Sensors(),32)
    write_pack(WEB/'preview.json.gz',dict(tag=e['tag'],step=step,rows=rows))
    info = dict(tag=e['tag'],step=step,frames=len(rows),summary={k:report(v) for k,v in totals.items()})
    atomic_json(WEB/'preview.json',info)
    print(step,totals,flush=True)


if __name__=='__main__':
    preview()
