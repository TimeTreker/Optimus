"""Development ranking with the original thresholds. Only split 2 is opened."""
from collections import Counter,defaultdict
from copy import deepcopy
import multiprocessing as mp
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_metis_head_b import (groups,base_scene,OUT,WEB,read,atomic_json,digest,data)
from metis_head_b import PointLaneHead,ExpandedHead
from score_metis_v2 import report,measure


def metric(c):
    v=report(c)
    v['half_recall']=v['half']/v['target_lanes']
    v['quality']=.30*v['f1']+.25*v['half_recall']+.35*v['successor_recall']+.10*v['edge_precision']
    return v


def accumulate(result,outputs,i):
    for k,(q,p,g) in outputs.items():
        for j,loc in enumerate(i):
            n=int(count[loc])
            y=geometry[loc,:n,0].astype('f4')
            known,positive=links[loc,:,:n,:n].astype(bool)
            take=p[j]>=.35
            line=q[j,take]
            adj=g[j][np.ix_(take,take)]
            np.fill_diagonal(adj,False)
            m=measure(line,adj,np.arange(len(line)),y,known,known&positive)[0]
            result[k].update(m)


@torch.inference_mode()
def trial(entry):
    assert entry['split']==2
    stats=defaultdict(Counter)
    for first in range(entry['begin'],entry['end'],24):
        ix=np.arange(first,min(first+24,entry['end']))
        pair=np.column_stack([prev[ix],ix])
        shared,fine=scene.encoder.align_bev_history(torch.from_numpy(bev[pair]).float(),
                       torch.from_numpy(detail[pair]).float(), torch.from_numpy(motion[ix]).float(),
                       use_odometry_prior=True)
        x=shared+scene.traffic.readout_gain*scene.traffic.fusion(torch.cat([shared,F.avg_pool2d(fine,2)],1))
        outputs={}
        for key,model in models.items():
            p=model(x,fine)
            outputs[key]=p['center'].numpy(),p['presence'].sigmoid().numpy(),p['edges'].sigmoid().numpy()>=.7
        accumulate(stats,outputs,ix)
    return stats


def choose(stage,epochs):
    global scene,models,prev,bev,detail,motion,count,geometry,links
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    entries=groups()['dev']
    path=OUT if stage=='ab' else OUT/'expanded'
    scene,_=base_scene()
    scene.eval().requires_grad_(False)
    prev,bev,detail,motion,count,geometry,links=map(data,('previous','bev','detail','motion','lane_count','lane_geometry','lane_links'))
    arm=('tuned','point') if stage=='ab' else ('wide','joint')
    models={}
    if stage=='ab' and 1 in epochs:
        models['base']=scene.traffic.graph
    sha={}
    for epoch in epochs:
        for j,key in enumerate(arm):
            head=PointLaneHead(scene.traffic.graph) if j else deepcopy(scene.traffic.graph)
            if stage=='cd':
                head=ExpandedHead(head)
            ckpt=path/f'head-{j}-{epoch:02}.pt'
            name=key+'-'+str(epoch)
            sha[name]=digest(ckpt)
            head.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
            models[name]=head.eval().requires_grad_(False)
    total=defaultdict(Counter)
    with mp.get_context('fork').Pool(12) as pool:
        for x in pool.imap(trial,entries):
            for k,v in x.items():
                total[k].update(v)
    scores={k:metric(x) for k,x in total.items()}
    assert all(s['frames']==9598 for s in scores.values())
    for k,s in scores.items():
        print(k,*(round(s[f],6) for f in ('quality','f1','half','successor_recall','edge_precision')))
    for epoch in epochs:
        result={k:v for k,v in scores.items() if k.endswith('-'+str(epoch)) or (epoch==1 and k=='base')}
        atomic_json(path/f'dev-{epoch}.json',dict(scores=result,sha={k:sha[k] for k in result if k!='base'}))
    all_scores={}
    for ep in range(1,7):
        fp=path/f'dev-{ep}.json'
        if fp.exists():
            all_scores.update(read(fp)['scores'])
    atomic_json(WEB/f'dev-{stage}.json',all_scores)
    if all((path/f'dev-{ep}.json').exists() for ep in range(1,7)):
        selected=[]
        for j,key in enumerate(arm):
            pick=max(range(1,7),key=lambda ep:all_scores[key+'-'+str(ep)]['quality'])
            selected.append(pick)
        picked=[digest(path/f'head-{a}-{ep:02}.pt') for a,ep in enumerate(selected)]
        for j,key in enumerate(arm):
            assert picked[j]==read(path/f'dev-{selected[j]}.json')['sha'][key+'-'+str(selected[j])]
        atomic_json(path/'ranked.json',dict(arms=arm,selected=selected,sha=picked,
                    audit=digest(OUT/'audit.json'),scores=all_scores))
        print('ranked',stage,selected)


if __name__=='__main__':
    assert sys.argv[1] in ('ab','cd')
    choose(sys.argv[1],list(map(int,sys.argv[2:])))
