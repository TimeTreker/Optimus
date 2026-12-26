"""Inference interventions on V1.11. Change only cross-attention summaries.
Raw writes, recurrent state and the delivered local LiDAR path are held fixed.
"""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import cv2
import torch
from acs_v111 import load_model
from acs_v111_review import WEB,ROOT,read,save,Stream,amp,attach,decode
from acs_v110 import grid,cells,locked
from calibrate_acs_v111 import adjusted
from acs_v14 import SOURCES

DROP={'camera_summary':range(4),'lidar_summary':[4],'history_summary':[5],
      'motion_summary':[6,7,8],'goal':[9],'location':[10],'sd':[11],'all_summary':range(12)}


def score(t,p):
    valid=(t&32)>0
    g=valid&((t&3)==2)
    h=valid&((t&3)>0)&((p&3)==2)
    road=valid&((t&4)>0)
    r=valid&((p&4)>0)
    edge=valid&((t&8)>0)
    b=valid&((p&8)>0)
    return Counter(n=1,road_gt=int(road.sum()),road_tp=int((road&r).sum()),road_union=int((road|r).sum()),
                   edge_tp=int((edge&b).sum()),edge_union=int((edge|b).sum()),occ=int(g.sum()),
                   hit=int((g&h).sum()),fp=int((h&~g).sum()),bad=int((g&((p&3)==1)).sum()))


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    src=Path('/v111')
    scale=read(src/'web/amplitude.json')['scale']
    net,head,_=load_model(src/'groups/group-004.pt','cuda')
    net.ablate=True
    # For each batch the raw delivered measurements, calibration, and odometry
    # are identical under all read-only interventions. Pool them once.
    import acs_v110,acs_v111
    original=acs_v110.pillars
    cache=[]
    def shared(steps,points,x):
        if not cache:cache.append(original(steps,points,x))
        return cache[0]
    acs_v110.pillars=acs_v111.pillars=shared
    assert len(net.fusion.ids)==64 and list(SOURCES)[9:12]==['navigation','pose_sigma','sd_route']
    args=[]
    def capture(m,a):
        if not args:args.append(a)
    hook=net.fusion.blocks[0].register_forward_pre_hook(capture)
    total=defaultdict(lambda:defaultdict(Counter))
    rows=[]
    tags=read(WEB/'groups-10k.json')['quick']+list(dict.fromkeys(r['tag'] for r in read(WEB/'independent/frames.json')))
    db={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    for tag in tags:
        entry=db[tag]
        clip=Stream(entry,0,hold=-1,drop=False,supervise=False)
        state=None
        folder=WEB/'frames'/tag
        for _,b,(raw,*_) in clip.batches(n=10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(entry,raw)
            cache.clear()
            args.clear()
            with amp('cuda'):
                out=net(raw,state)
                state=out['state']
                base=dict(locked(out),frames=raw[0])
                def render(pred,apply=True,source=base):
                    s=pred['surface']
                    area=pred['chart']
                    if apply:
                        v=head(dict(source,chart=area,surface=s))
                        s=v['surface']
                        area=area.clone()
                        area[...,1]=adjusted(area[...,1],v['chart'][...,1],scale)
                    return (s.argmax(-1)+4*(area[...,0]>=0)+8*(area[...,1]>=0)).byte()
                preds={'reference':render(out),'plain':render(out['plain'],False),
                       'no_direct':render(out['context_only'],False),'direct':render(out,False)}
                start,geometry,tokens,valid=args[0]
                live=(out['stamp']>=0).any(2)
                for label,indices in DROP.items():
                    x=start
                    if label!='all_summary':
                        keep=valid&~torch.isin(net.fusion.ids,torch.tensor(list(indices),device=start.device))[None]
                        for block in net.fusion.blocks:x,_=block(x,geometry,tokens,keep)
                        x=torch.where(live[...,None],x,start)
                    z=cells(net.spatial(grid(x)))
                    alt=dict(base,feature=x,chart=net.chart(z).float(),surface=net.surface(z).float())
                    preds[label]=render(net.evidence(alt,raw[0]),source=alt)
                output=torch.stack(list(preds.values())).cpu().numpy()
                del out,alt,preds
            keys=['reference','plain','no_direct','direct',*DROP.keys()]
            for j,f in enumerate(raw[0]):
                d=read(folder/f'{f.index}.json')
                assert d['frame']==f.frame
                target=decode(d['fixed'])
                assert np.array_equal(decode(d['base'])&15,output[0,j]),(tag,f.frame)
                if not (target&32).any():continue
                results={}
                for name,p in zip(keys,output[:,j]):
                    c=score(target,p)
                    c.update(diff=int((((p^output[0,j])&15)>0).sum()))
                    results[name]=dict(c)
                    for split in (tag,'quick' if tag in tags[:4] else 'positive'):
                        total[split][name].update(c)
                rows.append(dict(tag=tag,frame=f.frame,counts=results))
            save(WEB/'audit-progress.json',dict(tag=tag,frames=len(rows)))
        print('checked',tag,len(rows))
    hook.remove()
    assert len(rows)==1344
    save(WEB/'audit.json',dict(scores=total,rows=rows,sources=SOURCES))


if __name__=='__main__':run()
