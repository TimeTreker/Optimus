"""Paired V1.8 floor and V1.9. Compare original V1.7 indices and every 0.5 m hit."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from acs_v18_review import (context,display,score,heading,subsets,metrics,WEB,save,Stream,
    amp,attach,read,tracks,map_score,camera_files)
from acs_native import relative,rotxy
from acs_v18 import load_model as load_previous
from review_acs_v18_nms import conservative
from audit_acs_v19 import before_nms
from acs_v19 import release,Tape

BASE=Path('/v18')


def baseline(group):
    assert group in range(1,5)
    return BASE/f'groups/group-{group:03d}.pt'


def reference(group,device='cuda'):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
        net,step,n=load_previous(baseline(group),True,device)
    assert n==group*10000
    # The archived V1.8 group 2 used the fallback attention kernel.
    net.writer.fast=device=='cuda' and group!=2
    return net,step


def publish(net,out,raw,tape,trial):
    return release(net,out,raw[0],tape) if trial else conservative(net,out,floor_only=True)


def pack(net,out,labels,raw,clip,with_camera=False):
    rows=display(net,out,labels,raw,clip,with_camera)
    if 'trace' in out:
        for j,r in enumerate(rows):
            ids=torch.where(out['score'][j].sigmoid()>=.35)[0]
            r['trace']=out['trace'][j]
            if len(ids):
                g=net.lanes.correct(out['tile'][j:j+1],ids[None])
                r.update(fit=g['q'][0].sigmoid().tolist(),rot=g['rotation'][0].rad2deg().tolist(),
                         local=out['local'][j,ids].sigmoid().tolist())
    return rows


class Variation:
    """Offline comparison on identical label correspondences; never used to predict."""
    def __init__(self):
        self.prev=None
        self.count=Counter()

    def add(self,net,out,raw,labels,rows,trial):
        geom=net.lanes.geometry(out['tile'],labels['slot'].to(out['tile'].device))['xy'].cpu()
        prob=out['stabilized'].sigmoid().cpu().numpy() if trial else before_nms(net,out)
        for j,f in enumerate(raw[0]):
            mask=labels['mask'][j]
            gt=labels['centers'][j,mask]
            pred=geom[j,mask]
            p=prob[j,labels['slot'][j,mask].numpy()]
            short=gt.diff(dim=1).norm(dim=-1).sum(1).numpy()<8.
            c=Counter()
            if len(gt):
                u,v=(gt[:,-1]-gt[:,0]).numpy(),(pred[:,-1]-pred[:,0]).numpy()
                angle=np.degrees(np.arctan2(u[:,0]*v[:,1]-u[:,1]*v[:,0],(u*v).sum(-1)))
                c.update(short_n=int(short.sum()),short_deg=float(abs(angle[short]).sum()))
                if self.prev and not f.reset:
                    pf,y,s=self.prev
                    if 0<f.cap-pf.cap<=150000:
                        aligned=rotxy(y.flatten(0,1),relative(f.pose,pf.pose)).reshape_as(y)
                        cost=(gt[:,None]-aligned[None]).norm(dim=-1).mean(-1).numpy()
                        z=cost.argmin(1)
                        ok=(cost.argmin(0)[z]==np.arange(len(z)))&(cost.min(1)<.55)
                        for key,use in [('all',ok),('small',ok&short)]:
                            q=s[z[use]]
                            current=p[use]
                            c[key+'_pairs']=len(q)
                            c[key+'_delta']=float(abs(current-q).sum())
                            c[key+'_flips']=int(((q>=.35)!=(current>=.35)).sum())
                self.prev=f,gt,p
            else:self.prev=None
            if trial:c.update(out['trace'][j])
            rows[j]['probe']=dict(c)
            self.count.update(c)

    def reset(self):self.prev=None

    def report(self):
        c=self.count
        return dict(c,short_mae=c['short_deg']/max(1,c['short_n']),
                    confidence=c['all_delta']/max(1,c['all_pairs']),
                    short_confidence=c['small_delta']/max(1,c['small_pairs']))


def capture(net,out,labels,raw,clip,group,k):
    folder=WEB/'cases'/str(group)/clip.e['tag']
    folder.mkdir(parents=True,exist_ok=True)
    for j,(r,f) in enumerate(zip(pack(net,out,labels,raw,clip),raw[0])):
        if k:
            camera_files(clip,f)
            r.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),prior=context(f))
        save(folder/f'{k}-{f.index}.json',r)


@torch.inference_mode()
def paired(ref,net,dev,index,group,report,interrupt,device='cuda',limit=None):
    entries={e['tag']:e for e in dev}
    counts=[Counter(),Counter()]
    probes=[Variation(),Variation()]
    toggles={k:Counter() for k in ('no_history','no_order')}
    rows=[]
    was=net.training
    net.eval()
    ref.eval()
    try:
        for tag in index['quick']:
            clip=Stream(entries[tag],0)
            state=[None,None]
            tape=Tape()
            for p in probes:p.reset()
            for a,b,batch in clip.batches(n=limit or 10,learn=False):
                interrupt()
                raw,_,_,_,labels=batch
                attach(entries[tag],raw)
                current=[]
                for k,model in enumerate((ref,net)):
                    with amp(device):
                        out=model(raw,state[k],auxiliary=True)
                    state[k]=out['state']
                    out=publish(model,out,raw,tape,k)
                    part=score(model,out,labels,raw,tag,counts[k])
                    probes[k].add(model,out,raw,labels,part,k)
                    current.append(part)
                    if k:
                        for key,counter in toggles.items():
                            for j in range(len(raw[0])):
                                lanes,links,_=tracks(model,dict(out,score=out[key]),j)
                                map_score(counter,lanes,links,labels,j)
                    if not limit and (tag=='dev-212' or tag=='dev-691' and a<30):
                        capture(model,out,labels,raw,clip,group,k)
                    del out
                for left,right in zip(*current,strict=True):
                    rows.append(dict(right,baseline=left['stats'],baseline_hit=left['hit'],previous_probe=left['probe']))
                report('evaluate',dev_frames=counts[1]['n'],dev_total=index['quick_n'])
                if limit:break
            if limit:break
        results=[]
        for p,c in zip(probes,counts):
            r=metrics(c)
            r.pop('chart_iou')
            r.update(sets=subsets(c),proposals=c['proposals'],matches=c['matches'],direction=heading(c),variation=p.report())
            assert c['n']==len(rows)==(limit or index['quick_n'])
            assert c['fixed_n']+c['fixed_degenerate']==r['lanes']
            results.append(r)
        if not limit:
            prior=read(BASE/f'web/floor-{group}.json')
            v17=read(BASE/f'web/group-{group:03d}-frames.json')
            assert len(prior)==len(v17)==len(rows)==904
            diff=Counter()
            for p,b,q in zip(prior,v17,rows):
                assert all(p[k]==q[k]==b[k] for k in ('tag','frame','index'))
                q.update(v17=b['baseline'],v17_hit=b['baseline_hit'])
                for name in ('lanes','matches','proposals','half','edges','correct','mislinks'):
                    if p['stats'].get(name,0)!=q['baseline'].get(name,0):diff[name]+=1
                if sorted(p['hit'])!=sorted(q['baseline_hit']):diff['identity']+=1
            assert all(r['lanes']==4712 and r['edges']==1757 for r in results)
            results[0]['replay_differences']=dict(diff)
            results[1]['stages']={k:dict(matches=q['matches'],half=q['half'],proposals=q['proposals'],
                 f1=2*q['matches']/max(1,q['lanes']+q['proposals'])) for k,q in toggles.items()}
            save(WEB/f'group-{group:03d}-frames.json',rows)
        return results
    finally:
        net.train(was)
