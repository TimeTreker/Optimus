"""V1.6 readout interventions. Keep the same clips, slots, publication and scoring."""
from collections import Counter
from pathlib import Path
from copy import deepcopy
import json
import sys
import time
import torch
import torch.nn.functional as F
from acs_v16 import ROOT, load_model
from acs_staged import amp
from acs_v12_review import map_score

dest=Path('/audit')
groups=(3,4,5)


def feature_metrics(x,y):
    xx,yy=x.flatten(0,1).float(),y.flatten(0,1).float()
    assert torch.isfinite(xx).all() and torch.isfinite(yy).all()
    def power(v):
        return float(v.square().mean().sqrt())
    def sim(z,h):
        return float(F.cosine_similarity(z.flatten(),h.flatten(),dim=0))
    return dict(rms=power(xx),spread=power(xx-xx.mean(0)),cosine=sim(xx,yy),
                centered=sim(xx-xx.mean(0),yy-yy.mean(0)))


def measure(head,tile,score,y):
    c=Counter()
    lines=[]
    for j in range(len(tile)):
        ids=torch.where(score[j].sigmoid()>=.35)[0]
        lines.append(head.decode(tile[j:j+1],ids[None])[0][0])
        map_score(c,lines[-1].numpy(),[],y,j)
    c['f1']=2*c['matches']/(c['proposals']+c['lanes'])
    # Conditional errors at annotation slots, never used for publication.
    s=y['slot']
    valid=y['mask']&y['valid'][:,0:1]
    g=head.geometry(tile,s)
    pred=g['xy'][valid]
    truth=y['centers'][valid]
    diff=pred-truth
    d=diff.norm(dim=-1).mean(-1)
    axis=F.normalize(truth[:,7]-truth[:,4],dim=-1)
    normal=torch.stack([-axis[:,1],axis[:,0]],-1)
    lat=(diff*normal[:,None]).sum(-1)
    lon=(diff*axis[:,None]).sum(-1)
    p=score.sigmoid().gather(1,s)[valid]
    length=truth.diff(dim=1).norm(dim=-1).sum(-1)
    bias=pred.diff(dim=1).norm(dim=-1).sum(-1)-length
    theta=(pred[:,-1]-pred[:,0])
    angle=torch.atan2((theta*normal).sum(-1),(theta*axis).sum(-1)).rad2deg()
    c.update(dict(slots=int(valid.sum()),close=int((d<=1).sum()),fine=int((d<=.5).sum()),
                  published=int((p>=.35).sum()),selected_fine=int(((p>=.35)&(d<=.5)).sum())))
    for k,v in dict(err=d,head_length=g['length'][valid],ref_length=length,
                    length_bias=bias,length_mae=bias.abs(),longitudinal=lon.abs(),lateral=lat.abs(),
                    start_lat=lat[:,0],end_lat=lat[:,-1],center_lat=lat[:,5:7],
                    angle=angle,angle_mae=angle.abs(),endpoint=diff[:,[0,-1]].norm(dim=-1),
                    first=diff[:,0].norm(dim=-1),last=diff[:,-1].norm(dim=-1),
                    q=tile[...,-8:].flatten(1).sigmoid().gather(1,s)[valid],score=p).items():
        c[k]=float(v.mean())
    return dict(c)


def blend(a,b,parts):
    out=deepcopy(a)
    for name in parts.split():
        setattr(out,name,getattr(b,name))
    return out


@torch.inference_mode()
def run(tags):
    torch.set_num_threads(2)
    heads={}
    spatial={}
    for g in groups:
        net,_,_=load_model(ROOT/'groups'/f'group-{g:03}.pt',True)
        heads[g]=net.lanes
        spatial[g]=net.spatial
        del net
    report={}
    for tag in tags:
        batches={}
        for g in groups:
            p=dest/f'{tag}-g{g}.pt'
            for _ in range(240):
                if p.is_file():
                    break
                time.sleep(1)
            batches[g]=torch.load(p,map_location='cpu',weights_only=True)
        b=batches[4]
        assert all(v['frames']==b['frames'] and all(torch.equal(y,v['labels'][k])
                   for k,y in b['labels'].items()) for v in batches.values())
        results={}
        feats={}
        for i in groups:
            data=batches[i]
            feats[i]={k:feature_metrics(data[k],batches[3][k]) for k in ('feature','hidden')}
            hidden=data['hidden']
            for j in groups:
                head=heads[j]
                with amp('cpu'):
                    tile,score=head(hidden)
                result=measure(head,tile,score,b['labels'])
                results[f'{i}-{j}']=result
                if i==j:
                    assert all(result[k]==data['summary'][k] for k in ('lanes','matches','proposals','half'))
                    results[f'{i}-plain']=measure(head,tile,head.publish(tile,False),b['labels'])
        for i,j in [(4,3),(3,4),(4,5)]:
            with amp('cpu'):
                x=batches[i]['feature']
                h=spatial[j](x.reshape(len(x),200,100,-1).movedim(-1,1))
                x=h.movedim(1,-1).reshape(len(x),-1,64)
                tile,score=heads[j](x)
            results[f'{i}-spatial{j}']=measure(heads[j],tile,score,b['labels'])
        for g in (3,5):
            if tag.endswith('-150') and g==5:
                continue
            for names in ['endpoints','length','curve','query','context','neighbors','sampling','bearing',
                          'exist quality','length endpoints curve','query length endpoints curve',
                          'context neighbors sampling','sampling bearing query length endpoints curve']:
                head=blend(heads[4],heads[g],names)
                with amp('cpu'):
                    tile,score=head(b['hidden'])
                results[f'replace{g}.'+names]=measure(head,tile,score,b['labels'])
        report[tag]=dict(frames=b['frames'],features=feats,arms=results)
        f=dest/('later-swaps.json' if tags[0].endswith('-150') else 'swaps.json')
        f.with_suffix('.part').write_text(json.dumps(report,allow_nan=False))
        f.with_suffix('.part').replace(f)
        print(tag,[(k,results[k]['matches'],results[k]['half'],round(results[k]['err'],2))
             for k in ['3-3','4-4','5-5','3-4','4-3','4-5','5-4','replace3.endpoints','replace3.query']],flush=True)
        del b,batches


if __name__=='__main__':
    run(sys.argv[1:] or ['dev-691','dev-26','dev-119','dev-212'])
