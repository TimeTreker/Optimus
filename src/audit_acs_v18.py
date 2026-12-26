"""Causal reconstruction of V1.7 losses. No diagnostic slots enter model inputs."""
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from acs_staged import amp, read, save, ROOT, WEB
from acs_v16 import load_model,attach
from acs_v12_labels import Stream
from acs_v12_review import tracks,map_score,associations
from acs_staged_review import camera_files
from acs_v16_display import pack,context

PRIOR=Path('/v17')
TAG='dev-212'


def region(xy):
    mid=(xy[:,5]+xy[:,6])*.5
    return (mid[:,0]>=-8)&(mid[:,0]<28)&(abs(mid[:,1])<16)


def inspect(net,out,labels,j):
    y=labels['centers'][j,labels['mask'][j]].numpy()
    slots=labels['slot'][j,labels['mask'][j]].tolist()
    tile=out['tile'][j:j+1]
    slots_all=torch.arange(out['score'].shape[1],device=tile.device)
    xy=torch.cat([net.lanes.geometry(tile,x[None])['xy'][0] for x in slots_all.split(4096)])
    score=out['score'][j].sigmoid().cpu().numpy()
    existence=net.lanes.publish(tile,False)[0].sigmoid().cpu().numpy()
    quality=tile[0,:,-8:].flatten().sigmoid().cpu().numpy()
    core=region(xy.cpu().numpy())
    pred,links,_=tracks(net,out,j)
    pub=np.where(score>=.35)[0]
    sub=region(pred)
    # Use the exact production-size decode for published lanes.
    xy[torch.as_tensor(pub,device=tile.device)]=torch.from_numpy(pred).to(tile.device)
    core[pub]=sub
    ids=pub[sub]
    lines=pred[sub]
    a,b,d=associations(lines,y)
    mapped=dict(zip(b,ids[a]))
    count=Counter()
    map_score(count,pred,links,labels,j)
    dist=torch.cat([(x[:,None]-torch.from_numpy(y).to(xy.device)).norm(dim=-1).mean(-1)
                    for x in xy.split(4096)]).cpu().numpy()
    details=[]
    for k,line in enumerate(y):
        err=dist[:,k]
        def describe(i):
            if i is None:
                return None
            return dict(slot=int(i),err=float(err[i]),score=float(score[i]),
                        exist=float(existence[i]),quality=float(quality[i]))
        exact=np.where(core&(err<=.5))[0]
        best=int(np.argmin(np.where(core,err,np.inf)))
        vec=line[-1]-line[0]
        bend=abs((line[:,0]-line[0,0])*vec[1]-(line[:,1]-line[0,1])*vec[0]).max()
        details.append(dict(gt=k,length=float(np.linalg.norm(np.diff(line,axis=0),axis=1).sum()),
              bend=float(bend/max(np.linalg.norm(vec),.01)),anchor=describe(slots[k]),
              assigned=describe(mapped.get(k)),best=describe(best),eligible=len(exact),
              high=describe(exact[score[exact].argmax()] if len(exact) else None),
              n_half=int((err[ids]<=.5).sum()),n_one=int((err[ids]<=1).sum())))
    return dict(stats=dict(count),lanes=details)


def half(r):
    return {x['gt'] for x in r['lanes'] if x['assigned'] and x['assigned']['err']<=.5}


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    m=read(ROOT/'manifest.json')
    e=next(e for e in m['dev'] if e['tag']==TAG)
    groups=(3,4)
    prior=[{r['index']:r for r in read(PRIOR/f'web/group-{g:03d}-frames.json') if r['tag']==TAG} for g in groups]
    bad=[i for i,x in prior[0].items() if x['stats'].get('half',0)>prior[1][i]['stats'].get('half',0)]
    assert len(bad)==20
    nets=[load_model(PRIOR/f'groups/group-{g:03d}.pt',True,'cuda')[0] for g in groups]
    clip=Stream(e,0)
    state=[None,None]
    cases=[]
    for a,b,batch in clip.batches(n=10,learn=False):
        if (ROOT/'yield-request').exists():
            raise SystemExit(75)
        raw,_,_,_,labels=batch
        attach(e,raw)
        picked=[j for j,f in enumerate(raw[0]) if f.index in bad]
        rows=[dict(index=raw[0][j].index,frame=raw[0][j].frame,versions=[]) for j in picked]
        for pos,net in enumerate(nets):
            with amp('cuda'):
                out=net(raw,state[pos],auxiliary=True)
            state[pos]=out['state']
            if not picked:
                continue
            images=pack(net,out,labels,raw,clip,False)
            for j,row in zip(picked,rows):
                f=raw[0][j]
                r=inspect(net,out,labels,j)
                assert all(prior[pos][f.index]['stats'][k]==v for k,v in r['stats'].items()),(pos,f.frame,r['stats'])
                assert len(half(r))==r['stats']['half']
                save(WEB/f'v17-g{pos+3}-{f.frame}.json',images[j])
                row['versions'].append(r)
                if pos:
                    camera_files(clip,f)
        for row in rows:
            old,new=row['versions']
            row['lost']=sorted(half(old)-half(new))
            row['gained']=sorted(half(new)-half(old))
            reasons=[]
            for k in row['lost']:
                x=new['lanes'][k]
                why=('geometry' if not x['eligible'] else 'competition' if x['n_half']
                     else 'quality' if x['high']['exist']>=.35 else 'presence')
                reasons.append(why)
                print(row['frame'],k,why,'length, bend',round(x['length'],2),round(x['bend'],2),
                      'best',round(x['best']['err'],3),'eligible',x['eligible'],'high',x['high'],flush=True)
            row['reason']=reasons
        cases.extend(rows)
        if b>max(bad):
            break
    cause=Counter(y for x in cases for y in x['reason'])
    gained=sum(len(x['gained']) for x in cases)
    assert len(cases)==20 and sum(cause.values())-gained==21
    save(WEB/'audit.json',dict(cases=cases,cause=dict(cause),gained=gained,tag=TAG))
    print('AUDIT PASS',len(cases),cause,gained,flush=True)


if __name__=='__main__':
    run()
