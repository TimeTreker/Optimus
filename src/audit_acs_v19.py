"""V1.8 floor failure audit. All reference lookups occur after online inference."""
from pathlib import Path
from collections import Counter,deque
import math
import torch
import numpy as np
from acs_staged import ROOT,WEB,amp,read,save
from acs_native import rotxy,relative
from acs_v18 import load_model,pad,FLOOR
from review_acs_v18_nms import conservative
from acs_v18_review import display,context,attach,Stream
from acs_v12_review import tracks,map_score,associations
from acs_staged_review import camera_files
from audit_acs_v18 import region

BASE=Path('/v18')
TAG='dev-212'


def before_nms(net,out):
    tile=out['tile']
    head=net.lanes
    raw=head.publish(tile)
    scored,_=head.proposals(tile,raw)
    ids,valid=pad(raw.sigmoid()>=FLOOR)
    _,r=head.refine(tile,ids)
    length=r['xy'].diff(dim=2).norm(dim=-1).sum(-1)
    gate=((10.-length)/2.).clamp(0.,1.)
    cur=scored.gather(1,ids)
    adjust=((torch.maximum(raw.gather(1,ids),cur)).minimum(raw.gather(1,ids)+1.4)-cur)*gate
    return scored.scatter_add_(1,ids,adjust*valid).sigmoid().cpu().numpy()


def angle(a,y):
    u=a[-1]-a[0]
    v=y[-1]-y[0]
    return math.atan2(float(u[0]*v[1]-u[1]*v[0]),float(u@v))


def inspect(net,out,pre,labels,j,f,loss,history):
    y=labels['centers'][j,labels['mask'][j]].numpy()
    tile=out['tile'][j:j+1]
    head=net.lanes
    pred,links,_=tracks(net,out,j)
    pub=out['score'][j].sigmoid().cpu().numpy()>=.35
    indices=np.flatnonzero(pub)
    assert np.all(pre[indices]>=.35)
    ids=indices[region(pred)]
    a,b,d=associations(pred[region(pred)],y)
    assigned=dict(zip(b,ids[a]))
    sc=Counter()
    map_score(sc,pred,links,labels,j)
    lines=[]
    # Use exhaustive decoding to distinguish no geometric hypothesis from a low score.
    for ix in torch.arange(pre.size,device=tile.device).split(2048):
        lines.append(head.geometry(tile,ix[None])['xy'][0])
    lines=torch.cat(lines)
    lines[torch.as_tensor(indices,device=tile.device)]=torch.from_numpy(pred).to(tile.device)
    xy=lines.cpu().numpy()
    core=region(xy)
    anchor=labels['slot'][j,labels['mask'][j]].tolist()
    old=[]
    for item in history:
        of,oz,os=item
        old.append((of,rotxy(oz.reshape(-1,2),relative(f.pose,of.pose)).reshape(-1,12,2).numpy(),os))
    output=[]
    for k in loss:
        line=y[k]
        err=np.linalg.norm(xy-line,axis=2).mean(1)
        eligible=np.flatnonzero(core&(err<=.5))
        best=int(np.argmin(np.where(core,err,np.inf)))
        top=int(eligible[pre[eligible].argmax()]) if len(eligible) else best
        def info(i):
            if i is None:return None
            th=angle(xy[i],line)
            centered=xy[i]-xy[i].mean(0)
            c,s=math.cos(th),math.sin(th)
            rotated=centered@np.array([[c,s],[-s,c]])+xy[i].mean(0)
            return dict(slot=int(i),err=float(err[i]),score=float(pre[i]),published=bool(pub[i]),
                        angle=math.degrees(th),rotated=float(np.linalg.norm(rotated-line,axis=1).mean()))
        history_rows=[]
        for of,oz,os in old:
            if not len(oz):continue
            gap=np.linalg.norm(oz-xy[top],axis=2).mean(1)
            z=int(gap.argmin())
            history_rows.append(dict(frame=of.frame,distance=float(gap[z]),score=float(os[z]),
                                     degrees=math.degrees(angle(oz[z],xy[top]))))
        output.append(dict(gt=k,length=float(np.linalg.norm(np.diff(line,axis=0),axis=1).sum()),
                   best=info(best),high=info(top),assigned=info(assigned.get(k)),anchor=info(anchor[k]),
                   eligible=len(eligible),released=int(pub[eligible].sum()),history=history_rows))
    return dict(stats=dict(sc),lost=output,hit=sorted(b[d<=.5].tolist()))


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    entry=next(e for e in read(ROOT/'manifest.json')['dev'] if e['tag']==TAG)
    refs=[[r for r in read(BASE/f'web/floor-{g}.json') if r['tag']==TAG] for g in (3,4)]
    drops={}
    for l,r in zip(*refs,strict=True):
        assert (l['index'],l['frame'])==(r['index'],r['frame'])
        if len(l['hit'])>len(r['hit']):
            drops[r['index']]=dict(frame=r['frame'],index=r['index'],lost=sorted(set(l['hit'])-set(r['hit'])),
                gained=sorted(set(r['hit'])-set(l['hit'])),versions=[])
    assert len(drops)==34
    for pos,g in enumerate((3,4)):
        net=load_model(BASE/f'groups/group-{g:03d}.pt',True,'cuda')[0]
        clip=Stream(entry,0)
        state=None
        history=deque(maxlen=3)
        for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(entry,raw)
            with amp('cuda'):
                out=net(raw,state,auxiliary=True)
            state=out['state']
            pre=before_nms(net,out)
            out=conservative(net,out,floor_only=True)
            pics=display(net,out,labels,raw,clip)
            for j,f in enumerate(raw[0]):
                if f.reset:history.clear()
                row=drops.get(f.index)
                if row:
                    cur=inspect(net,out,pre[j],labels,j,f,row['lost'],history)
                    ref=refs[pos][f.index]
                    assert sorted(ref['hit'])==cur['hit'],(g,f.frame,ref['hit'],cur['hit'])
                    assert all(ref['stats'].get(k)==v for k,v in cur['stats'].items())
                    row['versions'].append(cur)
                if f.index<=max(drops):
                    pic=pics[j]
                    if pos:
                        camera_files(clip,f)
                        pic.update(speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),prior=context(f))
                    save(WEB/f'prior-{g}-{f.index}.json',pic)
                history.append((f,torch.tensor(pics[j]['lanes'],dtype=torch.float32).reshape(-1,12,2),pics[j]['probability']))
            if b>max(drops):break
        print('VERIFIED',g,len(drops),flush=True)
        del net
    why=Counter()
    for row in drops.values():
        for old,x in zip(*[z['lost'] for z in row['versions']]):
            reason=('geometry' if not x['eligible'] else 'competition' if x['released'] else
                    'nms' if x['high']['score']>=.35 else 'confidence')
            x['reason']=reason
            why[reason]+=1
            print(row['frame'],x['gt']+1,reason,round(x['length'],2),round(x['best']['err'],3),
                  round(x['high']['score'],3),round(x['high']['angle'],1),flush=True)
    gained=sum(len(o['gained']) for o in drops.values())
    assert sum(why.values())==38 and gained==2
    save(WEB/'audit.json',dict(cases=list(drops.values()),cause=dict(why),gained=gained,tag=TAG))
    print('PASS',dict(why),gained,flush=True)


if __name__=='__main__':run()
