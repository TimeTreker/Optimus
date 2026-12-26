"""Common native sensor metrics, same poses and sampled lattice as V1.9."""
from collections import Counter
from pathlib import Path
import time
import numpy as np
import torch
from acs_road_metrics import count,measures,NEAR,MASK,nearest
from acs_staged import WEB,ROOT,save,read,amp
from acs_v16 import attach
from acs_v12_labels import Stream
from acs_v12_review import png

PREV=Path('/v19')
REF=PREV/'web/roads'


def native_metrics(chart,state,label,present,extra=None):
    core=label[:,0].astype(bool)
    c=count(present,state,core)
    for i,k in enumerate(('road','boundary','divider')):
        a=label[:,i+1].astype(bool)&core
        b=chart[:,i]&core
        c.update({k+'gt':int(a.sum()),k+'pred':int(b.sum()),k+'tp':int((a&b).sum()),k+'union':int((a|b).sum())})
        if i==1:
            d,_=nearest(MASK[a],MASK[b])
            e,_=nearest(MASK[b],MASK[a])
            c.update(boundary_gt=len(d),boundary_pred=len(e),boundary_hit=int((d<=.5).sum()),
                     boundary_valid=int((e<=.5).sum()),boundary_error=float(np.minimum(d,5).sum()))
    c.update(n=1)
    mat=np.bincount((present*4+state)[core],minlength=16)
    for i in range(16):c['c'+str(i//4)+str(i%4)]=int(mat[i])
    if extra is not None:c.update(extra)
    return c


def summarize(c):
    s=measures(c)
    s.update(n=c['n'],confusion=[[c[f'c{i}{j}'] for j in range(4)] for i in range(4)])
    for k in ('all','near'):
        hits=c[k+'occupiedtp']
        fp=c[k+'occupiedunion']-c[k+'occupiedgt']
        s[k].update(hits=hits,fp=fp,precision=hits/(hits+fp) if hits+fp else None)
    return s


def masks(core,chart,state):
    # RGB-independent uint8 codes. Bits 0:1 are state, bit 2 road, 3 boundary, 4 divider, 5 valid.
    return png(state+4*chart[:,0].astype('u1')+8*chart[:,1].astype('u1')+
               16*chart[:,2].astype('u1')+32*core.astype('u1'))


def fresh_points(frame):
    return any(e.source==4 and e.index==frame.index and e.cap==frame.cap
               and w.published<=frame.deadline for w in frame.writes for e in w.items)


class Review:
    def __init__(self,name,group):
        self.name=name
        self.group=group
        self.folder=WEB/name
        self.folder.mkdir(exist_ok=True)
        self.counts={}
        self.rows=[]
        self.variants={}
        self.ref=read(REF/('counts19'+('' if group==4 else '-g'+str(group))+'.json'))

    def add(self,out,raw,labels,tag):
        arr=(out['chart']>=0).cpu().numpy()
        states=out['surface'].argmax(-1).byte().cpu().numpy()
        extra={k:((out[k]['chart']>=0).cpu().numpy(),out[k]['surface'].argmax(-1).byte().cpu().numpy())
               for k in ['plain','context_only'] if k in out}
        for j,f in enumerate(raw[0]):
            ref=self.ref[len(self.rows)]
            assert (tag,f.frame,f.index)==(ref['tag'],ref['frame'],ref['index'])
            y=labels['state'][j,0].numpy()
            valid=bool(labels['valid'][j,0])
            maps=labels['maps'][j].numpy()
            core=maps[:,0].astype(bool)&valid
            c=Counter()
            if valid:
                c=native_metrics(arr[j],states[j],maps,y)
                for name,(chart,surface) in extra.items():
                    other=native_metrics(chart[j],surface[j],maps,y)
                    self.variants.setdefault(name,Counter()).update(other)
                    if name=='plain':
                        assert np.array_equal(chart[j][:,[0,2]],arr[j][:,[0,2]])
                for k in ['roadgt','boundarygt','allobserved','alloccupiedgt','allfreegt']:
                    assert ref['counts'][k]==c[k]
                if self.name.startswith('ref'):
                    for k in ['roadtp','roadpred','boundarytp','alloccupiedtp','alloccupiedunion','allfalse_free','allfreetp']:
                        assert ref['counts'][k]==c[k],(tag,f.frame,k,c[k],ref['counts'][k])
                for t in ['overall',tag,'lidar' if fresh_points(f) else 'late']:
                    self.counts.setdefault(t,Counter()).update(c)
            row=dict(frame=f.frame,index=f.index,tag=tag,valid=valid,fresh=fresh_points(f),counts=dict(c))
            self.rows.append(row)
            dest=self.folder/tag
            dest.mkdir(exist_ok=True)
            save(dest/f'{f.index}.json',dict(frame=f.frame,truth=masks(core,maps[:,1:].astype(bool),y),
                pred=masks(core,arr[j],states[j]),observed=png(out['observed'][j].byte().cpu().numpy()*255)))

    def finish(self,full=True):
        scores={k:summarize(c) for k,c in self.counts.items()}
        scores.update({k:summarize(c) for k,c in self.variants.items()})
        if full:assert len(self.rows)==904 and scores['overall']['n']==900
        save(self.folder/'frames.json',self.rows)
        save(self.folder/'complete.json',dict(group=self.group,name=self.name,results=scores,time=time.time()))
        return scores


@torch.inference_mode()
def evaluate(net,dev,ix,group,report,interrupt,limit=False,ref=False):
    v=Review('smoke' if limit else ('ref' if ref else 'trial')+str(group),group)
    entries={e['tag']:e for e in dev}
    net.ablate=not ref
    net.eval()
    try:
        for tag in ix['quick']:
            e=entries[tag]
            state=None
            for a,b,(raw,_,_,_,labels) in Stream(e,0).batches(n=10,learn=False):
                interrupt()
                attach(e,raw)
                with amp('cuda'):out=net(raw,state,auxiliary=True)
                state=out['state']
                v.add(out,raw,labels,tag)
                del out
                if limit:return v.finish(False)
                report('reference' if ref else 'evaluate',dev_frames=len(v.rows),dev_total=904)
        return v.finish()
    finally:
        net.ablate=False
        net.train(not ref)
