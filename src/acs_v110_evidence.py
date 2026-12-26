"""Measure how much of each target has causal, odometry-aligned raw evidence."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from acs_native import relative,rotxy,indices
from acs_native_stream import RIG,outside_vehicle
from train_acs_native_points import native
from acs_v12_labels import Stream,CELLS
from acs_staged import read,save,WEB,ROOT


def current_scan(f):
    for w in f.writes:
        if w.published>f.deadline:continue
        for event in w.items:
            if event.source==4 and event.index==f.index and event.cap==f.cap and event.cap<=w.cutoff:
                return event


def aligned(x,f,e):
    # Native point features already use a left-positive, ego-relative lateral axis.
    xy=rotxy(x[:,:2]*x.new_tensor([60.,20.]),relative(f.pose,e.pose))
    index,keep=indices(xy)
    return xy,index,keep


def main():
    torch.set_num_threads(1)
    m=read(ROOT/'manifest.json')
    ix=read(WEB/'groups-10k.json')
    entries={e['tag']:e for e in m['dev']}
    all_stats={}
    for tag in ix['quick']:
        entry=entries[tag]
        clip=Stream(entry,0)
        y=clip.supervision
        stats=Counter()
        for i,f in enumerate(clip.steps):
            if not y.usable[i]:continue
            state,_,_=y.project(i,i,0)
            rt=y.transform[i,0]
            uv=(CELLS-rt[2])@rt[:2].T
            core=((uv>=(-8,-16))&(uv<(28,16))).all(1)
            valid=core&(state==2)
            stats.update(n=1,gt=int(valid.sum()))
            e=current_scan(f)
            if e is None:continue
            raw=outside_vehicle(np.load(y.files[i],allow_pickle=False)).copy()
            raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
            keep,x,_=native(raw)
            xy,index,select=aligned(x,f,e)
            ref=raw[keep,:2]@rt[:2]+rt[2]
            error=np.linalg.norm(xy.numpy()-ref,axis=1)
            counts=np.bincount(index[select].numpy(),minlength=len(state))
            stats.update(fresh=1,available=int(valid.sum()),supported=int((valid&(counts>0)).sum()),
                       two=int((valid&(counts>=2)).sum()),points=len(error),sum_error=float(error.sum()))
        all_stats[tag]=stats
        print(tag,stats,flush=True)
    total=sum(all_stats.values(),Counter())
    assert total['n']==900 and total['gt']==32790
    save(WEB/'alignment.json',dict(total=total,by_clip=all_stats))
    print(total,flush=True)


if __name__=='__main__':main()
