"""Independent physical evidence audit from unfiltered measured endpoints.
Coverage diagnostic only. This file is never imported by training/inference.
"""
from collections import Counter
from pathlib import Path
import torch
import numpy as np
from audit_acs_v111 import surroundings
from acs_v111_review import BASE,WEB,ROOT,save,read,Stream,decode
from acs_v110_evidence import current_scan,aligned,native,RIG,outside_vehicle
from acs_v12_labels import CELLS
from scipy.spatial import cKDTree


def check():
    torch.set_num_threads(1)
    ix=read(WEB/'groups-10k.json')
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    all_rows=[]
    total=Counter()
    for tag in ix['quick']:
        e=entries[tag]
        clip=Stream(e,0)
        for i,f in enumerate(clip.steps):
            if not clip.supervision.usable[i]:continue
            loc=Path(tag)/f'{i}.json'
            row=read(BASE/loc)
            t=decode(row['truth'])
            p=decode(row['pred'])
            y=clip.supervision
            raw=outside_vehicle(np.load(y.files[i],allow_pickle=False)).copy()
            raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
            rt=y.transform[i,0]
            rc=np.floor((raw[:,:2]@rt[:2]+rt[2]+20.)/.4).astype(int)
            pos=np.where(((rc>=0)&(rc<[200,100])).all(1),rc[:,0]*100+rc[:,1],-1)
            # Include even the original unknown cells. Bound the expensive fits
            # by a conservative lower-neighbour filter, independent of the model.
            road=(t&36)==36
            sel=np.flatnonzero((pos>=0)&road[pos]&(raw[:,2]<3.5))
            if not len(sel):continue
            tree=cKDTree(raw[:,:2])
            pairs=cKDTree(raw[sel,:2]).sparse_distance_matrix(tree,2.4,output_type='coo_matrix')
            ok=pairs.data>=.55
            low=np.full(len(sel),np.inf)
            np.minimum.at(low,pairs.row[ok],raw[pairs.col[ok],2])
            candidates=sel[raw[sel,2]-low>.18]
            event=current_scan(f)
            counts=np.zeros(20000,int)
            if event is not None:
                _,pt,_=native(raw)
                _,j,ok=aligned(pt,f,event)
                counts=np.bincount(j[ok].numpy(),minlength=20000)
            total.update(inside=int(len(np.unique(pos[sel]))),possible=len(np.unique(pos[candidates])))
            for k in np.unique(pos[candidates]):
                stats=surroundings(raw,pos==k)
                height=stats['height_local']
                if height is None:continue
                total.update(fitted=1)
                if not .30<=height<=2.9:continue
                hits=int(np.sum(pos==k))
                # Separate single/weak from repeated returns. This is not object truth.
                total.update(raised=1,repeated=int(hits>=2))
                all_rows.append(dict(frame=f.frame,index=i,tag=tag,k=int(k),x=float(CELLS[k,0]),y=float(CELLS[k,1]),
                    ref=int(t[k]&3),pred=int(p[k]&3),hits=hits,fresh=int(counts[k]),edge=bool(t[k]&8),**stats))
        print(tag,total,flush=True)
    save(WEB/'physical-full.json',dict(rows=all_rows,counts=dict(total)))


if __name__=='__main__':check()
