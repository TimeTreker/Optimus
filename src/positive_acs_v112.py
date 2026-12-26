"""Chronological paired baseline on dev clips selected only by the independent ground audit."""
from pathlib import Path
import shutil
import torch
import numpy as np
from acs_v111 import load_model
from acs_v111_review import WEB,ROOT,read,save,Stream,amp,attach
from acs_v110_review import masks,fresh_points
from calibrate_acs_v111 import adjusted


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    source=Path('/v111')
    scale=read(source/'web/amplitude.json')['scale']
    net,head,_=load_model(source/'groups/group-004.pt','cuda')
    stats=read(WEB/'independent.json')['clips']
    m=read(ROOT/'manifest.json')
    entries=[e for e in m['dev'] if stats[e['tag']].get('confirmed')]
    folder=WEB/'independent'
    rows=[]
    for e in entries:
        tag=e['tag']
        path=folder/tag
        path.mkdir(parents=True,exist_ok=True)
        cams=WEB/'cameras'/tag
        cams.mkdir(exist_ok=True,parents=True)
        clip=Stream(e,0,hold=-1,drop=False)
        state=None
        for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(e,raw)
            with amp('cuda'):
                out=net(raw,state)
                state=out['state']
                v=head(out)
                v['chart'][...,1]=adjusted(out['chart'][...,1],v['chart'][...,1],scale)
            chart=(v['chart']>=0).cpu().numpy()
            pred=v['surface'].argmax(-1).byte().cpu().numpy()
            for j,f in enumerate(raw[0]):
                y=labels['state'][j,0].numpy()
                valid=bool(labels['valid'][j,0])
                maps=labels['maps'][j].numpy()
                core=maps[:,0].astype(bool)&valid
                save(path/f'{f.index}.json',dict(frame=f.frame,truth=masks(core,maps[:,1:].astype(bool),y),pred=masks(core,chart[j],pred[j])))
                rows.append(dict(tag=tag,frame=f.frame,index=f.index,fresh=fresh_points(f),valid=valid))
                for k in ('front','left','right','rear'):
                    shutil.copyfile(Path(e['folder'])/clip.files[f.index][k],cams/f'{f.frame}-{k}.jpg')
            del v,out
        print('paired V1.11',tag,len(rows))
    save(folder/'frames.json',rows)


if __name__=='__main__':run()
