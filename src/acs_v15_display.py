"""Local evidence and spatial SD tokens shown exactly as the model receives them."""
import base64
from pathlib import Path
from collections import Counter
import numpy as np
from acs_v12_review import encode, map_score, png, tracks
from acs_native_data import VIEWS


def context(f):
    p=f.local_prior
    if p is None:
        return None
    return dict(sigma=p.sigma,source=p.source,age=(f.deadline-p.cap)*1.e-3,
                shift=p.quality[0,:2].tolist(),tiles=p.road.numpy().round(4).tolist())


def pack(net,out,labels,raw,clip,with_camera):
    images=encode(out)
    for j,f in enumerate(raw[0]):
        lanes,links,_=tracks(net,out,j)
        stats=Counter()
        map_score(stats,lanes,links,labels,j)
        row=images[j]
        row.update(frame=f.frame,lanes=lanes.round(3).tolist(),links=links,stats=dict(stats),
                   road=png(out['chart'][j,:,0].sigmoid().cpu().numpy()*255),
                   dynamic=png(out['flow'][j,:,0].sigmoid().cpu().numpy()*255))
        if with_camera:
            paths=clip.files[f.index]
            cams={k:base64.b64encode((Path(clip.e['folder'])/paths[k]).read_bytes()).decode() for k in VIEWS}
            row.update(cams=cams,speed=f.ego[0]*12,truth=labels['centers'][j,labels['mask'][j]].numpy().round(3).tolist(),
                       prior=context(f))
    return images
