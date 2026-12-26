"""Exact scores and head outputs of the lanes published by both versions."""
import torch
from acs_v15_display import pack as original, context
from acs_v16 import ExtentField


def pack(net,out,labels,raw,clip,with_camera):
    rows=original(net,out,labels,raw,clip,with_camera)
    for j,r in enumerate(rows):
        s=out['score'][j].sigmoid()
        slots=torch.where(s>=.35)[0]
        assert len(slots)==len(r['lanes'])
        r['probability']=s[slots].tolist()
        if isinstance(net.lanes,ExtentField):
            tile=out['tile'][j:j+1]
            r.update(quality=tile[0,:,-8:].flatten()[slots].sigmoid().tolist(),
                     existence=net.lanes.publish(tile,False)[0,slots].sigmoid().tolist(),
                     extent=net.lanes.geometry(tile,slots[None])['length'][0].tolist() if len(slots) else [])
    return rows
