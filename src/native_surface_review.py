"""Early smoke test from actual GPU surface argmax. Do not use for a pass."""
import base64
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from acs_v12_review import png
from acs_road_metrics import count,measures
from acs_v12_labels import Stream
from acs_staged import ROOT,WEB,read


def decode(row):
    p=cv2.imdecode(np.frombuffer(base64.b64decode(row['state']),dtype=np.uint8),0)
    assert p.shape==(200,100)
    assert (p%70==0).all() and p.max()<=210
    return (p[::-1,::-1]//70).reshape(-1)


def audit(groups):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    m=read(ROOT/'manifest.json')
    summaries={g:{v:Counter() for v in ('18','19')} for g in groups}
    images={}
    n=0
    for tag,limit in [('dev-212',221),('dev-691',30)]:
        entry=next(e for e in m['dev'] if e['tag']==tag)
        clip=Stream(entry,0)
        for a in range(0,limit,10):
            b=min(limit,a+10)
            labels=clip.supervision.batch(a,b)
            for j,f in enumerate(clip.steps[a:b]):
                valid=bool(labels['valid'][j,0])
                n+=int(valid)
                core=labels['maps'][j,:,0].numpy().astype(bool)
                truth=labels['state'][j,0].numpy()
                for g in groups:
                    for k,v in enumerate(('18','19')):
                        row=read(WEB/'cases'/str(g)/tag/f'{k}-{f.index}.json')
                        assert row['frame']==f.frame
                        c=summaries[g][v]
                        if valid:c.update(count(truth,decode(row),core))
                        raw=cv2.imdecode(np.frombuffer(base64.b64decode(row['road']),dtype=np.uint8),0)[::-1,::-1].reshape(-1)
                        gt=labels['maps'][j,:,1].numpy().astype(bool)&core
                        pred=(raw>=128)&core
                        bits=gt.astype('u1')+2*(raw>=128).astype('u1')+4*core.astype('u1')*int(valid)
                        images.setdefault(f'early-area{v}-g{g}-{tag}',{})[str(f.frame)]=dict(mask=png(bits),gt=int(gt.sum()),
                            pred=int(pred.sum()),tp=int((gt&pred).sum()),union=int((gt|pred).sum()),valid=valid)
                        if valid:c.update(n=1,roadgt=int(gt.sum()),roadpred=int(pred.sum()),roadtp=int((gt&pred).sum()),
                            roadunion=int((gt|pred).sum()),uncertain=int(((raw==127)&core).sum()))
    return dict(n=n,images=images,groups={g:{v:dict(measures(c),ambiguous=c['uncertain']) for v,c in pair.items()} for g,pair in summaries.items()})


if __name__=='__main__':print(json.dumps(audit([int(g) for g in sys.argv[1:]]),allow_nan=False))
