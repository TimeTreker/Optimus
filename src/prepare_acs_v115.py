"""Quick browser index. Old model outputs always come from read-only mounts."""
from pathlib import Path
import sys
import torch
from evaluate_acs_v115 import WEB,ROOT,OLD,read,save,aggregate,paired,export,checkpoint


def baseline():
    s=read(OLD/'metrics.json')
    block=read(OLD.parent/'final.json')
    out={k:dict(previous=s[k]['trial'],frozen=s[k]['frozen']) for k in ('quick','positive','repeated','new')}
    out['clips']=block['clips']
    save(WEB/'baseline.json',out)


def preview():
    torch.set_num_threads(8)
    m=read(ROOT/'manifest.json')
    net,n=checkpoint(ROOT/'latest.pt')
    folder=WEB/'preview'
    rows=[]
    for split,tag,limit in [('quick','dev-26',10),('positive','dev-772',90)]:
        entry=next(e for e in m['dev'] if e['tag']==tag)
        for r,d in paired(net,'cpu',entry,split,limit=limit):
            rows.append(export(folder,entry,split,r,d))
            if len(rows)%10==0:
                save(folder/'index.json',rows)
                save(WEB/'preview.json',dict(trained=n,frames=len(rows),metrics=aggregate(rows)))
                print('preview',n,len(rows),flush=True)


if __name__=='__main__':
    if 'preview' in sys.argv:preview()
    else:baseline()
