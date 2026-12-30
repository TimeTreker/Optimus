"""Offline distribution and teacher audit. No data-dependent inference thresholds."""
import torch
import numpy as np
from data_acs_v154 import OUT, WEB, OLD, read, clips
from train_acs_v154 import old_data
from route_acs_v153 import atomic

torch.set_num_threads(4)
def stats(d):
    keep=d['valid'][:,1]
    still=keep&(d['ego'][:,0]*12<.05)
    stopped=still&(d['y'][:,1,0]<.35)
    end=(d['route'][...,7]>0).any(1)
    ok=d["ego"][:,3]>.5
    return dict(valid_flag=[[int((still&mask).sum()),int((stopped&mask).sum())] for mask in (~ok,ok)],n=len(keep),valid=int(keep.sum()),still=int(still.sum()),short=int(stopped.sum()),
                short_end=int((stopped&end).sum()),launch=int((still&~stopped).sum()),
                launch_end=int((still&~stopped&end).sum()))


def main():
    old=list(old_data())
    result=dict(rehearsal=stats({k:torch.cat([d[k] for d in old]) for k in ('ego','valid','route','y')}))
    print(result)
    for mode in ('laser','rgb'):
        if not (WEB/(mode+'.json')).exists():
            continue
        sample=read(WEB/(mode+'.json'))['records']
        if len(sample)!=40:
            continue
        parts=[]
        for c in clips(mode,'train'):
            steps=c.steps[:36]
            parts.append(dict(ego=torch.tensor([(*f.ego,*f.motion) for f in steps]),
                        route=torch.tensor(np.stack([f.road for f in steps])),
                        y=torch.from_numpy(c.labels[:36]),valid=torch.from_numpy(c.valid[:36])))
        new=stats({k:torch.cat([d[k] for d in parts]) for k in parts[0]})
        recover=[r for r in sample if r['variant']=='recover' and r['valid']]
        new.update(frames=sum(r['n'] for r in sample),clips=len(sample),eligible=sum(r['valid'] for r in sample),
                   recover_start=float(np.mean([abs(r['start']) for r in recover])),
                   recover_late=float(np.mean([r['late'] for r in recover])),
                   better=sum(abs(r['start'])>r['late'] for r in recover),recover=len(recover))
        result[mode]=new
        print(mode,new)
    atomic(WEB/'audit.json',result)

if __name__=='__main__':
    main()
