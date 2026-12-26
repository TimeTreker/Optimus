"""Replay the exact V1.11 perturbations through both models; no state carry from a perturbation."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from stress_acs_v111 import propose,perturb,Stream,read,save,attach,amp,ROOT,WEB,load_model
from acs_v112 import load_low,delivered,promote,detect
from acs_v111_review import decode


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    src=Path('/v111')
    frozen=read(src/'web/stress.json')
    expected={(row['tag'],row['frame']):row for row in frozen['rows']}
    net,head,_=load_model(src/'groups/group-004.pt','cuda')
    low=load_low(ROOT/'groups/group-004.pt')
    entries={e['tag']:e for e in read(ROOT/'manifest.json')['dev']}
    counts=Counter()
    rows=[]
    for tag in read(WEB/'groups-10k.json')['quick']:
        state=None
        clip=Stream(entries[tag],0)
        for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
            if (ROOT/'yield-request').exists():raise SystemExit(75)
            attach(entries[tag],raw)
            item=propose(clip,raw)
            if item is not None:
                j,f,scan,index,keys=item
                original=expected.get((tag,f.frame))
                if original:
                    use=np.asarray(original['cells'])
                    assert np.isin(use,keys).all()
                    row=dict(tag=tag,frame=f.frame,n=len(use))
                    for cm in (0,10,35,60):
                        variant=perturb(raw,item,.01*cm)
                        if cm==0:
                            x=decode(read(src/'web/scaled4'/tag/f'{f.index}.json')['pred'])
                            old=x&3
                            road=(x&4)>0
                        else:
                            with amp('cuda'):
                                out=net(variant,state)
                                proposal=head(out)
                            old=proposal['surface'][j].argmax(-1).cpu().numpy().astype('u1')
                            road=(proposal['chart'][j,:,0]>=0).cpu().numpy()
                            del proposal,out
                        support=detect(low,delivered(f,variant[2][f.index][0]))
                        new,added=promote(old,support,road)
                        for name,arr in [('before',old),('after',new)]:
                            row[name+str(cm)]=int((arr[use]==2).sum())
                            row[name+'free'+str(cm)]=int((arr[use]==1).sum())
                        assert row['before'+str(cm)]==original['trial'+str(cm)],(row,original)
                    counts.update({k:v for k,v in row.items() if k not in ('tag','frame')})
                    rows.append(row)
            with amp('cuda'):
                state=net(raw,state)['state']
            save(WEB/'stress-progress.json',dict(windows=len(rows),tag=tag))
        print(tag,counts)
    assert len(rows)==len(expected)==92 and counts['n']==479
    save(WEB/'stress.json',dict(counts=counts,rows=rows))


if __name__=='__main__':run()
