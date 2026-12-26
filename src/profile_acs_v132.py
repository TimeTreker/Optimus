"""CPU operator census on one full time window. No updates or device timing."""
from collections import Counter
import cv2
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from acs_v17 import attach_packet
from test_acs_v132 import PUBLIC, dataset, chronology, setup, save
from delay_acs_v132 import DelayStream, amp, loss_for


class Census(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.phase='forward'
        self.counts={k:Counter() for k in ('forward','loss','backward')}

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.counts[self.phase][str(func)]+=1
        return func(*args,**(kwargs or {}))


def main():
    torch.set_num_threads(8)
    cv2.setNumThreads(1)
    m,db,ix=dataset()
    _,e,epoch,a,b=chronology(ix['groups'][0],db,ix)[0][0]
    batch=DelayStream(e,epoch).training_window(a,b)
    raw,_,_,_,target=batch
    attach_packet(e,raw)
    model=setup('cpu')
    census=Census()
    stats=dict(frames=b-a,tag=e['tag'],writes=sum(len(f.writes) for f in raw[0]),
               images=len(raw[1]),scans=len(raw[2]))
    print(stats,flush=True)
    with census:
        with amp('cpu'):
            out=model(raw)
            census.phase='loss'
            loss,_,_=loss_for(e,raw,out,target)
        census.phase='backward'
        loss.backward()
    stats['operators']=census.counts
    for phase,ct in census.counts.items():
        print(phase,sum(ct.values()),{k:v for k,v in ct.items() if any(t in k for t in
              ('local_scalar_dense','nonzero','_unique','index.Tensor','index_put','scatter_add'))})
    save(PUBLIC/'operators-cpu.json',stats)


if __name__=='__main__':
    main()
