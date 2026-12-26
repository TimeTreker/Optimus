"""Search all held-out clips for independent positives, without seeing any predictions."""
from labels_acs_v112 import *


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    groups,dev=datasets()
    inputs=read(ROOT/'manifest.json')['dev']
    assert len(inputs)==43 and sum(e['n'] for e in inputs)==9598
    assert set(e['sha'] for e in inputs).isdisjoint(e['sha'] for group in groups for e in group)
    counts={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for e,c in zip(inputs,pool.map(run,inputs)):
            counts[e['tag']]=c
    total=dict(sum(map(Counter,counts.values()),Counter()))
    print(total,[k for k,v in counts.items() if v.get('confirmed')])
    save(WEB/'independent.json',dict(counts=total,clips=counts))
