"""CPU preflight. Check clock alignment, group boundaries and a real next-group batch."""
from multiprocessing import get_context
import numpy as np
import torch
import cv2
from acs_v15 import cached
from acs_v16 import load_model
from train_acs_v16_full import (FIRST, ROOT, WEB, inputs, protocol, validate, grouped_order, read,
    evaluate, Stream, attach, check_cursor, signature, verify_first, save, mark, summary)


def packet(entry):
    frame,cap,packets=cached(entry['tag'],entry['sha'])
    with np.load(ROOT/'ego'/(entry['sha']+'.npz'),allow_pickle=False) as z:
        assert np.array_equal(z['frame'],frame) and np.array_equal(z['times'],cap)
    assert packets[0] is None and len(packets)==entry['n']
    return sum(x is not None for x in packets)


def run():
    inputs()
    m=read(ROOT/'manifest.json')
    index=validate(m,read(WEB/'groups-10k.json'))
    jobs,groups=grouped_order(m,index,1)
    bounds=np.cumsum([g['frames'] for g in groups]).tolist()
    torch.set_num_threads(1)
    with get_context('fork').Pool(10) as pool:
        counts=pool.map(packet,jobs+m['dev'])
    assert sum(counts[:1811])==read(WEB/'coverage.json')['train']['location']
    assert sum(counts[1811:])==9555
    print('PACKETS',len(jobs),sum(counts[:1811]),flush=True)
    protocol()
    cursor=0
    for g in groups:
        cursor+=len(g['tags'])
        n=bounds[g['id']-1]
        s=dict(arch='ACS-BEV-V1.6',epoch=1,stage=1,closed=g['id'],slot=cursor,offset=0,
               total=444877,trained=n,frames=n,groups=dict(scale=n))
        check_cursor(s,jobs,bounds)
    assert cursor==1811
    print('CURSORS',cursor,bounds[-1])
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    ck=torch.load(FIRST/'latest.pt',weights_only=True,map_location='cpu')
    if ck['progress']['trained']==10000:
        verify_first(ck,signature(),index)
    else:
        spec=signature()
        for k,v in ck['source'].items():
            if k!=str(ROOT/'catalog.json'):
                assert spec[k]==v,k
    del ck
    net,step,n=load_model(FIRST/'latest.pt',True)
    e=jobs[len(groups[0]['tags'])]
    raw=Stream(e,1).window(0,3,True)[0]
    attach(e,raw)
    assert raw[0][0].reset and raw[0][0].local_prior is None
    score,rows=evaluate(net,m['dev'],index,lambda *a,**k:None,lambda:None,device='cpu',limit=3)
    assert len(rows)==3 and score['n']==3
    print('PASS',e['tag'],step,n,score['lanes'])
    save(WEB/'checks.json',dict(train=444877,clips=1811,dev=9598,groups=45,first_new=e['tag'],
                                training_packets=sum(counts[:1811]),dev_packets=sum(counts[1811:])))


if __name__=='__main__':
    run()
