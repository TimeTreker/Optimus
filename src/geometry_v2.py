"""Controlled offline comparisons on the immutable 50-clip Town15 manifest."""
import sys,time,multiprocessing as mp,gzip,json
from pathlib import Path
import numpy as np
from check_location import (init,b,src,load_clip,OUT,SCENES,START,END,TIMES,read,atomic_json,ROOT,digest,SD,
                            LaneGraphMetrics,graph_data,aggregate,request,translated,rotation,metric,pack_topology)
from local_map_memory import MapMemory
from topology_memory import topology_layer
OLD=Path('/baseline')
def probe_one(c):
    raw=load_clip(c)
    state=MapMemory(b.meta['cuts'])
    values=[]
    pos=np.zeros(2);yaw=0.
    for j,(_,graph) in enumerate(raw[:40]):
        i=c*100+j
        if j<30:
            current=state.update(state.read(b.steps[i]),[],graph)
            if j not in (9,19,29):continue
            lanes=current.lanes
        else:
            dt,dx,dy,w=b.steps[i]
            co,si=np.cos(yaw),np.sin(yaw)
            pos+=np.array([dx,dy])@np.array([[co,si],[-si,co]])
            yaw+=w
            if j!=39:continue
            co,si=np.cos(yaw),np.sin(yaw)
            lanes=[dict(l,center=(np.asarray(l['center'])-pos)@np.array([[co,-si],[si,co]])) for l in lanes]
        _,target=b.data.references(i)
        ref=target['center'].numpy()
        for l in lanes:
            p=np.array(l['center'])
            dist=np.linalg.norm(p[None]-ref,axis=-1).mean(-1).min(initial=100.)
            values.append([j,l['confidence'],l['support'],l['age'],np.linalg.norm(np.diff(p,axis=0),axis=1).sum(),dist])
    return values

def probe():
    with mp.get_context('fork').Pool(8,initializer=init) as pool:
        v=np.array(sum(pool.map(probe_one,range(50)),[]))
    for j in [29,39]:
        a=v[(v[:,0]==j)&(v[:,3]==0)]
        for lo,hi in zip([0,.5,.65,.75,.85,.95],[.5,.65,.75,.85,.95,1.01]):
            z=a[(a[:,1]>=lo)&(a[:,1]<hi)]
            print(j,lo,len(z),int((z[:,5]<=1).sum()),int(((z[:,5]<=1)&(z[:,2]>=2)).sum()),flush=True)
        print('support',[(s,len(a[a[:,2]>=s]),int(((a[:,2]>=s)&(a[:,5]<=1)).sum())) for s in (1,2,3,5,10)])
    np.save(OUT/'diagnosis.npy',v)

if __name__=='__main__':
    if sys.argv[1]=='probe':probe()
    elif sys.argv[1]=='bench':
        from bench_location import bench
        bench()
    elif sys.argv[1]=='audit':
        from audit_geo2 import run
        run()
    else:
        from test_geo2 import checks
        checks()
