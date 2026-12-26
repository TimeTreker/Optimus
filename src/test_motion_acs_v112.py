"""Deterministic moving-object control. Independent of real-case scores."""
from types import SimpleNamespace
from collections import Counter
import torch
import numpy as np
from acs_staged import ROOT,WEB,save
from acs_v112 import load_low
from motion_acs_v112 import Motion,bins,warp
from acs_v111_bridge import Bridge
from acs_native_stream import relative


def frame(i,active=True,reset=False):
    t=100000*i
    pose=(i*.35,.03*i,.018*i)
    f=SimpleNamespace(frame=i,index=i,cap=t,deadline=t+75000,pose=pose,reset=reset,writes=[])
    if active:
        e=SimpleNamespace(source=4,index=i,cap=t,pose=pose)
        f.writes=[SimpleNamespace(items=[e],cutoff=t+500,published=t+25000)]
    return f


def trial(net,speed,height,seed,kind):
    rng=np.random.default_rng(seed)
    road=np.ones(20000,bool)
    free=np.ones(20000,'u1')
    engine=Motion(net)
    base=Bridge()
    ground=np.array([[x,y,0.] for x in np.arange(0.,16.,.24) for y in np.arange(-7.,7.,.24)])
    center=np.array([7.,-2.])+rng.uniform(-.5,.5,2)
    obj=np.array([[x,y,height] for x in [-.23,0.,.23] for y in [-.29,-.1,.11,.28]])
    for i in range(4):
        f=frame(i,i!=3)
        objxy=obj[:,:2]+center+np.array([0.,speed*.1*i])
        if kind=='stop' and i>=2:objxy[:,1]-=speed*.1*(i-1)
        target=warp(objxy,relative(f.pose,(0.,0.,0.)))
        if i<3:
            obs=np.column_stack([objxy+rng.normal(0,.015,size=objxy.shape),obj[:,2]+rng.normal(0,.008,len(obj))])
            world=np.vstack([ground,obs])
            world[:,:2]=warp(world[:,:2],relative(f.pose,(0.,0.,0.)))
            points=torch.tensor(world/[60.,20.,3.],dtype=torch.float32)
        else:points=None
        _,static,dynamic,h=engine.update(f,points,road,free)
        before,_=base.update(f,points,road,free)
    gt=np.unique(bins(target))
    counts=Counter(n=len(gt),tracks=len(h['tracks']),cases=1)
    for name,p in [('v111',before),('rigid',static),('motion',dynamic)]:
        tp=int((p[gt]==2).sum())
        counts.update({name:tp,name+'_fp':int((p==2).sum())-tp})
    assert (engine.update(frame(4,False),None,road,free)[2]==1).all()
    return counts


def run():
    torch.set_num_threads(1)
    net=load_low(ROOT/'groups/group-004.pt')
    results={}
    for name,s,h,kind in [('static',0.,.55,'normal'),('low',5.,.25,'normal'),('moving',6.,.55,'normal'),
                           ('fast',10.,.65,'normal'),('stop',6.,.55,'stop')]:
        results[name]=sum((trial(net,s,h,seed,kind) for seed in range(20)),Counter())
        print(name,results[name])
    assert not results['static']['tracks'] and not results['stop']['tracks']
    road=np.ones(20000,bool)
    state=np.ones(20000,'u1')
    q=Motion(net)
    q.update(frame(0),torch.empty(0,3),road,state)
    assert not q.update(frame(1,False,True),None,road,state)[3]
    q.update(frame(2),torch.empty(0,3),road,state)
    assert not q.update(frame(4,False),None,road,state)[3]
    save(WEB/'motion-surface.json',results)


if __name__=='__main__':run()
