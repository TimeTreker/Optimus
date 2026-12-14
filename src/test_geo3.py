"""Unit checks for identity, uncertainty, expiry and isolation of the synthetic SD layer."""
import numpy as np
from vector_memory import VectorMemory,associate
from test_geo2 import checks
def lane(i,a,b,y=0.,conf=.95):
    p=np.linspace([a,y],[b,y],12)
    return dict(id=i,center=p.tolist(),left=(p-[0.,1.7]).tolist(),right=(p+[0.,1.7]).tolist(),confidence=conf)
def step(m,g,mask=False,sd=(),dt=.1):
    field=np.zeros((5,64,64),'f4')
    field[0 if mask else 1]=1.
    prior=m.read([dt,0.,0.,0.],sd,field,g,occluded=np.full((64,64),mask))
    m.update(prior,[],g)
    return m.topology
def run():
    checks()
    # A truncated endpoint moves inwards as the car advances. Do not turn it
    # into a new junction. The visible fragment is retained outside the graph.
    for lock in (False,True):
        s=VectorMemory({},stable=lock)
        graph=dict(lanes=[lane(3,3,27.9)],successors=[])
        for j in range(7):step(s,graph)
        blank=np.zeros((5,64,64),'f4');blank[0]=1
        for j in range(10):
            earlier=s.read([.1,.42,0,0],[],blank,graph,occluded=np.ones((64,64),bool))
            out=s.update(earlier,[],graph)
        assert not out.lanes and not out.successors
        assert len(s.topology['fragments'])==1
        part=s.topology['fragments'][0]
        assert part['source']=='fragment' and abs(part['center'][-1][0]-23.7)<.01
    a=lane(2,-5,4);b=lane(3,4,13);back=lane(4,4,-5)
    assert not associate([a],[dict(back,age=.1)])
    m=VectorMemory({});n=VectorMemory({})
    road=dict(id=7,points=[[0.,0.],[19.,0.]],successors=[])
    for j in range(8):
        ids=[j*2,j*2+1]
        obs=[lane(ids[0],-5,4,(j%2)*.18),lane(ids[1],4,13)]
        g=dict(lanes=obs[::-1] if j%2 else obs,successors=[{'from':ids[0],'to':ids[1],'confidence':.91}])
        t=step(m,g)
        assert t==step(n,g,sd=[road])
        assert len(t['lanes'])==2 and len(t['successors'])==1
        assert t['successors'][0]['from']==1 and t['successors'][0]['to']==2
        assert all(l['support']==j+1 for l in t['lanes'])
    assert 0<next(l for l in t['lanes'] if l['id']==1)['center'][6][1]<.18
    previous=t['lanes'][0]
    for j in range(15):
        out=step(m,g,True)
        cur=out['lanes'][0]
        assert cur['source']=='history' and cur['support']==8 and cur['sigma_m']>=previous['sigma_m']
        assert cur['confidence']<previous['confidence'] and cur['age']>previous['age']
        previous=cur
    expired=step(m,g,True)
    assert not expired['lanes'] and not expired['successors']
    assert all(v['support']==1 for v in step(m,g)['lanes'])
    assert not step(m,g,True,dt=.5)['lanes']
    assert not m.navigation_hint['valid']
    fake=dict(lanes=[dict(a,source='history')],successors=[])
    try:step(m,fake)
    except ValueError:pass
    else:raise AssertionError('feedback entered measurement state')
    print('PASS V3: direction, query permutations, edge identity, smoothing, uncertainty growth, expiry, reset, independent SD/measurement graphs')
