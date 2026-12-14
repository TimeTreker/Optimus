"""Invariant checks for sensor provenance, geometry, reset and confidence."""
import numpy as np
from topology_memory import TopologyMemory,crop_history
from navigation_context import NavigationContext
from geometric_location import ConsensusFilter
from location_service import differences
from sd_local_map import advance

def checks():
    def lane(i,a,b):
        p=np.linspace([a,0],[b,0],12)
        return dict(id=i,age=0.,confidence=.89,support=5,source='sensor',
                    center=p.tolist(),left=(p-[0,2]).tolist(),right=(p+[0,2]).tolist())
    l=lane(3,-11,10)
    e=lane(5,8,32)
    road=dict(id=7,points=[[0.,0.],[19.,0.]],successors=[8,9],trust=.75)
    bad=dict(road,id=8,points=[[19,0],[23,2]],trust=0.)
    second=dict(bad,id=9,trust=.4,successors=[])
    def graph(*lanes):return dict(lanes=list(lanes),successors=[])
    hist=dict(l,age=.2,source='history')
    cut=crop_history(dict(lanes=[hist,dict(e,age=.3,source='history')],successors=[{'from':5,'to':3}]))
    assert not cut['successors'] and cut['lanes'][0]['center'][0][0]==-8.
    assert cut['lanes'][1]['center'][-1][0]==28. and l['center'][0][0]==-11.
    assert not crop_history(graph(dict(lane(1,29,42),age=.2)))['lanes']
    ctx=NavigationContext()
    try:ctx.refresh([road],graph(hist))
    except ValueError:pass
    else:raise AssertionError('history was treated as measurement')
    initial=ctx.refresh([road,bad,second],graph(hist,e))
    assert initial['sd_ids']==[7,9] and initial['successors']==[[0,1]]
    assert len(initial['corridors'])==1 and initial['source']=='navigation_only'
    after=ctx.coast([.1,.5,0,0])
    assert after['sd'][0][0]==[-.5,0.] and after['sd_weight'][0]<.75
    for _ in range(49):after=ctx.coast([.1,.1,0,0])
    assert after['age']==5. and after['valid']
    assert ctx.coast([.1,0,0,0])['source']=='expired'
    ctx.refresh([road],graph(e))
    assert not ctx.coast([.1,6.,0,0])['valid']
    assert differences(graph(hist),[road],[0,0])==dict(local_only=[],direction_conflict=[])
    assert differences(graph(lane(1,18,1)),[road],[0,0])['direction_conflict']==[1]
    assert differences(graph(lane(2,-20,-6)),[road],[0,0])['local_only']==[2]
    record=(0,0,False)
    for _ in range(3):record,state,w=advance(record,-1)
    assert state=='invalidated' and w==0
    record,state,w=advance(record,0)
    assert w==0
    for _ in range(3):record,state,w=advance(record,1)
    assert state=='confirmed' and w>.5
    f=ConsensusFilter()
    f.confirmed=np.array([1.,1.]);f.strength=.8
    assert f.estimate(None,[.1,0,0,0],hold=True).decision=='hold'
    assert f.estimate(None,[0.,0,0,0],hold=True).decision=='off'
    for _ in range(2):
        mem=TopologyMemory({})
        blank=np.zeros((5,64,64),'f4');blank[0]=1
        visible=blank.copy();visible[0]=0;visible[1]=visible[4]=1.
        for j in range(58):
            blocked=j>=6
            prior=mem.read([.1,0,0,0],[road],blank if blocked else visible,graph(e),occluded=np.full((64,64),blocked))
            mem.update(prior,[],graph(e))
            if blocked:assert not any(v['age']==0 for v in mem.topology['lanes'])
            if j==20:assert len(mem.topology['lanes'])==1
            if j>20:assert not mem.topology['lanes']
            if j==55:assert mem.navigation_hint['age']==5.
            if j>55:assert not mem.navigation_hint['valid']
        prior=mem.read([.1,0,0,0],[road],visible,graph(e))
        try:mem.update(prior,[],graph(hist))
        except ValueError:pass
        else:raise AssertionError('inferred lane re-entered the map')
    print('PASS: crop, edge removal, contradiction/recovery, freshness, age, confidence, no self-confirmation, reset, 5 s expiry')
