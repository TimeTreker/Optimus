"""Offline invariants for independent calibration, history masks and cold start."""
import copy
import numpy as np
from point_topology import Predictions,render,BLOCKED,AGE
from temporal_topology import TemporalTopology
from test_topology_v5 import lane,tests as earlier


def tests():
    earlier()
    s = TemporalTopology({})
    raw = dict(lanes=[lane(1,1,9),lane(3,9.1,14),lane(6,16,22)],
               successors=[{'from':1,'to':3,'confidence':.95}])
    field = np.zeros((5,64,64),'f4')
    field[1] = 1
    for _ in range(6):
        s.observe([.1,0,0,0],field,raw)
    blocked = np.ones((64,64),bool)
    p = s.observe([.1,0,0,0],field,dict(lanes=[],successors=[]),occluded=blocked)
    before = copy.deepcopy(s.memory.tracks.state)
    assert p.history_weight.any(1).all() and (p.x[:,AGE]>0).all() and (p.x[:,BLOCKED]==1).all()
    delta = np.full((3,12,2),.12)
    pred = Predictions(np.zeros(3),np.array([0.,0.,.8]),delta,delta,np.ones(len(p.pair)))
    p.history_weight[0,0] = 0
    held = render(p,pred)
    assert len(held['lanes'])==3 and all(l['held'] for l in held['lanes'])
    moved = render(p,pred,guard=False)
    for side in ('center','left','right'):
        assert held['lanes'][0][side]==p.graph['lanes'][0][side]
        assert moved['lanes'][0][side][0]==p.graph['lanes'][0][side][0]
        assert moved['lanes'][0][side][1]!=p.graph['lanes'][0][side][1]
    assert len(moved['lanes'])==3 and len(moved['successors'])==1
    assert len(render(p,pred,guard=False,calibrate=False)['lanes'])==2
    assert s.memory.tracks.state==before
    try:
        s.observe([.1,0,0,0],field,held)
    except ValueError:
        pass
    else:
        raise AssertionError('V6 output re-ingested')
    print('PASS zero-support invariance, connected endpoints, calibrated retention, blocked hold')
