"""Causality, masks, motion, provenance and expiry checks. No maps or labels."""
import copy
import numpy as np
import torch
from temporal_topology import TemporalTopology,TopologyHead,correct,SHIFT_M


def lane(uid,a,b):
    p = np.linspace([a,0],[b,0],12)
    return dict(id=uid,confidence=.93,center=p.tolist(),left=(p-[0,1.6]).tolist(),
                right=(p+[0,1.6]).tolist())


def tests():
    field = np.zeros((5,64,64),'f4')
    field[1] = 1.
    hidden = np.zeros_like(field)
    hidden[2] = 1.
    empty = dict(lanes=[],successors=[])
    raw = dict(lanes=[lane(10,1,6),lane(15,6.1,12)],
               successors=[{'from':10,'to':15,'confidence':.94}])
    bare = dict(raw,successors=[])
    dt = [.1,0.,0.,0.]
    s = TemporalTopology({})
    first = s.observe(dt,field,raw)
    assert not first.history_weight.any() and not first.vote_weight.any()
    second = s.observe(dt,field,bare)
    assert not len(second.pair)
    s.observe(dt,field,raw)
    p = s.observe(dt,field,bare)
    assert p.pair.tolist()==[[0,1]] and p.vote_weight[0]>0 and p.vote_ratio[0]==1.
    head = TopologyHead()
    with torch.no_grad():
        head.link[-1].bias.fill_(15.)
        head.lane[-1].bias[1:].fill_(9.)
    before = copy.deepcopy(s.memory.tracks.state)
    result = correct(head,p)
    assert s.memory.tracks.state==before
    assert len(result['successors'])==1 and result['successors'][0]['source']=='history'
    assert result['successors'][0]['age']>0 and all(v['shift_m']<=SHIFT_M+1.e-6 for v in result['lanes'])
    try:
        s.step(dt,field,result)
    except ValueError:
        pass
    else:
        raise AssertionError('temporal readout re-ingested')
    for i in range(16):
        g = s.step(dt,hidden,raw)
        assert all(l['age']>.09+i*.1 and l['support']==4 for l in g['lanes'])
    assert not g['lanes'] and not s.memory.survey.frames
    s.step(dt,field,raw)
    rotated = s.step([.1,1.,0.,.2],hidden,empty)
    q = s.memory.survey.frames[0][2][0,0]
    assert np.allclose(q[-1],[5*np.cos(.2),-5*np.sin(.2)]) and not rotated['lanes']
    for step in ([0.,0,0,0],[.4,0,0,0],[.1,5,0,0],[.1,0,0,.9],[.1,np.nan,0,0]):
        s.step(dt,field,raw)
        assert not s.step(step,field,empty)['lanes'] and not s.memory.survey.frames
    partial = field.copy()
    partial[2,:,32] = 1
    partial[2,:24] = 0
    s.step(dt,partial,raw)
    assert not any(links for _,links in s.memory.survey.votes)
    print('PASS prior-only directed votes, cold start, masks, no refresh, expiry, odometry, reset, bounded readout')
