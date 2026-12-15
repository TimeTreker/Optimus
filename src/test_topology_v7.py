"""Causal recovery, evidence protection, unsupported samples and resets."""
import copy

import numpy as np
from test_topology_v6 import tests as previous
from test_topology_v5 import lane
from diagnose_topology_v7 import load_model
from recovery_topology import RecoveryTopology, RecoveryReadout, RecoveryGeometry
from point_topology import PointTopology


def tests():
    previous()
    field = np.zeros((5,64,64),'f4')
    field[1] = 1
    hidden = np.zeros_like(field)
    hidden[0] = 1
    dt = [.1,0.,0.,0.]
    raw = dict(lanes=[lane(1,1,8),lane(2,8.1,14)],successors=[{'from':1,'to':2,'confidence':.9}])
    point = load_model()
    model = RecoveryReadout(point,RecoveryGeometry(point.base))
    stream = RecoveryTopology({},model)
    control = PointTopology({},point)
    for i in range(10):
        assert stream.step(dt,field,raw)==control.step(dt,field,raw)
        assert not stream.reentry.weight
    for i in range(19):
        # Automatic visibility from sensor evidence, without an injected clock flag.
        g = stream.step(dt,hidden,raw)
        assert g==control.step(dt,hidden,raw) and not stream.reentry.weight
    assert not g['lanes']
    a = stream.step(dt,field,raw)
    b = control.step(dt,field,raw)
    assert a['lanes']==b['lanes'] and stream.reentry.weight==1.
    shifted = copy.deepcopy(raw)
    for k in ('center','left','right'):
        for q in shifted['lanes'][0][k]:
            q[1] += .24
    weights = []
    for i in range(16):
        a = stream.step(dt,field,shifted)
        b = control.step(dt,field,shifted)
        weights.append(stream.reentry.weight)
        if i==0:
            assert np.abs(stream.direct).max()>0
        assert a['successors']==b['successors']
        assert stream.memory.tracks.state==control.memory.tracks.state
        assert all(l.get('shift_m',0)<.60001 for l in a['lanes'])
    assert weights==sorted(weights,reverse=True) and 0<weights[10]<1 and a==b
    for i in range(18):
        stream.step(dt,hidden,raw)
    stream.step(dt,field,raw)
    assert stream.reentry.weight
    stream.step([.1,5.,0.,0.],field,raw)
    assert not stream.reentry.weight
    for i in range(4):
        stream.step(dt,hidden,raw)
    stream.step(dt,field,raw)
    assert not stream.reentry.weight
    check_variants(model,dt,field,raw,hidden,shifted)
    print('PASS reappearance, fade, no writeback, motion reset and short gap')


def check_variants(model,dt,field,raw,hidden,shifted):
    from audit_topology_v7 import VARIANTS
    from recovery_topology import fuse
    stream = RecoveryTopology({},model)
    stream.step(dt,field,raw)
    for _ in range(17):
        stream.step(dt,hidden,raw)
    stream.step(dt,field,raw)
    p = stream.observe(dt,field,shifted)
    assert stream.reentry.weight==1
    p.x[0,48] = p.history_weight[0,0] = 0
    pred = stream.model.predict(p)
    est = model.estimate(p,stream.direct)
    for method in VARIANTS:
        result = fuse(p,pred,.7,stream.direct,est,method)
        for a,b in zip(result['lanes'],p.graph['lanes'],strict=True):
            for key in ('center','left','right'):
                assert a[key][0]==b[key][0] or a['id']!=p.graph['lanes'][0]['id']
            assert np.linalg.norm(np.subtract(a['center'],b['center']),axis=-1).max()<=.60001
    print('PASS',len(VARIANTS),'recovery variants: support, decay, displacement cap')
