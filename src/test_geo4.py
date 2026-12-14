"""Geometry and provenance regressions for the causal map."""
import numpy as np
from keyframe_memory import KeyframeMemory,extend_observed,paths,fit_paths,chains,select
from test_geo3 import lane,step,run as earlier

def main():
    earlier()
    ref=paths([lane(1,-3,9)])[0]
    a=paths([lane(3,-3,11,.04),lane(1,-3,11.15,.12)])
    z,d=extend_observed(ref,a,1)
    assert 1.8<d<2.2 and abs(z[0,-1,0]-11)<.1
    bad=[lane(1,14,16),lane(1,-3,14,3.4),lane(1,11,-3),lane(1,-3,12)]
    for other in bad:
        assert not extend_observed(ref,paths([lane(1,-3,11),other]),1)[1]
    assert not extend_observed(ref,a[:1],1)[1]
    noisy=ref.copy();noisy[0,5,1]=.55
    combined=np.stack([ref,ref,ref[:,::-1],ref+[0.,3.5]])
    fit,count,accepted,valid=fit_paths(noisy[None],combined,np.zeros(4,int),np.ones(4))
    assert valid[0] and accepted.tolist()==[True,True,False,False] and count[0]==2
    assert abs(fit[0,0,5,1])<.45
    m=KeyframeMemory({});n=KeyframeMemory({})
    road=dict(id=7,points=[[0.,0.],[19.,0.]],successors=[])
    for j in range(18):
        g=dict(lanes=[lane(40-j,-4,14,.04*(-1)**j)],successors=[])
        out=step(m,g)
        assert out==step(n,g,sd=[road])
    assert out['lanes'][0]['keys']>=4 and len(m.survey.frames)<=8
    assert len({float(t) for t,*_ in m.survey.frames})==len(m.survey.frames)
    assert all(abs(abs(float(p[0,0,5,1]))-.04)<1.e-6 for _,_,p,_ in m.survey.frames)
    initial=len(m.survey.frames)
    for j in range(16):
        t=step(m,g,True)
        assert len(m.survey.frames)<=initial
        if j<15:
            assert all(l['source']=='history' and l['support']==18 for l in t['lanes'])
    assert not m.survey.frames and not t['lanes']
    step(m,g)
    assert not step(m,g,True,dt=0.)['lanes'] and not m.survey.frames
    lane_graph=dict(lanes=[lane(1,-3.,4.),lane(2,4.2,9.)],successors=[{'from':1,'to':2,'confidence':.95}])
    a=KeyframeMemory({})
    for j in range(8):
        out=step(a,lane_graph)
        if j<2:assert not out['chains']
    assert out['chains'][0]['ids']==[1,2] and len(out['chains'][0]['center'])==23
    weak=[dict(out['lanes'][0],id=i,age=.3,sigma_m=.99) for i in (1,2,3)]
    g=dict(lanes=weak,successors=out['successors'])
    assert not select(g,.48,retain_fresh=True)['lanes']
    protected=select(g,.48,retain_fresh=True,protect_links=True)
    assert [l['id'] for l in protected['lanes']]==[1,2] and protected['successors']==out['successors']
    assert not chains(out,[(0,{(1,2),(1,3)}),(.2,{(1,2),(1,3)})])
    assert not chains(out,[(0,{(1,2),(3,2)}),(.2,{(1,2),(3,2)})])
    for bad in (lane(2,5.,12),lane(2,4.,-3.),lane(2,4.,9.,3.)):
        g=dict(out,lanes=[out['lanes'][0],dict(out['lanes'][1],**bad)])
        assert not chains(g,a.survey.votes)
    print('V4 PASS: raw-only keys, SD isolation, physical expiry, identity, forks, opposition, no gap bridging, bounded fit')
if __name__=='__main__':main()
