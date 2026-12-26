"""Segmentation-independent spatial measures. No lane IDs or lane counts."""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree

ORIGIN=np.array([-8.,-16.])
SHAPE=np.array([360,320])
DX=.1
MASK=(np.indices((200,100)).reshape(2,-1).T+.5)*.4-20
NEAR=(MASK[:,0]>=0)&(MASK[:,0]<12)&(np.abs(MASK[:,1])<3)


def support(lines):
    """Split segments on a fixed lattice, deduplicate by cell, retain local tangent."""
    data=np.asarray(lines,dtype=np.float64)
    if not data.size:return np.empty((0,2)),np.empty((0,2))
    a=data[:,:-1].reshape(-1,2)
    d=data[:,1:].reshape(-1,2)-a
    valid=np.linalg.norm(d,axis=1)>1.e-7
    a,d=a[valid],d[valid]
    if not len(d):return np.empty((0,2)),np.empty((0,2))
    unit=(a-ORIGIN)/DX
    delta=d/DX
    ids=np.arange(len(a))
    pts=[np.zeros(len(a)),np.ones(len(a))]
    links=[ids,ids]
    for j in range(2):
        lo=np.minimum(unit[:,j],unit[:,j]+delta[:,j])
        hi=np.maximum(unit[:,j],unit[:,j]+delta[:,j])
        start=np.clip(np.ceil(lo),0,SHAPE[j]+1).astype(int)
        end=np.clip(np.floor(hi)+1,0,SHAPE[j]+1).astype(int)
        count=np.where(np.abs(delta[:,j])>1.e-7,(end-start).clip(min=0),0)
        row=np.repeat(ids,count)
        edge=start[row]+np.arange(len(row))-(np.cumsum(count)-count)[row]
        pts.append((edge-unit[row,j])/delta[row,j])
        links.append(row)
    t,idx=np.concatenate(pts),np.concatenate(links)
    order=np.lexsort((t,idx))
    t,idx=t[order],idx[order]
    keep=(np.diff(t)>1.e-7)&(np.diff(idx)==0)
    j=idx[:-1][keep]
    along=(t[1:]+t[:-1])[keep]*.5
    cells=np.floor(unit[j]+delta[j]*along[:,None]+1.e-8).astype(int)
    inside=((cells>=0)&(cells<SHAPE)).all(1)
    cell,labels=np.unique(cells[inside,0]*SHAPE[1]+cells[inside,1],return_inverse=True)
    direction=(d[j]*np.diff(t)[keep,None])[inside]
    v=np.zeros((len(cell),2))
    np.add.at(v,labels,direction)
    length=np.bincount(labels,weights=np.linalg.norm(direction,axis=1),minlength=len(cell))
    r=np.linalg.norm(v,axis=1)
    v/=np.maximum(r[:,None],1.e-9)
    v[r<.65*length]=0.
    xy=np.stack((cell//SHAPE[1],cell%SHAPE[1]),-1)
    return (xy+.5)*DX+ORIGIN,v


def nearest(x,y):
    if not len(y):
        return np.full(len(x),np.inf),np.zeros(len(x),dtype=int)
    return cKDTree(y).query(x)


def vectors(gt,pred):
    x,u=support(gt)
    y,v=support(pred)
    a,j=nearest(x,y)
    b,_=nearest(y,x)
    hit=a<=.500001
    q,r=u[hit],v[j[hit]]
    clear=(np.linalg.norm(q,axis=1)>.5)&(np.linalg.norm(r,axis=1)>.5)
    deg=np.degrees(np.arccos(np.clip(np.sum(q[clear]*r[clear],axis=1),-1.,1.)))
    return Counter(center_gt=len(x),center_pred=len(y),center_hit=int(hit.sum()),
        center_valid=int((b<=.500001).sum()),degrees=float(deg.sum()),
        directed=int((deg<=15.).sum()),angles=len(deg))


def count(target,pred,core):
    c=Counter()
    mask=core&(target>0)
    for prefix,region in [('all',mask),('near',mask&NEAR)]:
        for name,value in [('free',1),('occupied',2)]:
            t=(target==value)&region
            p=(pred==value)&region
            k=prefix+name
            c[k+'tp']=int((t&p).sum())
            c[k+'gt']=int(t.sum())
            c[k+'union']=int((p|t).sum())
        c[prefix+'false_free']=int(((target==2)&(pred==1)&region).sum())
        c[prefix+'unknown']=int(((pred==0)&region).sum())
        c[prefix+'observed']=int(region.sum())
        c[prefix+'total']=int((core&(NEAR if prefix=='near' else True)).sum())
    return c


def evaluate(chart,pred,maps,state,truth,lines):
    core=maps[:,0].astype(bool)
    c=count(state,pred,core)
    for k,name in enumerate(['road','boundary','divider']):
        t=maps[:,k+1].astype(bool)&core
        p=chart[:,k].astype(bool)&core
        c[name+'gt']=int(t.sum())
        c[name+'pred']=int(p.sum())
        c[name+'tp']=int((t&p).sum())
        c[name+'union']=int((t|p).sum())
        if name=='boundary':
            x=MASK[t]
            y=MASK[p]
            d,_=nearest(x,y)
            e,_=nearest(y,x)
            c.update(boundary_gt=len(x),boundary_pred=len(y),boundary_hit=int((d<=.5).sum()),
                boundary_valid=int((e<=.5).sum()),boundary_error=float(np.minimum(d,5.).sum()))
    c.update(vectors(truth,lines))
    return c


def measures(c):
    def ratio(a,b):
        return c[a]/c[b] if c[b] else None
    d={name:ratio(name+'tp',name+'union') for name in ('road','boundary','divider')}
    area=.16/max(c['n'],1)
    d.update(road_coverage=ratio('roadtp','roadgt'),road_precision=ratio('roadtp','roadpred'),
        road_spill=(1-ratio('roadtp','roadpred')) if c['roadpred'] else None,
        road_true_m2=c['roadgt']*area,road_pred_m2=c['roadpred']*area,
        road_hit_m2=c['roadtp']*area,road_missed_m2=(c['roadgt']-c['roadtp'])*area,
        road_extra_m2=(c['roadpred']-c['roadtp'])*area)
    for name in ('boundary','center'):
        d[name+'_coverage']=ratio(name+'_hit',name+'_gt')
        d[name+'_precision']=ratio(name+'_valid',name+'_pred')
    d.update(band_error=ratio('boundary_error','boundary_gt'),direction=ratio('degrees','angles'),
             directed=ratio('directed','center_gt'),center_gt=c['center_gt'],direction_n=c['angles'])
    for key in ('near','all'):
        d[key]=dict(free=ratio(key+'freetp',key+'freeunion'),
            occupied=ratio(key+'occupiedtp',key+'occupiedunion'),
            recall=ratio(key+'occupiedtp',key+'occupiedgt'),
            false_free=ratio(key+'false_free',key+'occupiedgt'),
            observed=ratio(key+'observed',key+'total'),unknown=ratio(key+'unknown',key+'observed'),
            occupied_count=c[key+'occupiedgt'],false_free_count=c[key+'false_free'])
    return d


def check():
    # One slanted road, drawn as one, three, reversed or duplicate fragments.
    a=np.array([-12.,-3.5])
    d=np.array([43.,10.])
    line=lambda l,r:a+np.linspace(l,r,12)[:,None]*d
    whole=[line(0,1)]
    parts=[line(0,.31),line(.31,.72),line(.72,1)]
    for z in (parts,parts+parts,whole):
        c=vectors(whole,z)
        assert c['center_gt']==c['center_pred']==c['center_hit']==c['center_valid']==c['directed']
    reverse=vectors(whole,[line(1,0)])
    assert reverse['center_hit']==reverse['center_gt'] and reverse['directed']==0
    assert abs(reverse['degrees']/reverse['angles']-180)<.001
    assert vectors(whole,[])['center_hit']==0
    assert vectors([],whole)['center_valid']==0
    assert vectors(whole,np.asarray(whole)+[0.,2.])['center_hit']==0
    state=np.zeros(20000,dtype=int)
    state[:4]=[1,2,2,3]
    pred=np.ones_like(state)
    x=count(state,pred,np.ones_like(state,dtype=bool))
    assert x['allobserved']==4 and x['allfalse_free']==2 and x['allfreeunion']==4
    ref=np.zeros((len(state),4),dtype=bool)
    ref[:8,0]=True
    ref[:4,1]=True
    estimate=np.zeros((len(state),3),dtype=bool)
    estimate[1:6,0]=True
    estimate[-1,0]=True
    q=measures(evaluate(estimate,pred,ref,state,[],[]))
    assert q['road']==.5 and q['road_coverage']==.75 and q['road_precision']==.6
    assert abs(q['road_spill']-.4)<1.e-8 and q['road_missed_m2']==.16 and q['road_extra_m2']==.32
    print('PASS spatial coverage, split, duplicate, reverse, offset, empty and unknown mask',flush=True)


if __name__=='__main__':check()
