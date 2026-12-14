"""Five-second observation dropout with deterministic, world-fixed SD corruption."""
from geometry_v2 import *
from topology_memory import TopologyMemory
from navigation_context import NavigationContext

MODES=('clean','bias','fixed','stale','guard')
def encoded(p):
    return np.rint(np.asarray(p)*100).astype(int).tolist()

def hit(ref,paths):
    p,d=ref
    if not paths:return np.zeros(len(p),bool)
    q=np.asarray(paths)
    a=q[:,:-1].reshape(-1,2)
    u=np.diff(q,axis=1).reshape(-1,2)
    length=np.linalg.norm(u,axis=1)
    u=u/np.maximum(length[:,None],1.e-6)
    r=p[:,None]-a
    t=np.clip((r*u).sum(-1),0.,length)
    dist2=((r-t[...,None]*u)**2).sum(-1)
    return ((dist2<=3.5**2)&((d@u.T)>=np.sqrt(.5))).any(1)

def evaluate(c):
    with gzip.open(OUT/f'geo-{c:02d}.gz','rt') as f:geo=json.load(f)
    raw=load_clip(c);poses=src.poses(c)
    tracker=TopologyMemory(b.meta['cuts'])
    cases={k:NavigationContext() for k in MODES}
    blank=np.zeros((5,64,64),'f4');blank[0]=1
    counts=[];frames=[];restored=False
    # Snapshot one deliberately outdated branch a second before blackout.
    for j in range(100):
        i=c*100+j;step=b.steps[i]
        blocked=30<=j<=81
        graph=dict(lanes=[],successors=[]) if blocked else raw[j][1]
        field=blank if blocked else src.evidence[i].astype('f4')
        roads=[]
        if 20<=j<30:
            pose=poses[j]
            if j==20:
                stale=src.corrupt(src.nav.local(*pose,margin=80.),'stale',c)
                origin=metric(*pose[:2]);initial=rotation(pose[2])
            roads=[dict(r,points=((np.asarray(r['points'])@initial.T+(origin-metric(*pose[:2])))@rotation(pose[2])).tolist()) for r in stale]
        prior=tracker.read(step,roads,field,graph,occluded=np.full((64,64),blocked))
        active=tracker.update(prior,[],graph).roads
        topo=tracker.topology
        if j==29:
            corrected=np.array([3.,4.])-np.asarray(geo[j]['maps']['m5']['estimate']['shift'])@rotation(pose[2]).T
            inputs=dict(clean=src.nav.local(*pose,margin=60.),bias=src.nav.local(*pose,(3.,4.),margin=60.),
                        fixed=src.nav.local(*pose,corrected,margin=60.),stale=roads,guard=active)
            for k,v in cases.items():
                v.refresh(inputs[k],topo,surface_observed=bool(field[1].max()+field[3].max()>.05))
        history=[];conf=[];out={};dist=None
        if blocked:
            if j>=45:assert not topo['lanes']
            views={k:v.coast(step) for k,v in cases.items()}
            assert views['guard']==tracker.navigation_hint
            if j>79:
                assert not any(v['valid'] for v in views.values())
            else:
                # All reference geometry is looked up after computing every prediction.
                points=b.data.references(i)[1]['center'].numpy()
                tangents=np.gradient(points,axis=1).reshape(-1,2)
                ref=points.reshape(-1,2),tangents/np.maximum(1.e-6,np.linalg.norm(tangents,axis=1,keepdims=True))
                view=views['clean'];history=view['corridors'];conf=view['corridor_weight'];dist=view['travel_m']
                mem=hit(ref,history);num=len(mem);row=[]
                for k,v in views.items():
                    nav=hit(ref,v['sd'])
                    union=mem|nav
                    n=int(nav.sum());u=int(union.sum())
                    spur=sum(idx<0 for idx in v['sd_ids'])
                    row.append([num,int(mem.sum()),n,u,spur,dist,int(v['valid'])])
                    out[k]=dict(sd=encoded(v['sd']),w=np.round(v['sd_weight'],3).tolist(),bad=[idx<0 for idx in v['sd_ids']],
                                coverage=u/num if num else None,nav=n/num if num else None)
                counts.append(row)
        if j>=82:restored|=any(l['age']==0 for l in topo['lanes'])
        frames.append(dict(lane=graph_data(topo),corr=encoded(history),w=np.round(conf,3).tolist(),
                           cases=out,dist=dist,masked=blocked,seen=bool(restored)))
    with gzip.open(OUT/f'hint-{c:02d}.gz','wt',compresslevel=1) as f:
        json.dump(frames,f,separators=(',',':'),allow_nan=False)
    return c,counts,restored

def main():
    assert digest(ROOT/'samples.json')==read(OUT/'location.json')['manifest']
    t0=time.monotonic();a=np.empty((50,50,len(MODES),7));resumed=0
    with mp.get_context('fork').Pool(8,initializer=init) as pool:
        for n,(c,counts,restored) in enumerate(pool.imap_unordered(evaluate,range(50))):
            a[c]=counts;resumed+=restored
            if n%10==9:print(n+1,'clips',round(time.monotonic()-t0,2),flush=True)
    np.save(OUT/'blackout.npy',a)
    summary={}
    for k,case in enumerate(MODES):
        x=a[:,:,k]
        stats={}
        for second in (1,2,3,4,5):
            sample=x[:,second*10-1];tot=sample.sum(0)
            stats[second]=dict(points=int(tot[0]),memory=tot[1]/tot[0],sd=tot[2]/tot[0],combined=tot[3]/tot[0],
                spur=int(tot[4]),travel=tot[5]/50,valid=int(tot[6]))
        summary[case]=dict(seconds=stats,continuous=int((x[:,:,6]>0).all(1).sum()),
             over70=int(((x[:,:,3]>=.7*x[:,:,0])&(x[:,:,0]>0)).all(1).sum()),
             withGT=int((x[:,:,0]>0).all(1).sum()),spur_frames=int(x[:,:,4].sum()))
        print(case,summary[case]['over70'],summary[case]['spur_frames'],stats[5],flush=True)
    atomic_json(OUT/'blackout.json',dict(resumed=resumed,cases=summary,manifest=digest(ROOT/'samples.json')))
if __name__=='__main__':main()
