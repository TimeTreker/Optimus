"""Training diagnostics on the first motion window only. No estimator reads these labels."""
from geometry_v3 import *
from vector_memory import VectorMemory,reliability
def one(c):
    raw,steps=data(c)
    tracker=VectorMemory(b.meta['cuts'])
    for j in range(30):
        apply(tracker,steps[j],raw[j][1],100*c+j,False)
    lanes=tracker.tracks.state.lanes
    q,ids=reframe(samples:=points(dict(lanes=lanes)),steps[30:40])
    y=b.data.references(100*c+39)[1]['center'].numpy()
    d=dist(q,y).min(1,initial=100)
    rows=[]
    for k,i in enumerate(ids):
        v=lanes[i];p=samples[i]
        ends=p[[0,-1]]
        margin=np.minimum(ends-[-8,-16],[28,16]-ends).min(-1)
        shift=q[k][[0,-1]]
        new=np.minimum(shift-[-8,-16],[28,16]-shift).min(-1)
        depth=float(np.where(margin<1.,new-margin,0).max())
        rows.append([d[k],v['age'],v['support'],v['confidence'],v['observation_score'],v['agreement'],v['sigma_m'],reliability(v),
                    float(np.linalg.norm(np.diff(q[k],axis=0),axis=1).sum()),float(margin.min()),depth,
                    float(np.linalg.norm(q[k].mean(0))),q[k,:,0].max(),float(np.min(28-ends[:,0]))])
    return rows

def run():
    with mp.get_context('fork').Pool(8,initializer=init) as pool:v=np.array(sum(pool.map(one,range(50)),[]))
    np.save(OUT/'calibration.npy',v)
    bins=[[.05,.15,.25,.35],[2,3,4,6,10],[.6,.7,.8,.9,.97],[.6,.7,.8,.9,.97],[1,2,4],[.2,.3,.4,.5,.6],[.6,.7,.8,.9,1.],[2,5,10,15,20,25],[.2,.5,1,2,4],[.25,1,2,3],[5,10,15,20],[0,6,12,18,24],[.5,1,2,4]]
    for i,cuts in enumerate(bins):
        def summarize(a):
            return (len(a),int((a<=1.).sum()),round((a<=1.).mean(),2)) if len(a) else None
        print(('age','support','average','current','links','sigma','weight','length','margin','moved','radius','x_max','front')[i],cuts,
             [summarize(v[np.digitize(v[:,i+1],cuts)==l,0]) for l in range(len(cuts)+1)])
