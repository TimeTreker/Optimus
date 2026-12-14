"""Causal keyframe fit for sensor-only local map vectors, metres in the ego frame."""
import numpy as np
from local_map_memory import links_for
from vector_memory import VectorMemory,unit,residual_fusion
from topology_memory import MAX_AGE,LO,HI,crop_lane
from sd_local_map import RoadMap

KEYS=('center','left','right')
D2=np.diff(np.eye(12),n=2,axis=0)
BENDING=D2.T@D2
def paths(lanes):
    return np.asarray([[v[k] for k in KEYS] for v in lanes],float).reshape(-1,3,12,2)

def raw_keys(graph,prior):
    fitted,pairs=residual_fusion(graph,prior,stable=True)
    for rec,obs in zip(fitted['lanes'],graph['lanes']):
        rec['_slot']=obs['id']
    return fitted,pairs

def quality(v):
    # Recover the stored uncertainty before dead reckoning. Age is handled separately by expiration.
    sigma=np.sqrt(max(0.,v['sigma_m']**2-(.24*v['age'])**2))
    return float(np.clip(.75-sigma+.22*min(1.,v['support']/6.)+.10*min(1.,v.get('keys',0)/3.),0.,1.))

def select(g,threshold,*,retain_fresh=False,protect_links=False):
    protected={e[k] for e in g['successors'] for k in ('from','to')} if protect_links else set()
    kept=[l for l in g['lanes'] if l['id'] in protected or (retain_fresh and l['age']==0.)
          or quality(l)>=(min(.42,threshold) if retain_fresh and l['age']<=.45 else threshold)]
    return dict(g,lanes=kept,successors=links_for(g['successors'],kept))

def project(p,q):
    """Closest foot of each current point on a finite, similarly oriented measured segment."""
    a=q[:,:-1]
    seg=np.diff(q,axis=1)
    d2=np.maximum(np.sum(seg*seg,axis=-1),1.e-9)
    r=p[:,:,None]-a[:,None]
    t=np.clip(np.einsum('bkmd,bmd->bkm',r,seg)/d2[:,None],0.,1.)
    residual=r-t[...,None]*seg[:,None]
    dist2=np.einsum('bkmd,bkmd->bkm',residual,residual)
    h=np.argmin(dist2,axis=-1)
    ii=np.arange(len(q))[:,None];jj=np.arange(12)[None]
    u=unit(np.gradient(p,axis=1))
    similar=(u*unit(seg)[ii,h]).sum(-1)
    return h,t[ii,jj,h],np.sqrt(dist2[ii,jj,h]),similar

def fit_paths(base,old,which,w):
    """Pointwise robust data weights plus a quadratic penalty on curvature."""
    ref=base[which,0]
    h,t,d,cos=project(ref,old[:,0])
    ok=(cos>.86)&(d<.82)
    accepted=(ok.sum(1)>=7)&(np.median(d,axis=1)<.5)
    # A whole-track direction reversal or an isolated crossing is not evidence.
    accepted&=np.sum(unit(ref[:,-1]-ref[:,0])*unit(old[:,0,-1]-old[:,0,0]),axis=1)>.84
    weights=ok*accepted[:,None]*w[:,None]/(1.+(d/.38)**2)
    counts=np.bincount(which[accepted],minlength=len(base))
    ii=np.arange(len(old))[:,None];g=old.transpose(0,2,1,3)
    measured=g[ii,h]*(1.-t[:,:,None,None])+g[ii,h+1]*t[:,:,None,None]
    # Reject sides that jump at a fork while the centerline remains close.
    residual=measured-base[which].transpose(0,2,1,3)
    sw=weights[:,:,None]*np.minimum(1.,.6/np.maximum(np.linalg.norm(residual,axis=3),.001))
    rhs=base.transpose(0,2,1,3).copy()
    den=np.ones(rhs.shape[:-1])
    np.add.at(den,which,sw)
    np.add.at(rhs,which,measured*sw[...,None])
    m=den.transpose(0,2,1)[:,:,:,None]*np.eye(12)+.22*BENDING
    solved=np.linalg.solve(m,rhs.transpose(0,2,1,3))
    delta=solved-base
    size=np.linalg.norm(delta,axis=-1)
    bounded=base+delta*np.minimum(1.,.33/np.maximum(size,.001))[...,None]
    allowed=(counts>=2)&(np.linalg.norm(np.diff(base[:,0],axis=1),axis=2).sum(1)>1.2)
    return np.where(allowed[:,None,None,None],np.clip(bounded,LO,HI),base),counts,accepted,allowed

def extend_observed(curve,observed,side):
    """Join an open end to a measured continuation with two independent witnesses."""
    # Orient candidate continuations toward their open endpoint for this operation only.
    p=curve if side else curve[:,::-1]
    q=observed if side else observed[:,:,::-1]
    tail=p[0,-1];u=unit(tail-p[0,-3])
    # Use only older measurements which overlap the endpoint and continue beyond it.
    along=(q[:,0]-tail)@u
    cand=[]
    for k in np.flatnonzero((along[:,-1]>.55)&(along[:,0]<-1.2)):
        xyz=q[k]
        s=along[k]
        indices=np.flatnonzero((s[:-1]<=0)&(s[1:]>0))
        if len(indices)!=1:continue
        j=int(indices[0]);alpha=-s[j]/(s[j+1]-s[j])
        crossing=xyz[:,j]*(1-alpha)+xyz[:,j+1]*alpha
        if np.linalg.norm(crossing[0]-tail)>.38 or np.max(np.linalg.norm(crossing-p[:,-1],axis=1))>.85:continue
        v=xyz[0,j+1]-xyz[0,j]
        if unit(v)@u<.94:continue
        # No guessed link across a gap, and no remote endpoint beyond observed support.
        tailpart=xyz[:,j+1:]
        if np.min(np.diff(s[j:]),initial=1.)<-.01:continue
        cand.append(tailpart)
    if len(cand)<2:return curve,0.
    # Choose the shorter of two agreeing traces, never extrapolate a missing endpoint.
    for i,x in enumerate(cand):
        for y in cand[i+1:]:
            if np.linalg.norm(x[0,-1]-y[0,-1])>.8:continue
            if np.linalg.norm(x[0,-1]-tail)>5.:continue
            extra=min((x,y),key=lambda a:np.linalg.norm(a[0,-1]-tail))
            joined=np.concatenate((p,extra),axis=1)
            arc=np.r_[0.,np.linalg.norm(np.diff(joined[0],axis=0),axis=1).cumsum()]
            if not ((joined[0]>=LO)&(joined[0]<=HI)).all():continue
            ts=np.linspace(0.,arc[-1],12)
            z=np.stack([np.array([np.interp(ts,arc,r) for r in path.T]).T for path in joined])
            return np.clip(z if side else z[:,::-1],LO,HI),float(arc[-1]-arc[11])
    return curve,0.

class Survey:
    """A rolling buffer. Store only direct model observations, never a fused lane."""
    def __init__(self):self.clear()
    def clear(self):
        self.frames=[]
        self.votes=[]
        self.clock=0.
    def advance(self,step):
        dt,dx,dy,yaw=map(float,step)
        if not np.isfinite(step).all() or not 0<dt<=.35 or abs(yaw)>.6 or np.hypot(dx,dy)>4:
            self.clear()
            return
        c,s=np.cos(yaw),np.sin(yaw)
        self.clock+=dt
        self.frames=[(t,ids,(p-[dx,dy])@np.array([[c,-s],[s,c]]),w) for t,ids,p,w in self.frames
                     if self.clock-t<=MAX_AGE+1.e-6]
        self.votes=[v for v in self.votes if self.clock-v[0]<=MAX_AGE+1.e-6]
    def record(self,lanes,observations,mask):
        if self.frames and self.clock-self.frames[-1][0]<.199:return
        obs={l['id']:l for l in observations['lanes']}
        fresh=[l for l in lanes if not l['age'] and l['_slot'] in obs]
        if not fresh:return
        direct=[obs[l['_slot']] for l in fresh]
        p=paths(direct)
        ix=np.floor((p[:,0]-LO)*[64/36,2]).astype(int).clip(0,63)
        ok=~mask[ix[:,:,0],ix[:,:,1]].any(1)
        if not ok.any():return
        ids={fresh[i]['id']:j for j,i in enumerate(np.flatnonzero(ok))}
        w=np.array([v['confidence'] for v in direct])[ok]
        self.frames.append((self.clock,ids,p[ok],w))
        self.frames=self.frames[-8:]
        slots={l['_slot']:l['id'] for l in fresh if l['id'] in ids}
        links={(slots[e['from']],slots[e['to']]) for e in observations['successors']
               if e['from'] in slots and e['to'] in slots and e['confidence']>=.5}
        self.votes.append((self.clock,links))
        self.votes=self.votes[-8:]
    def optimize(self,g):
        n=len(g['lanes'])
        lanes=[dict(l,keys=0,added_m=0.,fit_m=0.) for l in [*g['lanes'],*g['fragments']]]
        for v in lanes:v.pop('_slot',None)
        candidates=[];which=[];weights=[]
        for t,ids,p,w in self.frames:
            age=self.clock-t
            for i,l in enumerate(lanes):
                j=ids.get(l['id'])
                if j is None or age<=l['age']+.04:continue
                candidates.append(p[j]);which.append(i);weights.append(w[j]*np.exp(-age/.82))
        if candidates:
            base=paths(lanes);obs=np.stack(candidates);which=np.asarray(which)
            result,num,good,allowed=fit_paths(base,obs,which,np.asarray(weights))
            for k in np.flatnonzero(allowed):
                v=lanes[k];curve=result[k]
                v['keys']=int(num[k])
                v['fit_m']=float(np.linalg.norm(curve[0]-base[k,0],axis=-1).mean())
                if v['age']>0:
                    for end in (0,1):
                        if v['edge_margin_m'][end]>=1.4:continue
                        curve,extra=extend_observed(curve,obs[good&(which==k)],end)
                        v['added_m']+=extra
                for name,p in zip(KEYS,curve):v[name]=p.tolist()
        return dict(g,lanes=lanes[:n],fragments=lanes[n:])

class KeyframeMemory(VectorMemory):
    """V3 keeps independent track identities. Only the readout sees the new geometry."""
    def __init__(self,cuts,*,threshold=.48,protect_links=False):
        super().__init__(cuts)
        self.tracks.fusion=raw_keys
        self.survey=Survey()
        self.threshold=threshold
        self.protect_links=protect_links
        self.recording=None
    def read(self,step,roads,evidence,graph,*,occluded=None):
        self.survey.advance(step)
        return super().read(step,roads,evidence,graph,occluded=occluded)
    def update(self,prior,direct,graph):
        self.recording=graph
        try:return super().update(prior,direct,graph)
        finally:self.recording=None
    def layer(self,local):
        base=super().layer(local)
        curves=self.survey.optimize(base)
        if self.recording is not None:
            self.before=base
            self.fitted=curves
            self.survey.record(local.lanes,self.recording,self.mask)
        out=select(curves,self.threshold,retain_fresh=True,protect_links=self.protect_links)
        if self.recording is not None:
            out['chains']=chains(out,self.survey.votes)
        return out

def chains(g,votes):
    """Alternative readout. Preserve individual lane IDs and omit ambiguous junctions."""
    by_id={l['id']:l for l in g['lanes']}
    incoming={};outgoing={};hits={}
    for _,pairs in votes:
        for i,j in pairs:
            hits[i,j]=hits.get((i,j),0)+1
    current={(e['from'],e['to']) for e in g['successors']}
    for i,j in current|{k for k,n in hits.items() if n>=2}:
        outgoing.setdefault(i,set()).add(j)
        incoming.setdefault(j,set()).add(i)
    after={};before=set();joins={}
    for i,j in sorted(current):
        if i==j or hits.get((i,j),0)<2 or len(outgoing[i])!=1 or len(incoming[j])!=1:continue
        a,b=by_id[i],by_id[j]
        if a.get('cut_end') or b.get('cut_start') or min(quality(a),quality(b))<.48:continue
        p=np.asarray(a['center']);q=np.asarray(b['center'])
        gap=float(np.linalg.norm(q[0]-p[-1]))
        if gap>.65 or unit(p[-1]-p[-3])@unit(q[2]-q[0])<.91:continue
        if any(np.linalg.norm(np.subtract(a[s][-1],b[s][0]))>1. for s in ('left','right')):continue
        after[i]=j;before.add(j)
        joins[i]=dict(gap_m=gap,votes=hits[i,j])
    result=[]
    for start in sorted(after.keys()-before):
        ids=[start]
        while ids[-1] in after and after[ids[-1]] not in ids:ids.append(after[ids[-1]])
        # Store a joint curve without changing the primitive observations or identities.
        chain=dict(ids=ids,joins=[joins[k] for k in ids[:-1]],source='keyframes')
        for s in KEYS:
            p=list(by_id[start][s])
            for idx in ids[1:]:
                q=by_id[idx][s]
                p[-1]=((np.asarray(p[-1])+q[0])*.5).tolist()
                p.extend(q[1:])
            chain[s]=p
        result.append(chain)
    return result
