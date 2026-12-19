"""An online MetisMap layer for directed joins and oriented fragments.

No annotation, route, SD or absolute pose fields are consumed. Only relative
odometry is read. Each observed row can increase support once. Predictions
on hidden rows are read-only projections from a saved observation state.
"""
from dataclasses import dataclass,replace
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from metis_horizon import core_hint,H,W,K,SLOTS,CORE
from metis_v2 import relative,normalize
from refit_topology_v11 import align
from metis_map_v5 import LOW,HIGH
from decode_metis_v6 import Output

OUTER_LOW=np.array([-32.,-32.],'f4')
OUTER_HIGH=np.array([55.,32.],'f4')
FIRST=100000


def inside(q):
    return ((q>=LOW)&(q<=HIGH)).all(-1)


@dataclass
class Records:
    p: np.ndarray            # (n,7,2), order is driving direction, index 3 is anchor
    pair: np.ndarray         # True iff two directed lanes sharing a physical join
    score: np.ndarray        # selection score, not calibrated probability
    lidar: np.ndarray        # nearby returns in 3x3 cells
    track: np.ndarray
    votes: np.ndarray
    last: np.ndarray
    outer: np.ndarray        # at least one accepted observation anchored outside
    born: np.ndarray         # anchor outside at birth
    extended: np.ndarray     # number of observed anchors beyond the previous sensor rectangle
    pose: np.ndarray

    def take(self,ix):
        return Records(*(getattr(self,k)[ix].copy() for k in self.__annotations__ if k!='pose'),self.pose)

    def __len__(self):
        return len(self.p)


def records(p,pair,score,lidar,pose):
    n=len(p)
    outer=~inside(p[:,3])
    x,y=p[:,3].T
    extended=(x<-8.)|(x>=48.)|(y<-24.)|(y>=24.)
    return Records(p,pair,score,lidar,np.arange(n),np.ones(n,'i4'),
                   np.full(n,pose[0]),outer,outer.copy(),extended.astype("i4"),pose)


def stack(a,b):
    return Records(*(np.concatenate([getattr(a,k),getattr(b,k)]) for k in a.__annotations__ if k!='pose'),a.pose)


def unit(p):
    return normalize(p[:,5]-p[:,1])


def suppress(p,joint,score):
    if len(p)<2:
        return np.arange(len(p))
    # No chaining. Nearby anchors must also agree in approach AND departure direction.
    a=normalize(p[:,3]-p[:,1])
    b=normalize(p[:,5]-p[:,3])
    ds=((p[:,None,3]-p[None,:,3])**2).sum(2)
    near=(joint[:,None]==joint)&(ds<np.where(joint,1.85,5.)**2)&(a@a.T>.87)&(b@b.T>.87)
    active=np.ones(len(p),bool)
    keep=[]
    for i in np.argsort(-score,kind='stable'):
        if active[i]:
            active[near[i]]=False
            keep.append(i)
    return np.asarray(keep,dtype=int)


def local_peaks(score):
    field=score.view(-1,H,W,K)
    peak=torch.nn.functional.max_pool2d(field.permute(0,3,1,2),3,1,1).permute(0,2,3,1)
    # The quality multiplier never exceeds one. No possible pass is dropped by
    # this precheck, even if the regression head reports maximum quality.
    keep=(field==peak)&(field>=field.new_tensor([.105]*8+[.16]*4))
    cells=torch.nonzero(keep.flatten()).flatten()
    # Rectangular batches reuse the original vectorized decoder; -1 denotes padding.
    count=torch.bincount(cells//SLOTS,minlength=len(score))
    width=max(1,int(count.max()))
    out=torch.full((len(score),width),-1,dtype=torch.long)
    out[torch.arange(width)[None,:]<count[:,None]]=cells
    return out


@torch.inference_mode()
def observe(net,grid,data,pose,spatial=False):
    """Precompute independent single-observation rows only. Hidden records have no keys."""
    cut,at,anchor=data['counts'].T
    rows=np.flatnonzero((at==anchor)&((cut==-1)|((cut>0)&(at>=cut+20))))
    assert (cut[rows]!=0).all() and len(rows)==len(grid)+16*len(set(cut[cut>0]))
    hint=core_hint(data,rows)
    result={}
    mask=torch.from_numpy(CORE).reshape(-1,1)
    for begin in range(0,len(rows),48):
        batch=rows[begin:begin+48]
        x=torch.from_numpy(grid[at[batch]])
        h=torch.from_numpy(hint[begin:begin+len(batch)])
        logits,feature=net.encode(x,h)
        score=logits.sigmoid().reshape(len(batch),H*W,K)
        if spatial:
            # The detector publishes all local peaks, independently for each angle/type.
            # No region or frame quota. Exact ties are retained until geometric deduplication.
            key=local_peaks(score)
        else:
            # Independent quotas so that high-scoring core detections cannot exhaust the outer queries.
            picks=[]
            for lo,hi,count in [(0,8,20),(8,12,28)]:
                for region in (mask,~mask):
                    prob=score[:,:,lo:hi]*region
                    _,key=prob.flatten(1).topk(count,dim=1)
                    picks.append(key//(hi-lo)*K+key%(hi-lo)+lo)
            key=torch.cat(picks,1)+torch.arange(len(batch))[:,None]*SLOTS
        present=(key>=0).numpy()
        key=key.clamp_min(0)
        p,quality=net.vectors(feature,key.flatten())
        p=p.numpy().reshape(len(batch),-1,7,2)
        center_valid=((p[:,:,3]>=OUTER_LOW)&(p[:,:,3]<OUTER_HIGH)).all(-1)
        p=np.clip(p,OUTER_LOW,OUTER_HIGH)
        joint=(key%K<8).numpy()
        prob=score.flatten()[key]
        s=(prob*(.64+.36*quality.sigmoid().reshape_as(prob))).numpy()
        # Validate at the regressed coordinates, not just the integer anchor cell.
        cells=np.floor(p[:,:,1:6]+32).astype('i4')
        valid=((cells>=0)&(cells<(87,64))).all(-1)
        a,b=np.minimum(np.maximum(cells,0),[86,63]).transpose(3,0,1,2)
        cloud=x[...,4:6].amax(-1).float()[...,None]
        support=torch.nn.functional.max_pool2d(cloud.permute(0,3,1,2),3,1,1)[:,0].numpy()
        idx=np.arange(len(batch))[:,None,None]
        hits=((support[idx,a,b]>0)&valid).sum(2).astype('i4')
        rgb=((x.numpy()[idx,a,b,2]>0)&valid).sum(2)
        vec=p[:,:,3,None]-p[:,:,[0,6]]
        lengths=np.linalg.norm(vec,axis=-1)
        stable=(lengths.min(2)>1.)&(lengths.max(2)<62.)
        ok=present&center_valid&valid[:,:,2]&stable&((hits>=1)|(rgb>=4))&(s>=np.where(joint,.105,.16))
        for k,r in enumerate(batch):
            select=np.flatnonzero(ok[k])
            select=select[suppress(p[k,select],joint[k,select],s[k,select])]
            result[r]=records(p[k,select],joint[k,select],s[k,select],hits[k,select],pose[at[r]])
    return result


def project(bank,pose):
    dt=pose[0]-bank.pose[0]
    assert -.00001<=dt<=2.1001 and (bank.last<=bank.pose[0]+.00001).all()
    p=align(bank.p,relative(bank.pose,pose)) if dt>0. else bank.p.copy()
    return replace(bank,p=p,pose=pose)


class HorizonMap:
    """Track the wide lane graph as an additive layer over the frozen core map."""
    def __init__(self,mode):
        assert mode in ('live','inside','full','spatial')
        self.mode=mode
        self.last=None
        self.next_id=0

    def update(self,obs,*,trace=None):
        old=self.last
        cur=obs.take(~obs.outer if self.mode=='inside' else slice(None))
        if self.mode=='inside':
            # Inside control clips all geometry outside the core before integrating it.
            cur.p=np.clip(cur.p,LOW,HIGH)
        if old is not None and not .001<cur.pose[0]-old.pose[0]<=.35:
            old=None
        new=np.ones(len(cur),bool)
        if old is not None:
            old=project(old,cur.pose)
            d=old.p[:,None,3]-cur.p[None,:,3]
            dist=np.linalg.norm(d,axis=2)
            cos=unit(old.p)@unit(cur.p).T
            end=normalize(old.p[:,6]-old.p[:,3])@normalize(cur.p[:,6]-cur.p[:,3]).T
            start=normalize(old.p[:,3]-old.p[:,0])@normalize(cur.p[:,3]-cur.p[:,0]).T
            allowed=((old.pair[:,None]==cur.pair)&(dist<np.where(cur.pair,2.15,3.6))
                     &(cos>.83)&(end>.65)&(start>.65))
            cost=dist+1.5*(2.-end-start)-.1*old.votes[:,None].clip(0,5)
            i,j=linear_sum_assignment(np.where(allowed,cost,1.e4))
            ok=allowed[i,j]
            i,j=i[ok],j[ok]
            new[j]=False
            cur.track[j]=old.track[i]
            if self.mode!='live':
                w=np.minimum(.65,old.votes[i]/(old.votes[i]+1.))[:,None,None]
                if trace is not None:
                    # Snapshot matched measurements before blending, for replay only.
                    trace.update(zip(cur.track[j].tolist(),cur.p[j].copy(),strict=True))
                cur.p[j]+=w*(old.p[i]-cur.p[j])
                cur.votes[j]+=old.votes[i]
                cur.lidar[j]+=old.lidar[i]
                cur.score[j]=.5*(cur.score[j]+old.score[i])
                cur.outer[j]|=old.outer[i]
                cur.born[j]=old.born[i]
                cur.extended[j]+=old.extended[i]
                keep=(cur.pose[0]-old.last<=.55)&((old.p[:,3]>=OUTER_LOW)&(old.p[:,3]<OUTER_HIGH)).all(1)
                keep[i]=False
                keep&=old.votes>=2
                if self.mode=='inside':
                    keep&=inside(old.p[:,3])
                old=old.take(keep)
        cur.track[new]=np.arange(new.sum())+self.next_id
        self.next_id+=int(new.sum())
        if old is not None and self.mode!='live':
            cur=stack(cur,old)
            if len(cur):
                rank=cur.score+.012*cur.votes.clip(0,6)-.15*(cur.pose[0]-cur.last)
                keep=suppress(cur.p,cur.pair,rank)
                cur=cur.take(keep[:100] if self.mode=='full' else keep)
        assert len(cur.track)==len(np.unique(cur.track))
        if self.mode=='inside':
            assert not cur.outer.any()
        self.last=cur
        return cur


def trim(ray):
    """Find the first intersection starting at a join inside the core; re-sample arc length."""
    if not inside(ray[0]):
        return None
    p=ray.copy()
    out=np.flatnonzero(~inside(p))
    if len(out):
        j=out[0]
        step=p[j]-p[j-1]
        wall=np.where(step>0,HIGH,LOW)
        t=np.divide(wall-p[j-1],step,out=np.full_like(step,np.inf),where=abs(step)>1.e-6)
        p[j]=p[j-1]+step*t.min().clip(0.,1.)
        p=p[:j+1]
    d=np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    if d[-1]<.85:
        return None
    s=np.linspace(0.,d[-1],12)
    return np.column_stack([np.interp(s,d,col) for col in p.T]).astype('f4').clip(LOW,HIGH)


def pack_map(bank):
    # x,y in centimetres. Store the measured support and the time of the last real update.
    age=np.maximum(0.,bank.pose[0]-bank.last)
    return dict(p=np.rint(bank.p*100.).astype(int).tolist(),ids=bank.track.tolist(),
                joint=bank.pair.astype(int).tolist(),outside=bank.outer.astype(int).tolist(),
                extended=bank.extended.tolist(),born=bank.born.astype(int).tolist(),votes=bank.votes.tolist(),
                score=np.rint(100*bank.score).astype(int).tolist(),hits=bank.lidar.tolist(),
                age=np.rint(age*1000).astype(int).tolist())


def evidence(bank,live=False):
    # Only anchored joins may authorize a directed addition. Standalone fragment
    # tracks supply geometric corroboration in the standard readout.
    age=np.maximum(0.,bank.pose[0]-bank.last)
    seen=(bank.votes>=(1 if live else 2))&((bank.lidar>0)|(bank.votes>=4))
    valid=inside(bank.p[:,3])&bank.pair&seen&(age<=2.15)
    js=np.flatnonzero(valid)
    support=np.flatnonzero(~bank.pair&seen&(age<=2.15))
    local=np.zeros((len(bank),2),bool)
    if len(js) and len(support):
        mid=bank.p[support,3]
        axis=unit(bank.p[support])
        for side,k in enumerate((2,4)):
            approach=bank.p[js,k]-bank.p[js,3]
            t=normalize(approach)*(1. if side else -1.)
            # A segment within 1.1 m of either arm and within the observed span.
            diff=mid[None]-bank.p[js,k,None]
            along=(diff*axis[None]).sum(2)
            sideway=np.abs(diff[:,:,0]*axis[None,:,1]-diff[:,:,1]*axis[None,:,0])
            qualify=(t@axis.T>.87)&(abs(along)<4.5)&(sideway<1.1)
            local[js,side]=qualify.any(1)
    strength=bank.score+.018*np.minimum(4,bank.votes-1)+.02*local.sum(1)-.02*age
    order=js[np.argsort(-strength[js],kind='stable')]
    return order,strength,local


def link_options(base,bank,live=False):
    """One-to-one publication remains on the frozen graph unless a new arc is accepted."""
    order,rank,local=evidence(bank,live)
    if not len(order):
        return []
    q=base.q
    endpoints=(q[:,-1],q[:,0])
    tangent=(normalize(q[:,-1]-q[:,-3]),normalize(q[:,2]-q[:,0]))
    options=[]
    for r in order:
        p=bank.p[r]
        anchor=p[3]
        if np.min(np.minimum(anchor-LOW,HIGH-anchor))<.78:
            continue
        # Match an incoming end and an outgoing beginning in their own oriented frames.
        direction=normalize(np.stack((anchor-p[2],p[4]-anchor)))
        if direction[0]@direction[1]<.2:
            continue
        indices=[]
        for k in (0,1):
            delta=np.linalg.norm(endpoints[k]-anchor,axis=1)
            dot=tangent[k]@direction[k]
            cost=delta+.95*(1.-dot)
            best=int(cost.argmin()) if len(q) else -1
            indices.append(best if best>=0 and delta[best]<1.7 and dot[best]>.6 else -1)
        a,b=indices
        if a!=-1 and a==b:
            continue
        if min(a,b)>=0:
            if base.links[a,b] or base.links[b,a]:
                continue
            if np.linalg.norm(q[a,-1]-q[b,0])>1.45 or tangent[0][a]@tangent[1][b]<.6:
                continue
            options.append((r,rank[r],(a,b),[],0))
            continue
        # One endpoint can lock the join. Correct only the missing curve.
        join=anchor if max(a,b)<0 else (endpoints[0][a] if a>=0 else endpoints[1][b])
        if np.min(np.minimum(join-LOW,HIGH-join))<.72:
            continue
        fresh=[]
        for k in (0,1):
            if indices[k]>=0:
                continue
            ray=(p[3:] if k else p[3::-1])-anchor+join
            if max(a,b)>=0:
                # Fuse the tangent of a continuing road only when it agrees with the regressed arm.
                t=(tangent[0][a] if a>=0 else tangent[1][b])*(1 if k else -1)
                if normalize(ray[1]-join)@t>.93:
                    along=(ray-join)@t
                    ray=.55*ray+.45*(join+along[:,None]*t)
            line=trim(ray)
            if line is None:
                break
            if not k:
                line=line[::-1].copy()
            axis=normalize(line[-1]-line[0])
            prior=normalize(q[:,-1]-q[:,0])@axis
            d=np.linalg.norm(q-line,axis=2)
            if ((prior>.75)&((d.mean(1)<1.65)|((d[:,0]<1.7)&(d[:,-1]<2.6)))).any():
                break
            fresh.append((k,line))
        if len(fresh)!=(a<0)+(b<0):
            continue
        arms=(q[a] if a>=0 else fresh[0][1],q[b] if b>=0 else fresh[-1][1])
        cos=normalize(arms[0][-1]-arms[0][-3])@normalize(arms[1][2]-arms[1][0])
        if cos<.48:
            continue
        confirm=sum(int(local[r,k]) for k,line in fresh)
        options.append((r,rank[r],(a,b),fresh,confirm))
    return options


def publish(base,ids,bank,options,policy):
    threshold,minimum,require,limit=policy
    n=len(ids)
    q=[]
    extra=[]
    edges=[]
    uses=[]
    for r,score,pair,fresh,support in options:
        # No change to existing lanes or their identities. Keep confidence gates
        # for additions separate from the gate for edges between two known lanes.
        if score<threshold-(.035 if not fresh else 0.):
            continue
        if fresh:
            if bank.votes[r]<minimum or (limit is not None and len(q)+len(fresh)>limit):
                continue
            if require and not support:
                continue
            if len(fresh)==2 and (score<threshold+.035 or not support):
                continue
            if len(q):
                prior=np.stack(q)
                if any((np.linalg.norm(prior-line,axis=-1).mean(1)<1.6).any() for k,line in fresh):
                    continue
        a,b=pair
        if not fresh and ((a,b) in edges or (b,a) in edges):
            continue
        for k,line in fresh:
            if k:
                b=n+len(q)
            else:
                a=n+len(q)
            q.append(line)
            extra.append(FIRST+2*bank.track[r]+k)
        assert a!=b and a>=0 and b>=0
        edges.append((a,b))
        uses.append([int(bank.track[r]),int(bank.outer[r]),int(bank.born[r]),len(fresh),
                     int(support),int(a),int(b)])
    if not edges:
        return base,ids,uses
    adj=np.pad(base.links,((0,len(q)),)*2)
    mem=np.pad(base.memory,((0,len(q)),)*2)
    adj[tuple(np.array(edges).T)]=True
    mem[tuple(np.array(edges).T)]=True
    curves=np.concatenate([base.q,np.asarray(q).reshape(-1,12,2).astype('f4')])
    tags=np.r_[ids,np.asarray(extra,dtype='i8')]
    assert len(np.unique(tags))==len(tags)==len(curves)
    original=np.concatenate([base.origin,curves[n:]])
    out=Output(curves,adj,np.r_[base.sources,np.full(len(q),-1)],mem,original,
               np.r_[base.age,np.zeros(len(q),'f4')])
    return out,tags,uses


def border_options(base,bank):
    """Additional readout ablation, strictly requiring an outside-observed lane fragment.

    A local fragment cannot invent an unanchored junction. Its extension must cross
    the core edge, be aligned with a free, oriented endpoint of a published curve,
    and have multiple observations plus LiDAR support. End remains on the border.
    """
    q=base.q
    time=bank.pose[0]-bank.last
    valid=(~bank.pair)&bank.outer&(bank.votes>=2)&(bank.lidar>0)&(time<2.15)&(bank.score>.18)
    tracks=np.flatnonzero(valid)
    if not len(tracks) or not len(q):
        return []
    p=bank.p[tracks]
    axis=unit(p)
    candidates=[]
    for side in (0,1):
        # side 0 = missing predecessor, side 1 = missing successor
        end=q[:,-1 if side else 0]
        tangent=normalize(end-q[:,-3 if side else 2])
        free=~base.links.any(1 if side else 0)
        wall=np.where(tangent>0,HIGH,LOW)
        distance=np.divide(wall-end,tangent,out=np.full_like(end,np.inf),where=abs(tangent)>.02).min(1)
        use=np.flatnonzero(free&(distance>=1.)&(distance<7.5))
        if not len(use):
            continue
        point=end[use]
        length=distance[use,None]
        t=tangent[use]
        d=axis*(1 if side else -1)
        dot=t@d.T
        delta=p[None,:,3]-point[:,None]
        normal=np.stack([-d[:,1],d[:,0]],1)
        across=(delta*normal[None]).sum(2)
        offset=(delta*d[None]).sum(2)
        remote=across-length*(t@normal.T)
        coverage=((p[None]-point[:,None,None])*d[None,:,None]).sum(3)
        good=((dot>.93)&(abs(across)<.92)&(abs(remote)<1.35)&
              (offset>-.5)&(offset<length+4.)&
              (coverage.min(2)<1.8)&(coverage.max(2)>=length-.6))
        for i,j in zip(*np.where(good)):
            k=use[i]
            r=tracks[j]
            # Blend the fragment's fitted line with the core tangent and clip the result.
            direction=normalize(t[i]*.35+d[j]*.65)
            ray=point[i]+np.arange(0,10.1,2.5,dtype='f4')[:,None]*direction
            if inside(ray[-1]):
                continue
            line=trim(ray)
            if line is None:
                continue
            if not side:
                line=line[::-1].copy()
            nu=normalize(line[-1]-line[0])
            same=normalize(q[:,-1]-q[:,0])@nu
            err=np.linalg.norm(q-line,axis=2)
            if ((same>.68)&((err.mean(1)<1.75)|(err[:,[0,-1]].max(1)<2.6))).any():
                continue
            rank=bank.score[r]-.10*abs(across[i,j])-.06*abs(remote[i,j])+.012*min(8,bank.votes[r])
            pair=(int(k),-1) if side else (-1,int(k))
            candidates.append((r,rank,pair,[(side,line)],1))
    return sorted(candidates,key=lambda row:-row[1])


def boundary(base,ids,bank,accepted):
    """Apply the optional readout once, without changing the next map state."""
    output,tags,uses=accepted
    # Prohibit recursive extension of newly inserted lines.
    for item in border_options(base,bank):
        r,rank,(a,b),fresh,_=item
        if rank<.235:
            break
        if (a>=0 and output.links[a].any()) or (b>=0 and output.links[:,b].any()):
            continue
        line=fresh[0][1]
        if len(tags)>len(ids):
            d=np.linalg.norm(output.q[len(ids):]-line,axis=2).mean(1)
            if (d<1.8).any():
                continue
        v,track,extra=publish(output,tags,bank,[item],(.235,2,1,1))
        if extra:
            return v,track,uses+extra
    return accepted
