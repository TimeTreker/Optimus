"""Incremental BEV constraints for the opt-in Town15 topology service."""
from collections import deque
import math
import numpy as np
from scipy.spatial import cKDTree
from topology_location import rot, posterior, RoadIndex, unit, translated

OFFSETS = np.stack(np.mgrid[-5:6,-5:6],axis=-1).reshape(-1,2).astype(float)
ORIGIN = np.array([-16.,-24.])


def clamp(v, bound):
    return v*min(1.,bound/max(1.e-8,np.linalg.norm(v)))


class RoadCorrelation:
    """Directed BEV road likelihood vs the independent SD road-group index."""
    def __init__(self,sd):
        self.geometry=RoadIndex(sd)
        pts, tangent, count = [],[],[]
        paths = [np.array(g['p']) for g in sd['groups']]
        for group,path in zip(sd['groups'],paths):
            p = (path[1:]+path[:-1])*.5
            pts.extend(p)
            tangent.extend(np.diff(path,axis=0))
            count.extend([group['count']>1]*len(p))
        self.p,self.u,self.multi=np.array(pts),np.array(tangent),np.array(count)
        self.nodes = np.unique(np.rint([(paths[a][-1]+paths[b][0])*.5 for a,b in sd['links']]),axis=0)
        self.tree = cKDTree(self.p)
        self.junction = cKDTree(self.nodes)

    def score(self, prob, center, yaw):
        # Fixed support across translation candidates. No ground-truth pose or assignment.
        if prob.shape!=(10,56,48) or not np.isfinite(prob).all():
            raise ValueError('invalid current road head')
        prob=prob.astype('f4')
        r=rot(yaw)
        shift=OFFSETS@r
        ids=np.asarray(self.tree.query_ball_point(center,34.),int)
        xy=(self.p[ids]-center)@r
        ok=(xy[:,0]>-8)&(xy[:,0]<32)&(np.abs(xy[:,1])<16)
        ids,xy=ids[ok],xy[ok]
        if len(ids)<7:
            return None
        tang=self.u[ids]@r
        angle=np.arctan2(tang[:,1],tang[:,0])*4/np.pi
        k=np.floor(angle).astype(int)
        frac=angle-k
        def grid(p):
            q=p[None]-ORIGIN-.5-shift[:,None]
            i,j=np.floor(q).astype(int).transpose(2,0,1)
            x,y=q[:,:,0]-i,q[:,:,1]-j
            def interp(ch):
                a=prob[ch,i,j]*(1-y)+prob[ch,i,j+1]*y
                b=prob[ch,i+1,j]*(1-y)+prob[ch,i+1,j+1]*y
                return a*(1-x)+b*x
            return interp
        sample=grid(xy)
        direction=sample(k%8)*(1-frac)+sample((k+1)%8)*frac
        multi=sample(9)
        value=direction+.18*multi*np.where(self.multi[ids],1.,-.3)
        weights=np.exp(-.5*((xy[:,0]-5)**2/19**2+xy[:,1]**2/14**2))
        score=(value@weights)/weights.sum()
        nodes=(self.nodes[self.junction.query_ball_point(center,33.)]-center)@r
        nodes=nodes[(nodes[:,0]>-8)&(nodes[:,0]<32)&(np.abs(nodes[:,1])<16)]
        if len(nodes):
            score+=.20*grid(nodes)(8).mean(1)
        return score


class BiasMemory:
    """Aggregate SD evidence for a slow unknown translation, not a moving ego pose."""
    def __init__(self):
        self.recent=deque(maxlen=120)

    def update(self,index,t,obs,diag,motion,yaw,current,scores):
        pts=np.asarray(obs['centers'])
        if not len(pts):
            return np.zeros(2)
        vis=np.asarray(diag['visible_bits'])[:,None] & (1<<np.arange(12)) > 0
        hist=np.asarray(diag['history'])
        sigma=np.asarray(diag['sigma_m'])
        length=np.linalg.norm(np.diff(pts,axis=1),axis=-1).sum(1)
        confidence=np.zeros(len(pts))
        if len(diag['edges']):
            np.maximum.at(confidence,np.asarray(diag['edges']).ravel(),np.repeat(diag['calibrated'],2))
        support=(.35+.65*vis)*(.4+.6*np.minimum(hist/3.,1.))
        weights=(support*(np.minimum(1.,length/10)*(length>3)*(1.+confidence)/(.35+sigma**2))[:,None])[:,1:11:3]
        if weights.sum()<=.5:
            return np.zeros(2)
        idx=np.argsort(-weights.ravel())[:32]
        position=pts[:,1:11:3].reshape(-1,2)[idx]@rot(yaw).T+motion
        tangent=unit((pts[:,2::3]-pts[:,:-2:3]).reshape(-1,2)[idx])@rot(yaw).T
        geo=index.geometry.score(index.geometry.lanes,np.c_[position,4*tangent],weights.ravel()[idx],1.15,OFFSETS)
        if geo.max()<.22 or scores.max()<.10:
            return np.zeros(2)
        self.recent.append((t,geo,scores))
        take=[v for v in self.recent if t-v[0]<12.]
        if len(take)<6:
            return np.zeros(2)
        w=np.exp([(stamp-t)/10 for stamp,_,_ in take])
        w/=w.sum()
        lanes=w@np.stack([v[1] for v in take])
        roads=w@np.stack([v[2] for v in take])
        # Different heads share inputs. Bound total log-likelihood to avoid
        # interpreting correlated frames as independent position readings.
        prior=-.5*(OFFSETS**2).sum(1)/3.2**2
        logp=prior+17.*lanes+16.*roads
        bias,spread=posterior(logp,OFFSETS)
        # Constrain only axes with information; e.g. normal to a straight road.
        p=np.exp(logp-logp.max())
        centered=OFFSETS-bias
        cov=(centered.T*p)@centered/p.sum()
        values,axes=np.linalg.eigh(cov)
        strength=np.clip(1.-values/5.,0.,1.)
        shift=(axes*strength)@axes.T@(bias-(current-motion))
        def improve(f):
            before=np.exp(-np.sum((OFFSETS-(current-motion))**2,axis=1)/1.5)
            after=np.exp(-np.sum((OFFSETS-bias)**2,axis=1)/1.5)
            return (f@after)/after.sum()-(f@before)/before.sum()
        if improve(lanes)<-.02 or improve(roads)<-.02:
            return np.zeros(2)
        # Limit a single step, and expose large harms in the evaluation.
        return clamp(.70*min(1.,len(take)/18.)*shift,.60)


class Fusion:
    """Consumes the unmodified V4 output and synchronous, independent observations."""
    def __init__(self,index,*,guarded=True,consensus=False):
        self.guarded=guarded
        self.bias=BiasMemory() if consensus else None
        self.lost=-math.inf
        self.index=index
        self.frames=deque(maxlen=13)
        self.history=deque(maxlen=125 if guarded else 25)
        self.suspect=-math.inf
        self.last=None

    def integrate(self,msg,base,diag,prob):
        t,frame,mission=msg['sim_time_s'],msg['frame'],msg['mission_id']
        if (diag['mission']!=mission or diag['frame']!=frame or abs(diag['time']-t)>1.e-5 or
            diag['source']!='direct' or base['frame']!=frame):
            raise ValueError('mismatched localization inputs')
        if self.last and self.last[0]==mission and (frame<=self.last[1] or t<=self.last[2]):
            raise ValueError('stale packet')
        if not np.isfinite([t,diag['time'],base['yaw'],*base['topology'],*base['motion'],*msg['step']]).all():
            raise ValueError('invalid time or position')
        reset=(not self.last or self.last[0]!=mission or t-self.last[2]>.35 or
               abs(t-self.last[2]-msg['step'][0])>.02)
        # Validate the complete packet before changing the saved timeline.
        if len(set(m['lag'] for m in diag['matches']))!=len(diag['matches']):
            raise ValueError('duplicate keyframe')
        for match in diag['matches']:
            lag=match['lag']
            if reset or lag not in (1,3,7,12) or lag>len(self.frames):
                raise ValueError('invalid keyframe')
            key,stamp,_,_=self.frames[-lag]
            if (key!=match['frame'] or not 0<t-stamp<=1.35 or abs(t-stamp-match['dt'])>1.e-4
                    or not np.isfinite([match['dt'],match['cells'],match['gain'],match['residual'],
                                        *match['odom'],*match['delta']]).all()):
                raise ValueError('invalid keyframe packet')
        if msg.get('sd_available',True):
            scores=self.index.score(prob,np.asarray(base['motion']),base['yaw'])
        else:
            scores=None
        if reset:
            self.frames.clear()
            self.history.clear()
            self.suspect=-math.inf
            self.lost=-math.inf
            if self.bias is not None:
                self.bias.recent.clear()
        self.last = mission,frame,t
        current = np.asarray(base['topology'])
        motion = np.asarray(base['motion'])
        yaw = base['yaw']
        uncertain = msg.get('gnss_accuracy_m',.85)>=2. or base['expanded']
        if not msg.get('sd_available',True):
            self.suspect=-math.inf
            self.lost=t
            if self.bias is not None:
                self.bias.recent.clear()
        elif uncertain:
            self.suspect=t+10.
        pending=t<=self.suspect
        aligned,odom,weight = [],[],[]
        for match in diag['matches']:
            lag=match['lag']
            _,stamp,fix,heading=self.frames[-lag]
            if stamp<=self.lost:
                continue
            expected=fix+rot(heading)@match['odom']
            diff=np.linalg.norm(expected-current)
            if diff>(2.8 if uncertain else .8):
                continue
            w=math.exp(-match['dt']*.65)*min(1.,match['cells']/300)*min(1.,.24/max(.01,match['residual']))
            if self.guarded:
                # Downweight repetitive or weak views. Do not reuse stale SD fixes after dropout.
                if match['gain']<=.002 or not msg.get('sd_available',True):
                    continue
                w*=min(1.,match['gain']/.045)*min(1.,.14/max(.001,np.linalg.norm(match['delta'])))
            odom.append(expected-current)
            aligned.append(expected-current+rot(yaw)@clamp(np.array(match['delta']),.22))
            weight.append(w)
        def combine(innovations):
            if not weight:
                return np.zeros(2)
            if self.guarded:
                # Odometry already supplies high-rate motion. Only bridge
                # discontinuities; do not average across valid current fixes.
                if not pending:
                    return np.zeros(2)
                v=np.array(weight)@np.array(innovations)/(2.+sum(weight))
                return clamp(v,.075)
            return clamp(np.array(weight)@np.array(innovations)/(1.8+sum(weight)),.7 if uncertain else .16)
        by_odom = combine(odom)
        by_match = combine(aligned)
        if not msg.get('sd_available',True):
            self.history.clear()
        head=np.zeros(2)
        strength=0.
        correlation=0.
        if scores is not None:
            self.history.append((t,scores,current-motion,uncertain))
            # Translation is expressed in the fixed east/south grid. Treat
            # recent scores as correlated views of the same slow GNSS bias.
            history=np.array([s for stamp,s,_,_ in self.history if t-stamp<=2.5])
            likelihood=history.mean(0)
            correlation=float(likelihood.max())
            strength=float(likelihood.max()-likelihood[60])
            sigma=2.9 if uncertain else .68
            prior=-.5*(OFFSETS**2).sum(1)/sigma**2
            mean,spread=posterior(prior+28.*likelihood,OFFSETS)
            if len(history)>=4 and likelihood.max()>.12:
                scale = min(1.,(len(history)-3)/6)
                # Limit the effect of poorly constrained axes on straight roads.
                precision=np.clip(1.-(spread/sigma)**2,0.,1.)
                head=clamp(.42*scale*precision*(mean-(current-motion)),.85 if uncertain else .065)
            if self.bias is not None and pending:
                head=self.bias.update(self.index,t,msg['bev'],diag,motion,yaw,current,scores)
            elif self.guarded and pending:
                # Learn a slowly varying GNSS offset in the fixed map frame.
                # Average within a short interval before combining intervals.
                # Older samples decay. No pose or label from a later frame is needed.
                window=[r for r in self.history if t-r[0]<=12.]
                ages=np.array([t-r[0] for r in window])
                w=np.exp(-ages/9.)
                votes=np.stack([r[1] for r in window])
                v4=np.stack([r[2] for r in window])
                credible=np.array([r[3] for r in window])&(np.linalg.norm(v4,axis=1)>.45)
                a=w*credible
                likelihood=w@votes/w.sum()
                strength=float(likelihood.max()-likelihood[60])
                correlation=float(likelihood.max())
                old=current-motion
                if len(window)>=5 and a.sum()>1.8 and correlation>.12:
                    anchor=(a@v4)/a.sum()
                    agreement=np.linalg.norm(v4-anchor,axis=1)
                    a*=np.minimum(1.,1.25/np.maximum(.01,agreement))
                    anchor=(a@v4)/a.sum()
                    # Prefer offsets supported by both the road readout
                    # and independent lane registration in the recent past.
                    posterior_log=32.*likelihood-.5*np.sum((OFFSETS/3.2)**2,axis=1)
                    posterior_log-=np.minimum(3.,.5*np.sum(((OFFSETS-anchor)/1.5)**2,axis=1))
                    expected,sd=posterior(posterior_log,OFFSETS)
                    reliability=np.clip(1.-np.square(sd/2.8),0.,1.)
                    innovation=reliability*(expected-old)
                    if (anchor@expected>.18 and strength>.015 and
                            np.linalg.norm(expected-anchor)<2.25):
                        head=clamp(.56*min(1.,a.sum()/9.)*innovation,.20)
                    else:
                        head=np.zeros(2)
                else:
                    head=np.zeros(2)
        result=dict(v4=current,odom=current+by_odom,feature=current+by_match,
                    road=current+head,full=current+(clamp(head+by_match,.23) if self.guarded and self.bias is None else head+by_match))
        self.frames.append((frame,t,current.copy(),yaw))
        return dict(frame=frame,**{key:value.tolist() for key,value in result.items()},
                    matches=len(weight),correlation=round(correlation,5),margin=round(strength,5),
                    expanded=base['expanded'],uncertain=uncertain)


def correct(msg,report,diag,prob,fusion):
    """Live opt-in adapter. Keep local odometry continuous. Publish only for subsequent cycles."""
    xy=report['pose_xy_yaw']
    base=dict(frame=report['navigation_fix']['frame'],topology=xy[:2],yaw=xy[2],
              motion=report['motion_xy_m'],expanded=report['expanded'])
    if report['navigation_fix']['mission_id']!=msg['mission_id'] or report['navigation_fix']['sim_time_s']!=msg['sim_time_s']:
        raise ValueError('wrong V4 packet')
    variants=fusion.integrate(msg,base,diag,prob)
    change=np.subtract(variants['full'],xy[:2])
    if np.linalg.norm(change)<1.e-10:
        return dict(report,variants=variants)
    old=report['navigation_fix']
    lat,lon=translated(old['latitude'],old['longitude'],change)
    d=report['correction_east_north_m']
    origin=report['map_from_odom']
    return dict(report,pose_xy_yaw=[*variants['full'],xy[2]],
                navigation_fix=dict(old,latitude=lat,longitude=lon,position_source='bev_sd_features' if variants['full']!=variants['road'] else 'bev_sd_road'),
                correction_east_north_m=[d[0]+change[0],d[1]-change[1]],
                map_from_odom=[origin[0]+change[0],origin[1]+change[1],origin[2]],variants=variants)
