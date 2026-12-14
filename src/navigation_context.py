"""Short-lived coarse road hints for navigation only. Never write these into sensor memory."""
import numpy as np

LIMIT_S=5.
def _inside(p):
    return bool(((p.max(0)>[-8,-16])&(p.min(0)<[28,16])).all())

class NavigationContext:
    """Snapshot of SD roads plus independently seen coarse corridors. Ego x forward, y right."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.state=None
        self.age=0.
        self.travel=0.

    def refresh(self,roads,topology,*,surface_observed=False):
        # Only an actual new measurement can establish a new snapshot. Inferred lanes are excluded.
        paths=[l for l in topology['lanes'] if l.get('source')=='sensor' and l['age']==0.]
        if not paths and not surface_observed:
            raise ValueError('empty or history-only observation cannot reset expiry')
        self.clear()
        roads=[r for r in roads if r.get('trust',.14)>0 and r.get('state') not in ('invalidated','conflict')]
        geometry=np.array([r['points'] for r in roads],float).reshape(-1,2,2)
        history=[(np.asarray(v['center'],float),v['confidence']*min(1.,v['support']/5.))
                 for v in paths if v['confidence']>=.70 and v['support']>=3]
        self.state=(geometry,history,[(r['id'],tuple(r['successors']),r.get('trust',.14)) for r in roads])
        return self.view()

    def coast(self,step):
        dt,dx,dy,yaw=map(float,step)
        if self.state is None:return self.view()
        if (not np.isfinite(step).all() or dt<=0 or dt>.35 or abs(yaw)>.6 or
            np.hypot(dx,dy)>4 or self.age+dt>LIMIT_S+1.e-6):
            self.clear();return self.view()
        self.age+=dt
        self.travel+=np.hypot(dx,dy)
        c,s=np.cos(yaw),np.sin(yaw)
        rot=np.array([[c,-s],[s,c]])
        delta=np.array([dx,dy])
        g,h,ids=self.state
        self.state=((g-delta)@rot,[((v-delta)@rot,w) for v,w in h],ids)
        return self.view()

    def view(self):
        if self.state is None:
            return dict(valid=False,age=None,travel_m=0.,sd=[],corridors=[],successors=[],source='expired',
                        sd_weight=[],corridor_weight=[],sd_ids=[])
        g,h,ids=self.state
        keep=np.flatnonzero(((g.max(1)>[-8,-16])&(g.min(1)<[28,16])).all(1))
        h=[(v,w) for v,w in h if _inside(v)]
        paths=[v.tolist() for v,w in h]
        names={ids[i][0]:j for j,i in enumerate(keep)}
        links=[[j,names[k]] for j,i in enumerate(keep) for k in ids[i][1] if k in names and
               np.linalg.norm(g[i,1]-g[keep[names[k]],0])<=4.]
        decay=float(np.exp(-self.age/4.-self.travel/60.))
        return dict(valid=bool(len(keep) or paths),age=round(self.age,4),travel_m=float(self.travel),sd=g[keep].tolist(),
                    sd_weight=[float(ids[i][2]*decay) for i in keep],sd_ids=list(names),
                    corridor_weight=[float(w*decay) for v,w in h],
                    corridors=paths,successors=links,source='navigation_only')
