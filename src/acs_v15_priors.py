"""Causal Town15 service adapter. No model predictions or labelled positions."""
from collections import Counter
import json
import math
from pathlib import Path
import hashlib
from multiprocessing import get_context
import sys

import numpy as np
from scipy.spatial import cKDTree
from topology_location import RoadIndex, TopologyLocation, rot, wrap
from sd_local_map import metric

ROOT = Path('/job')
PACK = ROOT/'packets'
READ_US = 75000
DEG = math.pi/180
GPS_STD = 111319.49079*6.e-6
R = np.diag(np.square([GPS_STD*math.cos(41.5*DEG),GPS_STD]))
# Conservative sensor floors for this offline experiment, not calibrated hardware errors.
SIGMA = dict(compass_deg=.10, gyro_deg_s=1., speed_m_s=.06, lateral_m_s=.04)
FIELDS = ['x','left','length','cos','sin','cos2','sin2','lanes','speed','junction',
          'predecessors','successors','start','end','turn_left','turn_right','through',
          'light','stop','yield','stop_line','other','fixture_x','fixture_left']
F = len(FIELDS)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def axes(yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,s],[s,-c]])


def move(p,cov,step):
    dt,x,y,da=step
    d=rot(p[2])@np.array([x,y])
    j=np.eye(3)
    j[:2,2]=[-d[1],d[0]]
    g=np.eye(3)
    g[:2,:2]=rot(p[2]+.5*da)
    g[:2,2]=j[:2,2]*.5
    q=np.diag(np.square([SIGMA['speed_m_s']*dt,SIGMA['lateral_m_s']*dt,
                         SIGMA['gyro_deg_s']*DEG*dt]))
    return np.r_[p[:2]+d,wrap(p[2]+da)],j@cov@j.T+g@q@g.T


def increment(dt,v,w):
    da=dt*w
    return [dt,v*dt*math.cos(.5*da),v*dt*math.sin(.5*da),da]


class LocationStream:
    """Mirror the service's motion gain. Use its previous output, propagated only by motion."""
    def __init__(self,index):
        self.node=TopologyLocation(index,mode='motion')
        self.last=None

    def observe(self,tag,frame,cap,v,w,lat,lon,compass):
        t=cap*1.e-6
        prev=self.last
        if prev is not None:
            dt=(cap-prev['cap'])*1.e-6
            if dt<=0 or frame<=prev['frame']:
                raise ValueError('non-monotonic frame')
            step=increment(dt,.5*(v+prev['speed']),w)
            if tag!=prev['tag'] or dt>.35 or abs(step[3])>.6 or abs(v+prev['speed'])*dt>12:
                self.node.reset()
                prev=None
        result=None
        gps=metric(lat,lon)
        yaw_sd=SIGMA['compass_deg']*DEG
        if prev is None:
            step=[.1,0.,0.,0.]
            xy_cov=R.copy()
            innovation=np.zeros(2)
            yaw_var=yaw_sd**2
        else:
            forecast,pred=move(prev['pose'],prev['cov'],step)
            # This packet is complete before consuming the current GNSS or compass.
            pose,cov=move(forecast,pred,increment(READ_US*1.e-6,v,w))
            local=np.eye(3)
            local[:2,:2]=axes(pose[2])
            local[2,2]=-1.
            cov=local@cov@local.T
            quality=np.r_[local[:2,:2]@prev['shift'],local[:2,:2]@prev['innovation'],
                          (cap+READ_US-prev['cap'])*1.e-6,prev['gain']]
            result=dict(pose=pose,cov=cov,quality=quality,source=prev['frame'],origin=prev['cap'])
            innovation=gps-forecast[:2]
            gain=max(1/(self.node.samples+1),min(.30,.055+.055*abs(step[1])+.8*abs(step[3])))
            gain*=min(1.,max(2.5,2.5*.85)/max(1.e-6,np.linalg.norm(innovation)))
            xy_cov=(1-gain)**2*pred[:2,:2]+gain**2*R
            # A large compass innovation increases uncertainty for subsequent reads.
            residual=wrap(compass-math.pi/2-forecast[2])
            yaw_var=yaw_sd**2+.90*(prev['cov'][2,2]-yaw_sd**2)+.10*residual**2
        msg=self.node.observe(tag,int(frame),t,lat,lon,compass,step,bev=None)
        assert msg['decision']=='motion' and msg['feedback_after_frame']==frame
        pose=np.asarray(msg['pose_xy_yaw'])
        if prev is not None and not np.allclose(pose[:2],forecast[:2]+gain*innovation,rtol=0,atol=1.e-6):
            raise ValueError('service gain changed')
        posterior=np.zeros((3,3))
        posterior[:2,:2]=xy_cov
        posterior[2,2]=yaw_var
        self.last=dict(tag=tag,frame=frame,cap=cap,speed=v,pose=pose,cov=posterior,
                       innovation=innovation,shift=pose[:2]-gps,gain=1. if prev is None else gain)
        return result


class LocalRoads:
    """Road group polylines and static objects only. Discard all lane identifiers."""
    def __init__(self):
        base=read('/roads.json')
        rich=Path('/attributes.json').read_bytes()
        assert digest(rich)=='6e1a2118c500241268c67e26433bdd9bba04ba85783814afc57365361c5c19f9'
        data=json.loads(rich)
        assert base['source']==data['sha256']==read('/out/inventory.json')['map_sha256']
        assert base['links']==data['links'] and len(base['links'])==899
        self.index=RoadIndex(base)
        self.source=base['source']
        assert len(base['groups'])==len(data['groups'])==754
        incoming=Counter(b for a,b in base['links'])
        outgoing=Counter(a for a,b in base['links'])
        turns={(t['src'],t['turn']) for t in data['turns']}
        points=[]
        for g,group in zip(base['groups'],data['groups'],strict=True):
            assert g=={k:group[k] for k in ('id','p','count')}
            u=g['id']
            p=np.asarray(g['p'])
            arc=np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
            if arc[-1]<.01:
                continue
            n=math.ceil(arc[-1])
            grid=np.linspace(0,arc[-1],n+1)
            path=np.column_stack([np.interp(grid,arc,v) for v in p.T])
            delta=np.diff(path,axis=0)
            xy=(path[1:]+path[:-1])*.5
            s=(grid[1:]+grid[:-1])*.5/arc[-1]
            if group['reverse']:
                s=1-s
            s=group['s0']+(group['s1']-group['s0'])*s
            limits=[]
            for bands in group['speeds'].values():
                at=np.searchsorted([b['s'] for b in bands],s,'right')-1
                limits.append(np.array([b['kph'] for b in bands])[at])
            f=np.zeros((n,16))
            f[:,:2]=xy
            f[:,2:4]=delta/np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-6)
            f[:,4]=arc[-1]/n
            f[:,5]=g['count']
            f[:,6]=np.min(limits,axis=0)
            f[:,7]=int(group['junction'] not in (-1,'-1',None))
            f[0,8]=incoming[u]
            f[-1,9]=outgoing[u]
            f[0,10]=1
            f[-1,11]=1
            f[-1,12:15]=[(u,name) in turns for name in ('Left','Right','Straight')]
            points.append(f)
        for g in data['controls']:
            row=np.zeros((1,16))
            row[0,:2]=g['p']
            row[0,15]={'traffic_light':1,'stop':2,'yield':3,'stop_line_anchor':4}.get(g['kind'],5)
            points.append(row)
        self.p=np.vstack(points)
        self.tree=cKDTree(self.p[:,:2])

    def crop(self,pose):
        r=axes(pose[2])
        near=self.p[self.tree.query_ball_point(pose[:2],64)]
        xy=(near[:,:2]-pose[:2])@r.T
        ij=np.floor((xy+20)/10).astype(int)
        keep=((ij>=0)&(ij<[8,4])).all(1)
        x,f=xy[keep],near[keep]
        a,b=ij[keep].T
        k=4*a+b
        center=ij[keep]*10-15
        offset=(x-center)/5
        c,s=(f[:,2:4]@r.T).T
        w=f[:,4]
        def add(z):
            return np.bincount(k,weights=z,minlength=32)
        length=add(w)
        def mean(z):
            return add(w*z)/length.clip(1.e-6)
        objects=f[:,15].astype(int)
        count=add((objects>0).astype(float))
        def obj(z):
            return add(z*(objects>0))/count.clip(1.)
        features=[mean(offset[:,0]),mean(offset[:,1]),np.log1p(length)/4,
                  mean(c),mean(s),mean(c*c-s*s),mean(2*c*s),mean(f[:,5])/4,mean(f[:,6])/100,
                  mean(f[:,7]),*[np.log1p(add(f[:,j])) for j in range(8,15)],
                  *[np.log1p(add((objects==j).astype(float))) for j in range(1,6)],
                  obj(offset[:,0]),obj(offset[:,1])]
        return np.column_stack(features).astype('f4')


def messages(e):
    data=(Path(e['folder'])/'samples.jsonl').read_bytes()
    assert digest(data)==e['sha']
    for line in data.splitlines():
        row=json.loads(line)
        imu=row['imu']
        g=row['gnss']
        yield (e['tag'],int(row['frame']),int(round(row['sim_time_s']*1.e6)),
               row['vehicle']['speed_mps'],imu['gyro_radps'][2],
               g['latitude'],g['longitude'],imu['compass_rad'])


def encode(e):
    node=LocationStream(roads.index)
    n=e['n']
    arr=dict(frame=np.zeros(n,'i8'),cap=np.zeros(n,'i8'),origin=np.full(n,-1,'i8'),
             source=np.full(n,-1,'i8'),cov=np.zeros((n,3,3),'f4'),quality=np.zeros((n,6),'f4'),
             road=np.zeros((n,32,F),'f4'))
    for j,msg in enumerate(messages(e)):
        packet=node.observe(*msg)
        arr['frame'][j],arr['cap'][j]=msg[1:3]
        if packet is None:
            continue
        for key in ('source','origin','cov','quality'):
            arr[key][j]=packet[key]
        arr['road'][j]=roads.crop(packet['pose'])
    ok=arr['origin']>=0
    sd=arr['road'].any((1,2))
    assert j+1==n and not ok[0] and not np.any(sd&~ok)
    assert np.isfinite(arr['road']).all() and np.isfinite(arr['quality']).all()
    assert (np.linalg.eigvalsh(arr['cov'][ok])>0).all()
    dest=PACK/(e['tag']+'.npz')
    with dest.with_suffix('.tmp').open('wb') as fp:
        np.savez(fp,**arr)
    dest.with_suffix('.tmp').replace(dest)
    return e['tag'],dict(sha=e['sha'],packet=digest(dest.read_bytes()),n=n,
                         location=int(ok.sum()),sd=int(sd.sum()))


def selected():
    m=read('/job/manifest.json')
    groups=read('/job/web/groups-10k.json')
    assert m['locked']==groups['locked']==6
    assert digest(Path('/job/manifest.json').read_bytes())==groups['manifest']
    tags=groups['groups'][0]['tags']
    train={e['tag']:e for e in m['train']}
    assert len(tags)==len(set(tags))==41 and sum(train[t]['n'] for t in tags)==10000
    return [train[t] for t in tags],m['dev'],groups


def export():
    global roads
    assert not (ROOT/'catalog.json').exists()
    roads=LocalRoads()
    train,dev,groups=selected()
    with get_context('fork').Pool(5) as pool:
        data=dict(pool.map(encode,train+dev))
    summary={}
    for name,items in [('train',train),('development',dev)]:
        summary[name]={k:sum(data[e['tag']][k] for e in items) for k in ('n','location','sd')}
    doc=dict(items=data,counts=summary,map=roads.source,fields=FIELDS,noise=SIGMA,
             code=digest(Path(__file__).read_bytes()),manifest=groups['manifest'])
    (ROOT/'catalog.json').write_text(json.dumps(doc))
    (ROOT/'web'/'coverage.json').write_text(json.dumps(summary))
    print('exported',summary)


def check_uncertainty():
    # Separate offline scoring invocation. Never write labels into a packet or training job.
    from scipy.stats import chi2
    train,dev,groups=selected()
    index=RoadIndex.read('/roads.json')
    catalog=read('/job/catalog.json')
    hold=read('/location-manifest.json')
    assert hold['map']==catalog['map'] and hold['locked']==6
    identifiers={e['tag']:e['sha'] for e in hold['clips']}
    errors=[]
    covs=[]
    for e in dev:
        assert e['sha']==identifiers[e['tag']]
        refs=np.asarray(read('/truth/'+e['tag']+'.json'))
        node=LocationStream(index)
        raw=list(messages(e))
        with np.load(PACK/(e['tag']+'.npz'),allow_pickle=False) as z:
            assert (z['frame']==refs[:,0]).all()
            for i,msg in enumerate(raw):
                packet=node.observe(*msg)
                if packet is None or i==len(raw)-1:
                    continue
                gap=raw[i+1][2]-msg[2]
                if not READ_US<=gap<=150000:
                    continue
                pose=packet['pose']
                assert np.allclose(z['cov'][i],packet['cov'])
                dx=refs[i+1,1:]-refs[i,1:]
                dx[2]=wrap(dx[2])
                truth=refs[i,1:]+dx*(READ_US/gap)
                err=np.r_[axes(pose[2])@(truth[:2]-pose[:2]),wrap(pose[2]-truth[2])]
                errors.append(err)
                covs.append(packet['cov'])
    err=np.array(errors)
    cov=np.array(covs)
    sig=np.sqrt(cov.diagonal(axis1=1,axis2=2))
    score=np.einsum('bi,bij,bj->b',err[:,:2],np.linalg.inv(cov[:,:2,:2]),err[:,:2])
    units=np.array([1.,1.,1./DEG])
    doc=dict(n=len(err),rmse=(np.sqrt(np.mean(err**2,0))*units).tolist(),
             sigma=(np.sqrt(np.mean(sig**2,0))*units).tolist(),bias=(err.mean(0)*units).tolist(),
             axis95=(np.abs(err/sig)<=1.96).mean(0).tolist(),
             position95=float((score<=chi2.ppf(.95,2)).mean()))
    print('Independent check',doc)
    (ROOT/'web'/'uncertainty.json').write_text(json.dumps(doc))


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        export()
    elif sys.argv[1]=='uncertainty':
        check_uncertainty()
    else:
        raise ValueError('unknown operation')
