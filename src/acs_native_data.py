"""Town15 recorded inputs. Future poses only enter label construction."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np
from town15_intent import mission

ROOT = Path('/job')
VIEWS = ('front','left','right','rear')
SOURCES = VIEWS+('lidar',)
DEADLINE = 75000
TICKS = np.arange(1,7)*500000


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    tmp.replace(path)


def digest(data):
    return sha256(data).hexdigest()


def split():
    orig=read('/split.json')
    extra=read('/expanded.json')
    inv=read('/out/inventory.json')
    prior=read('/reference.json')
    order=read('/order.json')
    assert len(read('/locks.json')['sites'])==6 and order['locked']==6
    for s in (orig['summary'],extra['info']):
        assert s['nearest']>=68 and s['locked']==6
    train,dev=[],[]
    for i,e in enumerate(orig['routes']):
        if e['split'] not in (1,2):
            continue
        a=inv['routes'][i]
        assert a['route']==e['route']
        name='scale' if e['split']==1 else 'dev'
        (train if name=='scale' else dev).append(dict(e,tag=name+'-'+str(i),name=name,
                                  sha=a['samples_sha256'],folder=a['directory']))
    for e in extra['extra']:
        train.append(dict(e,tag='expert-'+str(e['index']),name='expert',folder='/experts/'+e['route']))
    def signature(items):
        return digest(json.dumps([(i['tag'],i['sha'],i['begin'],i['end']) for i in items]).encode())
    assert [r['tag'] for r in train]==order['tags']
    assert signature(train)==prior['trainHash'] and signature(dev)==prior['devHash']
    assert len({r['sha'] for r in train+dev})==len(train)+len(dev)
    assert not ({r['route'] for r in train}&{r['route'] for r in dev})
    return train,dev


def times_of(rows):
    return np.array([round(r['sim_time_s']*1e6) for r in rows],dtype='i8')


def targets(rows,times,lag=DEADLINE):
    # The read pose and future waypoints are interpolated labels. They
    # never determine input odometry, goal selection, capture or publication.
    xyz=np.array([r['label_pose']['xyz_m'][:2] for r in rows])
    yaw=np.unwrap([r['label_pose']['yaw_rad'] for r in rows])
    assert np.isfinite(xyz).all() and np.isfinite(yaw).all()
    t=times[:,None]+lag+np.r_[0,TICKS]
    xy=np.stack([np.interp(t,times,z) for z in xyz.T],-1)
    angles=np.interp(t[:,0],times,yaw)
    delta=xy[:,1:]-xy[:,:1]
    c,s=np.cos(angles)[:,None],np.sin(angles)[:,None]
    x,y=delta.transpose(2,0,1)
    answer=np.stack((x*c+y*s,x*s-y*c),-1)
    end=np.searchsorted(times,t[:,1:])
    part=np.r_[0,np.cumsum(np.diff(times)>150000)]
    valid=(end<len(rows)) & (part[end.clip(max=len(rows)-1)]==part[:,None])
    return np.where(valid[...,None],answer,0.).astype('f4'),valid


def gps(r):
    return np.array([(r['longitude']-2.1)*math.cos(math.radians(41.5)),41.5-r['latitude']])*111319.49079


def intent(m,rows):
    # Sparse pre-recorded task, never future trajectory. Recompute progress
    # from the currently available GNSS rather than a teacher's waypoint index.
    # Convert Town15 world points with the recording's OpenDRIVE reference.
    # GNSS and waypoints must share the same metric origin before subtraction.
    anchors=mission(m)['route']['anchors']
    path=np.stack([gps(a) for a in anchors])
    cmds=[a['command'] for a in anchors]
    assert len(path)>1 and np.isfinite(path).all()
    j=1
    # A PID recording may begin mid-route. Reacquire only on the initial
    # GNSS fix and only if the path start is outside the arrival radius.
    if not m['route'].get('anchors') and len(rows):
        start=gps(rows[0]['gnss'])
        distance=np.linalg.norm(path-start,axis=1)
        nearest=int(distance.argmin())
        if distance[0]>=7 and distance[nearest]<7 and nearest>1:
            j=nearest
    goals=[]
    for r in rows:
        source=gps(r['gnss'])
        while j<len(path)-1 and np.linalg.norm(path[j]-source)<7.:
            j+=1
        yaw=r['imu']['compass_rad']-math.pi/2
        dx,dy=path[j]-source
        c,s=math.cos(yaw),math.sin(yaw)
        goals.append([(dx*c+dy*s)/40.,(dx*s-dy*c)/40.,math.hypot(dx,dy)/40.,
                      float(cmds[j]=='left'),float(cmds[j]=='right'),float(cmds[j]=='stop')])
    return np.clip(np.asarray(goals,'f4'),-2.,2.)


def load(e):
    folder=Path(e['folder'])
    data=(folder/'samples.jsonl').read_bytes()
    assert digest(data)==e['sha']
    rows=[json.loads(r) for r in data.splitlines()]
    assert len(rows)==e['end']-e['begin']
    m=read(folder/'manifest.json')
    assert m['route']['id']==e['route']
    return rows,m


def check(e):
    rows,m=load(e)
    times=times_of(rows)
    assert (np.diff(times)>0).all()
    assert all(a['frame']<b['frame'] for a,b in zip(rows,rows[1:]))
    for r in rows:
        t=r['sim_time_s']
        for key in (*SOURCES,'imu','gnss'):
            assert abs(r['capture_times_s'][key]-t)<.003
        assert np.isfinite([r['vehicle']['speed_mps'],*r['imu']['gyro_radps']]).all()
    rig=m['calibration']
    reference=read('/rig.json')['sensor_rig']
    for k in SOURCES:
        assert rig[k]['mount']==reference[k]['mount']
        if k in VIEWS:
            for a in ('image_size_x','image_size_y','fov'):
                assert float(rig[k]['attributes'][a])==float(reference[k]['attributes'][a])
    assert np.isfinite(intent(m,rows)).all()
    expert=e['name']=='expert'
    if expert:
        assert m['route']['coverage_split']=='train' and m['route']['anchors'] and m['expert']
    _,ok=targets(rows,times)
    return dict(n=len(rows),full=int(ok.all(1).sum()),partial=int(ok.any(1).sum()),
                gaps=int((np.diff(times)>150000).sum()),collision=len(m.get('collision_events',[])),
                intervention=len(m.get('interventions',[])),policy=m.get('expert','path tracking'),
                status=m['status'],sha_meta=digest((Path(e['folder'])/'manifest.json').read_bytes()))


def audit():
    from multiprocessing import Pool
    train,dev=split()
    summary={}
    with Pool(10) as p:
        for item,info in zip(train+dev,p.imap(check,train+dev,chunksize=3),strict=True):
            item.update(info)
    for name in ('scale','expert','dev'):
        cohort=[r for r in train+dev if r['name']==name]
        totals={k:sum(v[k] for v in cohort) for k in ['n','full','partial','gaps','collision','intervention']}
        totals.update(episodes=len(cohort),policy=Counter(r['policy'] for r in cohort),
                      status=Counter(r['status'] for r in cohort))
        print(name,totals)
        summary[name]=totals
    assert [summary[k]['n'] for k in ('scale','expert','dev')]==[321046,123831,9598]
    assert len(train)==1811 and len(dev)==43
    save(ROOT/'manifest.json',dict(train=train,dev=dev,counts=summary,locked=6))


if __name__=='__main__':
    audit()
