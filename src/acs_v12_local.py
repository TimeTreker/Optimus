"""Offline navigation export and a strictly ego-relative V1.2 event reader."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from acs_native_data import ROOT,read,save,load,digest,targets,times_of,DEADLINE
from acs_native_stream import Clip,frames_for,move,EventInput,Write,Readout

PACK=ROOT/'local-navigation.npz'


def export():
    # Only the navigation front end sees GNSS. No label pose or actual future
    # trajectory is used to pick an anchor. Input matches the corrected V1.1.
    from acs_native_data import intent
    manifest=read(ROOT/'manifest.json')
    values={}
    for e in manifest['train']+manifest['dev']:
        rows,meta=load(e)
        inputs=[{'gnss':r['gnss'],'imu':{'compass_rad':r['imu']['compass_rad']}} for r in rows]
        goals=intent(meta,inputs)
        assert goals.shape==(e['n'],6) and np.isfinite(goals).all()
        values[e['sha']]=goals
    assert sum(map(len,values.values()))==444877+9598
    with PACK.with_suffix('.part').open('xb') as f:
        np.savez(f,**values)
    PACK.with_suffix('.part').replace(PACK)
    info=dict(manifest=digest((ROOT/'manifest.json').read_bytes()),sha=digest(PACK.read_bytes()),
              segments=len(values),frame='capture-ego-x-forward-y-left',columns=['forward/40','left/40',
              'range/40','left','right','stop'])
    save(ROOT/'navigation.json',info)
    print(info)


@lru_cache(None)
def navigation():
    info=read(ROOT/'navigation.json')
    assert info['manifest']==digest((ROOT/'manifest.json').read_bytes())
    assert info['sha']==digest(PACK.read_bytes())
    with np.load(PACK,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def prepare_targets():
    # One-time offline annotation step. Store only relative transforms from
    # a measured packet to a label's read frame, not a global trajectory.
    from acs_v12_labels import correspondence
    catalog={}
    manifest=read(ROOT/'manifest.json')
    folder=ROOT/'ego'
    folder.mkdir(exist_ok=True)
    for e in manifest['train']+manifest['dev']:
        rows,_=load(e)
        assert digest((Path(e['folder'])/'manifest.json').read_bytes())==e['sha_meta']
        times=times_of(rows)
        n=len(rows)
        waypoints,valid=targets(rows,times)
        position=np.asarray([r['label_pose']['xyz_m'][:2] for r in rows])
        theta=np.unwrap([r['label_pose']['yaw_rad'] for r in rows])
        t=times+DEADLINE
        a=np.interp(t,times,theta)
        origin=np.column_stack([np.interp(t,times,p) for p in position.T])
        offsets=np.column_stack([np.arange(n),correspondence(times)])
        k=offsets.clip(0)
        d=a[:,None]-theta[k]
        c,s=np.cos(d),np.sin(d)
        dx,dy=(position[k]-origin[:,None,:]).transpose(2,0,1)
        x=dx*np.cos(a[:,None])+dy*np.sin(a[:,None])
        y=dx*np.sin(a[:,None])-dy*np.cos(a[:,None])
        transform=np.stack([c,s,s,-c,x,y],-1).reshape(n,7,3,2)
        transform[offsets<0]=0
        car=np.array([[r['vehicle']['speed_mps'],-r['imu']['gyro_radps'][2],
                       *r['imu']['accelerometer_mps2'][:2]] for r in rows])
        files=np.array([[r['files'][name] for name in ('front','left','right','rear','lidar')] for r in rows],dtype='S120')
        assert all(bytes(path).decode()==r['files'][name] for r,paths in zip(rows,files)
                   for name,path in zip(('front','left','right','rear','lidar'),paths))
        dest=folder/(e['sha']+'.npz')
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f,times=times,frame=[r['frame'] for r in rows],files=files,car=car,
                     waypoints=waypoints,valid=valid,transform=transform)
        dest.with_suffix('.part').replace(dest)
        catalog[e['sha']]=digest(dest.read_bytes())
    assert len(catalog)==1854
    save(ROOT/'ego.json',catalog)
    print('ego annotations',len(catalog))


@lru_cache(None)
def catalog():
    return read(ROOT/'ego.json')


class LocalClip(Clip):
    def __init__(self,e,epoch,*,mode='async',hold=None,drop=None):
        import io
        data=(ROOT/'ego'/(e['sha']+'.npz')).read_bytes()
        assert digest(data)==catalog()[e['sha']]
        self.e=e
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            assert set(z.files)=={'frame','files','times','car','waypoints','valid','transform'}
            self.files=[dict(zip(('front','left','right','rear','lidar'),row)) for row in z['files'].astype(str).tolist()]
            self.times=z['times']
            car=z['car']
            self.accel=car[:,2:]
            frame=z['frame'].tolist()
            self.labels,self.valid=z['waypoints'],z['valid']
            self.transform=z['transform']
        seed=(int(e['sha'][:8],16)+epoch*10007)&0xffffffff
        train=e['name']!='dev'
        self.hold=hold if hold is not None else (seed%4 if train and seed%3==0 else -1)
        gaps=set((np.flatnonzero(np.diff(self.times)>350000)+1).tolist())
        self.resets=gaps|{0}
        frames,teacher,self.hidden,self.counts=frames_for(e['tag'],self.times,gaps,seed,mode,
                                    self.hold,train if drop is None else drop)
        self.teacher=[f.now for f in teacher]
        self.steps=[]
        self.capture=[]
        goals=navigation()[e['sha']]
        sequence=0
        known_laser=set()
        speeds,angular=car[:,:2].T.tolist()
        for i,(f,t) in enumerate(zip(frames,self.times)):
            if i in self.resets:
                known_laser.clear()
                p=(0.,0.,0.)
            else:
                p=move(p,(speeds[i]+speeds[i-1])*.5,angular[i],(t-self.times[i-1])*1.e-6)
            self.capture.append(p)
            writes=[]
            for ref,v in f.writes:
                # Current velocity is available only from the last capture at cutoff.
                at=move(self.capture[ref],speeds[ref],angular[ref],(v.cutoff-self.times[ref])*1.e-6)
                known_laser.update(a.frame for a in v.events if a.source==4)
                items=tuple(EventInput(a.source,a.frame,a.cap,self.capture[a.frame],
                                       a.frame in known_laser) for a in v.events)
                sequence+=1
                writes.append(Write(v.cutoff,sequence,v.published,at,items))
            origin=move(p,speeds[i],angular[i],DEADLINE*1.e-6)
            self.steps.append(Readout(i,frame[i],int(t),int(f.deadline),origin,
                              (speeds[i]/12.,angular[i]),tuple(goals[i]),writes,i in self.resets,f.now))
        assert len(self.steps)==e['n']
        self.latest={}


if __name__=='__main__':
    import sys
    if '--targets' not in sys.argv:
        export()
    prepare_targets()
