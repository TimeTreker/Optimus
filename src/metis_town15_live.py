"""Native METIS ACS-BEV V1.2, V1.53, V1.54, V1.55, V1.56 and V1.57 to the Optimus simulator-only tracker.

Read measured camera/LiDAR bundles by capture frame. Only measured IMU,
wheel speed and geographic mission anchors drive the local inputs. No
recorded driving commands, labels or world poses are read here.
"""
import math
import os
import numpy as np
import torch
from acs_native_data import intent,DEADLINE
from acs_native_stream import RIG,VIEWS,move,Readout,EventInput,Write,native,outside_vehicle,project
from acs_v12 import ACS12


def packet(rgb,cloud):
    assert rgb.shape==(4,3,270,480)
    raw=outside_vehicle(cloud).copy()
    raw[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
    assert np.isfinite(raw).all()
    depths=[]
    for k in VIEWS:
        camera=RIG[k]
        u,v,z=(a[0] for a in project(raw[:,:3],camera,[camera['mount']['yaw_deg']]))
        gx,gy=2*(u+.5)/480-1,2*((v+.5)*504/270+4)/512-1
        ok=(z>.5)&(abs(gx)<=1-1/56)&(abs(gy)<=1-1/32)
        cell=(v//4).astype(int)*120+(u//4).astype(int)
        depth=np.full(68*120,256.,'f4')
        np.minimum.at(depth,cell[ok],z[ok])
        depths.append(depth.reshape(68,120))
    _,x,cells=native(raw)
    return rgb.permute(0,2,3,1).contiguous(),(x,cells),torch.from_numpy(np.stack(depths))


def tracking_path(xy):
    # V1.2 reports metres, x forward and y left, every 0.5 seconds.
    # The existing tracker takes x forward, y right, speed in m/s.
    assert xy.shape==(6,2) and torch.isfinite(xy).all()
    v=2*torch.diff(xy,dim=0,prepend=xy.new_zeros(1,2))
    return torch.stack((xy[:,0],-xy[:,1],v[:,0]),-1)


class NativeDrive:
    def __init__(self,checkpoint,device,route,*,laser_only=False):
        self.laser_only=laser_only
        from acs_v153 import ARCH, ACS153
        self.local=checkpoint['arch']==ARCH
        if not self.local and checkpoint['arch']!='ACS-BEV-V1.2-native':
            raise ValueError('unknown native architecture')
        release=checkpoint['stats'].get('release','V1.53')
        if release not in ('V1.53','V1.54','V1.55','V1.56','V1.57'):
            release='V1.53'
        self.policy='METIS ACS-BEV '+release if self.local else 'METIS ACS-BEV V1.2'
        self.epoch=checkpoint['stats']['epoch']
        self.net=ACS153() if self.local else ACS12()
        self.net.load_state_dict(checkpoint['model'],strict=True)
        self.net.to(device).eval().requires_grad_(False)
        self.state=None
        if not self.local:
            self.route=route
            self.nav=[]
        self.last=None
        self.count=0

    def camera_parameters(self,calibration):
        for k in (('lidar',) if self.laser_only else (*VIEWS,'lidar')):
            actual,expected=calibration[k],RIG[k]
            np.testing.assert_allclose(actual['mount']['xyz_m'],expected['mount']['xyz_m'],atol=.001)
            for key in ('yaw_deg','pitch_deg'):
                assert abs(actual['mount'][key]-expected['mount'][key])<.01
            for key in (('fov','image_size_x','image_size_y') if k!='lidar' else ('channels','range','rotation_frequency')):
                assert float(actual['attributes'][key])==float(expected['attributes'][key])
        return None

    @torch.inference_mode()
    def step(self,frame,row,accel,rgb,cloud,road=None):
        t=round(row['sim_time_s']*1e6)
        speed=row['vehicle']['speed_mps']
        omega=-row['imu']['gyro_radps'][2]
        dt=(t-self.last[0])*1e-6 if self.last else 0.
        if self.last and dt<=0:raise ValueError('capture must advance')
        reset=self.last is None or dt>.35
        pose=(0.,0.,0.) if reset else move(self.last[1],(self.last[2]+speed)*.5,omega,dt)
        valid=0<dt<=.15
        ds=(speed-self.last[2])/dt if valid else 0.
        self.last=(t,pose,speed)
        if self.local:
            if road is None or road.shape!=(33,9) or not road[2,8]:
                raise ValueError('missing local road section')
            goal=()
        else:
            self.nav.append(dict(gnss=row['gnss'],imu=row['imu']))
            goal=intent({'route':self.route},self.nav)[-1]
        i=self.count
        self.count+=1
        sources=(4,) if self.laser_only else range(5)
        items=tuple(EventInput(k,i,t,pose,True) for k in sources)
        write=Write(t,i+1,t,pose,items)
        origin=move(pose,speed,omega,DEADLINE*1e-6)
        step=Readout(i,frame,t,t+DEADLINE,origin,(speed/12.,omega),tuple(goal),
                      [write],reset,tuple(k in sources for k in range(5)))
        step.motion=(float(np.clip(ds,-12,12))/6,float(valid),accel[0]/6,-accel[1]/6)
        if self.local:
            step.road=road
        if self.laser_only:
            # Explicit missing-modality diagnostic. Never publish synthetic pixels.
            assert rgb is None
            xyz=outside_vehicle(cloud).copy()
            xyz[:,:3]+=np.asarray(RIG['lidar']['mount']['xyz_m'],'f4')
            _,x,cells=native(xyz)
            raw=([step],{},{i:(x,cells)},{})
        else:
            images,points,depth=packet(rgb,cloud)
            raw=([step],{(i,k):v for k,v in enumerate(images)},{i:points},{i:depth})
        y=self.net(raw,self.state)
        self.state=y['state']
        if not y['available'].item():raise RuntimeError('empty sensor coverage')
        xy=y['xy'][0].cpu()
        self.debug=dict(local_left_m=xy.tolist(),version=self.state.version)
        if self.local:
            self.debug['road']=road.tolist()
            if self.policy.endswith(('V1.54','V1.55','V1.56','V1.57')):
                # Log measured, normalized inputs only. No feedback into the model.
                self.debug['ego_input']=[*step.ego,*step.motion]
                self.debug['first_read']=reset
                evidence=os.environ.get('ACS154_FIRST_CAPTURE')
                if i==0 and evidence and not self.laser_only:
                    # Expose the first model inputs once for paired offline diagnostics.
                    # No world pose, future, control or expert information.
                    with open(evidence,'xb') as file:
                        np.savez(file,frame=frame,t=t,speed=speed,omega=omega,accel=accel,
                                 road=road,rgb=rgb.cpu().numpy(),cloud=cloud,xy=xy.numpy())
            series=os.environ.get('ACS154_SERIES')
            if series and i<8 and not self.laser_only:
                with open(f'{series}-{i}.npz','xb') as file:
                    np.savez(file,frame=frame,t=t,speed=speed,omega=omega,accel=accel,
                             road=road,rgb=rgb.cpu().numpy(),cloud=cloud,xy=xy.numpy())
        else:
            self.debug['goal']=goal.tolist()
        # The native planner has no auxiliary direct-action head. Pass a
        # neutral auxiliary input to the unchanged Optimus tracker.
        return torch.zeros(1,3),tracking_path(xy).unsqueeze(0)


if __name__=='__main__':
    import json
    from pathlib import Path
    import test_bev
    torch.set_num_threads(6)
    route=json.loads(Path('/routes/bev-suite-v1/town15-bev-07.json').read_bytes())
    model=NativeDrive(torch.load('/drive.pt',map_location='cpu',weights_only=True),'cpu',route)
    model.camera_parameters(RIG)
    if model.local:
        from road_network import load_network
        from sparse_nav import SDRouteProgress
        from route_acs_v153 import road_packet
        route=load_network('/maps/Town15-navigation.osm').plan(route)[0]
        sd=SDRouteProgress(route['sd_route'])
        assert not hasattr(model,'route') and not hasattr(model,'nav')
    torch.testing.assert_close(tracking_path(torch.tensor([[i+1.,.5] for i in range(6)])),
                               torch.tensor([[i+1.,-.5,2.] for i in range(6)]))
    for k in range(2):
        row=dict(sim_time_s=1.+.1*k,vehicle={'speed_mps':1.},gnss=route['anchors'][0],
                 imu={'gyro_radps':[0.,0.,0.],'compass_rad':math.pi/2})
        x=torch.zeros(4,3,270,480,dtype=torch.uint8)
        cloud=np.random.default_rng(52).uniform([4,-6,-2.8,0],[20,6,0,1],(3200,4)).astype('f4')
        _,a=model.step(k,row,(0.,0.,0.),x,cloud,road_packet(sd,row,True) if model.local else None)
        assert a.shape==(1,6,3) and torch.isfinite(a).all() and model.state.version==k+1
    print('PASS native frame axes, motion state, two causal forward passes',model.epoch)
