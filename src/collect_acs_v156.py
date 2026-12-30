"""Physical data collection only. No access from the deployed tracker or METIS."""
import json
import math
from pathlib import Path
from queue import SimpleQueue
import sys
import time
from types import SimpleNamespace

import carla
import numpy as np
from agents.navigation.controller import VehiclePIDController
from campus_route import connect
from collect import attach,Recorder
from vehicle_common import DT,wait_for_road,road_surface_height
from route_acs_v153 import atomic

OUT=Path('/out56')
WEB=OUT/'web'


def location(p):
    return carla.Location(*map(float,p[:3]))


def spawn(p,dy,da):
    x,y,z,yaw,pitch,roll=p
    angle=math.radians(yaw)
    return carla.Transform(carla.Location(x=x-dy*math.sin(angle),y=y+dy*math.cos(angle),z=z+.12),
                           carla.Rotation(yaw=yaw+da,pitch=pitch,roll=roll))


def project(road,xy):
    delta=np.diff(road,axis=0)
    along=np.clip(((xy-road[:-1])*delta).sum(1)/(delta**2).sum(1).clip(.001),0,1)
    residual=xy-road[:-1]-along[:,None]*delta
    k=int(np.argmin((residual**2).sum(1)))
    tangent=delta[k]/np.linalg.norm(delta[k])
    return float((residual[k]*tangent[::-1]*[-1,1]).sum())


def conditions(index,variant):
    # Balanced signs within each four-road training block. No route metadata.
    j=index%4
    block=index//4
    if variant=='launch':
        return (0.,[0.,-.30,.30,0.][j],[0.,3.,-3.,0.][j],2+index%4,9.+index%5)
    return ([.65,1.45,2.35,3.35][(j+block)%4],
            [-1.,.65,-.65,1.][j],
            [-9.,-13.,13.,9.][(j+2*(block%2))%4],
            0,[8.,10.,12.,14.][(j-block)%4])


def episode(world,site,variant,index,mode):
    laser=mode=='laser'
    tag=site['tag']+'-'+variant
    root=OUT/mode/tag
    if (root/'record.json').exists():
        return json.loads((root/'record.json').read_bytes())['stats']
    if root.exists():
        root.rename(root.with_name(root.name+'-incomplete-'+str(time.time_ns())))
    root.mkdir(exist_ok=False,parents=True)
    way=site['road']
    # Use a previously driven starting approach in the same physical area.
    # No downstream access to this table, no route-specific control.
    origin=site['start'] if laser else json.loads((OUT/'start-index.json').read_bytes())[site['tag']]
    first=location(way[origin])
    world.get_spectator().set_transform(carla.Transform(first+carla.Location(z=17),carla.Rotation(pitch=-80)))
    bp=world.get_blueprint_library().find('vehicle.sprinter.mercedes')
    bp.set_attribute('role_name','hero')
    # Use Town15's existing streamed-road preparation before attaching sensors.
    nearby=[location(p) for p in way[origin+1:origin+7]]
    try:
        wait_for_road(world,first,nearby,timeout=8.)
    except RuntimeError as err:
        if 'road collision did not stream' not in str(err):
            raise
        anchor=world.try_spawn_actor(bp,spawn(way[origin],0.,0.))
        try:
            if anchor is not None:
                anchor.set_simulate_physics(False)
            wait_for_road(world,first,nearby,timeout=40.,streaming_hint=location(way[len(way)//2]))
        finally:
            if anchor is not None:
                anchor.destroy()
    # The two initial states of a corridor differ only in the data generator.
    launch=variant=='launch'
    speed0,dy,da,release,cruise_kmh=conditions(index,variant)
    ego=None
    for i in range(origin,min(origin+6,len(way)-20)):
        transform=spawn(way[i],dy,da)
        z=road_surface_height(world,transform.location)
        if z is None:
            continue
        transform.location=carla.Location(x=transform.location.x,y=transform.location.y,
                                          z=max(transform.location.z,z+.24))
        ego=world.try_spawn_actor(bp,transform)
        if ego is not None:
            break
    if ego is None:
        raise RuntimeError('Road mesh unavailable for initial offset')
    start_index=i
    sensors=[]
    try:
        q=SimpleQueue()
        calibration=attach(world,ego,q,sensors,lidar_only=laser)
        brake=carla.VehicleControl(brake=1.)
        ego.apply_control(brake)
        for _ in range(26+index%7):
            world.tick()
        rec=Recorder(root,None,q,lidar_only=laser)
        pid=VehiclePIDController(ego,args_lateral={'K_P':1.45,'K_D':.10,'K_I':.015,'dt':DT},
                                 args_longitudinal={'K_P':.9,'K_D':.05,'K_I':.05,'dt':DT},max_steering=.65)
        if not launch:
            ego.apply_control(carla.VehicleControl())
            direction=ego.get_transform().get_forward_vector()
            ego.set_target_velocity(carla.Vector3D(x=speed0*direction.x,y=speed0*direction.y,z=speed0*direction.z))
        pose=np.array(way)[:,:2]
        step=start_index
        total=350
        available=float(np.linalg.norm(np.diff(pose[start_index:],axis=0),axis=1).sum())
        cruise=min(cruise_kmh,3.6*(available-4.)/(total*DT))
        for tick in range(total+6):
            pos=ego.get_location()
            next_=pose[step:step+7]-[pos.x,pos.y]
            step+=int(np.argmin((next_**2).sum(1)))
            goal=spawn(way[min(step+2,len(way)-1)],0.,0.)
            if tick<release:
                cmd=brake
            else:
                cmd=pid.run_step(cruise,SimpleNamespace(transform=goal))
            ego.apply_control(cmd)
            frame=world.tick()
            if tick<total:
                rec.mark(world.get_snapshot(),ego,cmd,'hold' if tick<release else 'go')
            rec.drain(frame)
        time.sleep(.12)
        rec.drain(frame)
        rows=sorted(rec.rows,key=lambda x:x['frame'])
        for r in rows:
            f=r['frame']
            x,y,z,yaw=rec.poses[f]
            r['label_pose']=dict(xyz_m=[x,y,z],yaw_rad=yaw)
            r['teacher_steer']=rec.states[f]['expert_action']['steer']
            r['offset_right']=project(pose,np.array([x,y]))
            r['phase']=rec.states[f]['scene_phase']
        if not rows:
            raise RuntimeError('empty sensors')
        xte=np.array([r['offset_right'] for r in rows])
        speed=np.array([r['vehicle']['speed_mps'] for r in rows])
        s=dict(id=tag,split=site['split'],kind=site['kind'],mode=mode,variant=variant,n=len(rows),
               departure=release,hold=sum(r['phase']=='hold' for r in rows),
               speed=float(speed[0]),peak=float(speed.max()),start=float(xte[0]),end=float(xte[-1]),
               max_error=float(abs(xte).max()),late=float(abs(xte[-12:]).mean()),collisions=len(rec.collisions))
        s.update(requested_mps=speed0,offset0=dy,cruise_kmh=cruise,start_index=start_index,heading0=da,settle=float(np.mean(abs(xte[25:55]))),
                 dist=float(np.linalg.norm(np.diff(np.array([r['label_pose']['xyz_m'][:2] for r in rows]),axis=0),axis=1).sum()),
                 turn=float(np.rad2deg(np.unwrap([r['label_pose']['yaw_rad'] for r in rows])[-1]-rows[0]['label_pose']['yaw_rad'])))
        s['valid']=bool(len(rows)>=164 and np.max(np.diff([r['sim_time_s'] for r in rows]))<.16 and
                         speed.max()>1.9 and not rec.collisions and s['max_error']<1.95)
        atomic(root/'record.json',dict(stats=s,rows=rows,calibration=calibration,direction_error=da))
        return s
    finally:
        for a in reversed(sensors):
            a.stop()
            a.destroy()
        ego.destroy()
        world.tick()


def run(mode,limit):
    sites=json.loads((OUT/'corridors.json').read_bytes())
    assert mode in ('laser','rgb')
    _,world=connect()
    original=world.get_settings()
    assert not original.synchronous_mode
    settings=world.get_settings()
    settings.synchronous_mode=True
    settings.fixed_delta_seconds=DT
    settings.no_rendering_mode=mode=='laser'
    settings.tile_stream_distance=370
    settings.actor_active_distance=300
    settings.deterministic_collisions=True
    start=time.monotonic()
    records=[]
    try:
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        for index,site in enumerate(sites[:limit]):
            for variant in ('launch','recover'):
                try:
                    item=episode(world,site,variant,index,mode)
                except RuntimeError as error:
                    if 'road collision did not stream' not in str(error) and 'Road mesh unavailable' not in str(error):
                        raise
                    # Document a missing measurement. No generated trajectory.
                    tag=site['tag']+'-'+variant
                    item=dict(id=tag,split=site['split'],variant=variant,kind=site['kind'],
                              mode=mode,n=0,valid=False,error=str(error))
                    atomic(OUT/mode/tag/'record.json',dict(stats=item))
                print(item)
                records.append(item)
                atomic(WEB/(mode+'.json'),dict(elapsed=time.monotonic()-start,records=records,planned=len(sites)*2))
    finally:
        world.apply_settings(original)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
