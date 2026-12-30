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

OUT=Path('/out57')
WEB=OUT/'web'


from collect_acs_v156 import location,spawn,project


def policy(actor):
    return VehiclePIDController(actor,args_lateral={'K_P':1.45,'K_D':.10,'K_I':.015,'dt':DT},
                  args_longitudinal={'K_P':.9,'K_D':.05,'K_I':.05,'dt':DT},max_steering=.65)


def command(pid,actor,way,pose,step,target):
    pos=actor.get_location()
    d=pose[step:step+7]-[pos.x,pos.y]
    step+=int(np.argmin((d**2).sum(1)))
    goal=spawn(way[min(step+2,len(way)-1)],0.,0.)
    action=pid.run_step(float(3.6*target),SimpleNamespace(transform=goal))
    return action,step


def arc_position(pose,arc,x):
    seg=np.diff(pose,axis=0)
    along=np.clip(((x-pose[:-1])*seg).sum(1)/(seg**2).sum(1).clip(.001),0,1)
    dist=x-pose[:-1]-seg*along[:,None]
    i=int(np.argmin((dist**2).sum(1)))
    return float(arc[i]+(arc[i+1]-arc[i])*along[i])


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
    origin=site['start']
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
    with_lead=variant=='queue'
    rng=np.random.default_rng(15700+index*7+int(with_lead))
    dy,da=rng.uniform(-.22,.22),rng.uniform(-2.,2.)
    release=int(rng.integers(54,94)) if with_lead else int(rng.integers(1,13))
    stopping=release+int(rng.integers(92,140))
    depart=stopping+int(rng.integers(62,102))
    slow=float(rng.uniform(1.25,2.35))
    second=float(rng.uniform(1.4,2.65))
    speed0=0.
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
    leader=None
    pose=np.array(way)[:,:2]
    arc=np.r_[0,np.linalg.norm(np.diff(pose,axis=0),axis=1).cumsum()]
    try:
        if with_lead:
            j=int(np.searchsorted(arc,arc[i]+rng.uniform(7.3,9.8)))
            leadtype=('vehicle.mini.cooper','vehicle.sprinter.mercedes')[index%2]
            lbp=world.get_blueprint_library().find(leadtype)
            lbp.set_attribute('role_name','traffic')
            front=spawn(way[j],0.,0.)
            z=road_surface_height(world,front.location)
            if z is not None:front.location=carla.Location(x=front.location.x,y=front.location.y,z=max(front.location.z,z+.26))
            leader=world.try_spawn_actor(lbp,front)
            if leader is None:raise RuntimeError('lead spawn failed')
            lead_pid=policy(leader)
        q=SimpleQueue()
        calibration=attach(world,ego,q,sensors,lidar_only=laser)
        brake=carla.VehicleControl(brake=1.)
        ego.apply_control(brake)
        if leader:leader.apply_control(brake)
        for _ in range(30+index%6):
            world.tick()
        rec=Recorder(root,None,q,lidar_only=laser)
        pid=policy(ego)
        step=start_index
        total=500 if with_lead else 236
        cruising=min(float(rng.uniform(1.9,3.6)),(arc[-1]-arc[step]-4)/(total*DT))
        leader_data={}
        for tick in range(total+6):
            if leader:
                target=0. if tick<release or stopping<=tick<depart else slow if tick<stopping else second
                cmd2,j=command(lead_pid,leader,way,pose,j,target)
                leader.apply_control(cmd2 if target else brake)
                front=leader.get_location()
                rear=ego.get_location()
                gap=arc_position(pose,arc,[front.x,front.y])-arc_position(pose,arc,[rear.x,rear.y])
                if tick==0:ideal=gap
                # Demonstrator follows only the current motion and range of the lead.
                # No reference trajectory, flags or controls reach training inputs.
                v=leader.get_velocity().length()
                requested=float(np.clip(.95*v+.82*(gap-ideal),0.,3.05))
                moving=requested>.23 and gap>ideal-1.1
                phase='wait' if tick<release else 'follow' if tick<stopping else 'brake' if tick<depart else 'resume'
            else:
                requested=cruising
                moving=tick>=release
                phase='clear'
            cmd,step=command(pid,ego,way,pose,step,requested)
            if not moving:cmd=brake
            ego.apply_control(cmd)
            frame=world.tick()
            if tick<total:
                rec.mark(world.get_snapshot(),ego,cmd,phase)
                if leader:
                    leader_data[frame]=dict(gap=gap,speed=v)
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
        wait=sum(v<.05 and r['phase']=='wait' for r,v in zip(rows,speed))
        rest=sum(v<.05 and r['phase']=='brake' for r,v in zip(rows,speed))
        low=sum(.45<=v<2 for v in speed)
        s=dict(id=tag,split=site['split'],kind=site['kind'],mode='rgb',variant=variant,n=len(rows),
               speed=float(speed[0]),peak=float(speed.max()),wait=int(wait),rest=int(rest),low=int(low),
               planned=[release,stopping,depart],lead=leadtype if leader else None,
               max_error=float(abs(xte).max()),collisions=len(rec.collisions),
               dist=float(np.linalg.norm(np.diff(np.array([r['label_pose']['xyz_m'][:2] for r in rows]),axis=0),axis=1).sum()))
        s['valid']=bool(len(rows)>=total//2-2 and np.max(np.diff([r['sim_time_s'] for r in rows]))<.16
                        and not rec.collisions and s['max_error']<1.95 and speed.max()>.65)
        atomic(root/'record.json',dict(stats=s,rows=rows,calibration=calibration,traffic=leader_data))
        return s
    finally:
        for a in reversed(sensors):
            a.stop()
            a.destroy()
        if leader:leader.destroy()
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
            for variant in ('queue','clear'):
                try:
                    item=episode(world,site,variant,index,mode)
                except RuntimeError as error:
                    if 'lead spawn failed' not in str(error) and 'road collision did not stream' not in str(error) and 'Road mesh unavailable' not in str(error):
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
