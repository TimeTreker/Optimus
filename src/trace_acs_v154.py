"""Offline measurements. Map geometry, future trajectories and labels never enter live driving."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import carla
from town15_intent import town
from route_acs_v153 import atomic

OUT=Path('/out54')
WEB=OUT/'web'
OLD=Path('/out53')


def select(path,speed):
    pts=[p for p in path if p[0]>.65]
    return next((p for p in pts if math.hypot(*p[:2])>=max(2.8,1.1*speed)),pts[-1] if pts else None)


def frames(model,root,mode,num):
    folder=root/mode/num
    report=json.loads((folder/'run.json').read_bytes())
    rows=[json.loads(t) for t in (folder/'run.jsonl').read_bytes().splitlines()]
    out=[]
    for row in rows:
        loc=carla.Location(*row['ego_pose']['xyz_m'])
        yaw=row['ego_pose']['yaw_deg']
        wp=town().get_waypoint(loc,project_to_road=True,lane_type=carla.LaneType.Driving)
        right=wp.transform.get_right_vector()
        delta=loc-wp.transform.location
        cross=delta.x*right.x+delta.y*right.y
        err=(yaw-wp.transform.rotation.yaw+180)%360-180
        q=dict(t=row['sim_time_s'],frame=row['frame'],sensor=row['sensor_frame'],speed=row['speed_mps'],
               along=(row.get('command') or {}).get('sd_progress_m'),yaw=yaw,lateral_right=cross,
               half_width=wp.lane_width*.5,heading_error_right=err,source=row['source'],
               throttle=row['control']['throttle'],brake=row['control']['brake'],steer=row['control']['steer'])
        if row.get('prediction'):
            p=row['prediction']
            path=p['path']
            # Use the sensor-time speed where logged. Telemetry and inference
            # may have different cadences, so the point is diagnostic.
            v=next((r['speed_mps'] for r in rows if r['frame']==row['sensor_frame']),row['speed_mps'])
            point=select(path,v)
            x,y=point[:2] if point else (0.,0.)
            q.update(x1=path[1][0],x3=path[5][0],y3_right=path[5][1],aim_x=x,aim_right=y,
                     curvature=2*y/max(x*x+y*y,3.),no_forward=point is None,
                     lag_steps=row['frame']-row['sensor_frame'])
            road=p['native'].get('road')
            if road:
                local=[z for z in road if z[8] and z[4]>=0]
                q['route_right_2m']=-40*local[min(1,len(local)-1)][1]
                q['route_right_near_aim']=-40*min(local,key=lambda a:abs(a[4]*40-math.hypot(x,y)))[1]
                q['ahead_turn']=any(z[5] or z[6] for z in local)
                q['end_flag']=any(z[7] for z in local)
        out.append(q)
    items=[r for r in out if 'x1' in r]
    def first(pred):
        return next((r['t'] for r in items if pred(r)),None)
    stats=dict(result=report['result'],distance=report['traveled_m'],goal=report['goal_distance_m'],
               frames=len(rows),predictions=len(items),unique_sensors=len(set(r['sensor'] for r in items)),
               first=items[0]['t'],x1=items[0]['x1'],below=sum(i['x1']<.35 for i in items),
               no_forward=sum(i['no_forward'] for i in items),throttle=sum(i['throttle']>0 for i in items),
               high_left=sum(i['steer']<=-.47 for i in items),near_limit=first(lambda r:r['steer']<=-.47),
               conflict=first(lambda r:r['aim_right']<0 and r.get('route_right_near_aim',0)>.05),
               departure=first(lambda r:abs(r['lateral_right'])>r['half_width']),last_cross=items[-1]['lateral_right'],
               progress=max(i['along'] for i in items),collisions=len(report['collisions']))
    print(model,mode,num,stats)
    return dict(stats=stats,rows=out)


def analyze():
    completed='final' in sys.argv
    dest=WEB/('comparison.json' if completed else 'diagnosis.json')
    roots={'v12':Path('/base'),'v153':OLD/'web'}
    if completed:
        roots['v154']=WEB
    records={k:{mode+num:frames(k,v,mode,num) for mode in ('drive','rolling') for num in ('06','07')}
             for k,v in roots.items()}
    with np.load(OLD/'cuda/dev.npz') as f:
        start=f['category']=='start'
        ego=f['ego'][start,0]
        print('dev median and range',np.percentile(ego,[0,50,100],axis=0))
        stats=dict(samples=len(ego),zero=int((ego[:,0]==0).sum()),moving=float((ego[:,0]*12).mean()),
                   accel=float(ego[:,4].mean()*6),min1=float(f['y'][start,0,1,0].min()))
    records['dev']=stats
    atomic(dest,records)


if __name__=='__main__':
    analyze()
