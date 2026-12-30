"""Post-run diagnostics. Measured lane tangent and hindsight never reach METIS."""
import json
import math
import sys
from pathlib import Path
import numpy as np
import carla
from route_acs_v153 import atomic
from town15_intent import town
from trace_acs_v154 import select

WEB=Path('/out56/web')
REF={'v154':Path('/out54/web'),'v155':Path('/out55/web'),'mean':Path('/mean/web')}


def read(p):
    return json.loads(p.read_bytes())


def point(r):
    p=r['prediction']
    if not p:
        return {}
    target=select(p['path'],r['measured_speed'])
    a=np.array(p['native']['road'])
    a=a[(a[:,8]>0)&(a[:,4]>=0)]
    v=float(p['path'][1][0])
    target_speed=float(np.clip(np.mean([u[2] for u in p['path'][:2]]),0,4.2))
    q=dict(x1=v,target_speed=target_speed,no_point=target is None,low=target_speed<.35,reset=p['native']['first_read'])
    if target is None:
        return q
    x,y=target[:2]
    d=math.hypot(x,y)
    ref=float(np.interp(d,a[:,4]*40,-40*a[:,1]))
    q.update(aim_x=x,aim_right=y,ref=ref,gap=y-ref)
    return q


def summarize(rows):
    v=[r for r in rows if r.get('gap') is not None]
    return dict(n=len(rows),aims=len(v),left=sum(r['steer']<0 for r in rows),
                right=sum(r['steer']>0 for r in rows),fresh=sum(r['fresh'] for r in rows),
                throttle=sum(r['throttle']>0 for r in rows),brake=sum(r['brake']>0 for r in rows),
                aim_right=sum(r['tangent']>0 for r in v),below=sum(r.get('low',False) for r in rows),
                gap=float(np.mean([r['gap'] for r in v])) if v else None,
                heading=float(np.mean([r['heading'] for r in rows])) if rows else None,
                saturated=sum(abs(r['steer'])>=.479 for r in rows))


def run(path,archive=False):
    report=read(path/'run.json')
    rows=[json.loads(line) for line in (path/'run.jsonl').read_bytes().splitlines()]
    assert not report['expert_used'] and report['camera'] and rows
    summary=dict(distance=report['traveled_m'],goal=report['goal_distance_m'],result=report['result'],
                 collisions=len(report['collisions']),updates=report['model_updates'],lidar=report['lidar_guard_ticks'],
                 stale=report['stale_sensor_ticks'],observed=len({r['sensor_frame'] for r in rows if r['prediction']}),
                 start=next((r['sim_time_s'] for r in rows if r['speed_mps']>.45),None))
    if archive:
        summary.update(missing=summary['updates']-summary['observed'],logged=len(rows))
        return summary
    acts=[r for r in rows if r['applied_tick']]
    assert all(b['frame']==a['frame']+1 and abs(b['sim_time_s']-a['sim_time_s']-.05)<1e-6
               for a,b in zip(acts,acts[1:]))
    assert all(r['sensor_frame']<=r['frame'] for r in acts)
    assert len(acts)>0 and all(r['applied_tick'] for r in rows[:len(acts)])
    metric=[]
    for r in acts:
        pose=r['ego_pose']
        loc=carla.Location(*pose['xyz_m'])
        wp=town().get_waypoint(loc,project_to_road=True,lane_type=carla.LaneType.Driving)
        d=loc-wp.transform.location
        right=wp.transform.get_right_vector()
        lateral=d.x*right.x+d.y*right.y
        error=(pose['yaw_deg']-wp.transform.rotation.yaw+180)%360-180
        q=dict(t=r['sim_time_s'],frame=r['frame'],sensor=r['sensor_frame'],read=r['update'],
               speed=r['speed_mps'],measured=r['measured_speed'],fresh=r['fresh'],source=r['source'],
               traveled=r['traveled_m'],progress=(r.get('command') or {}).get('sd_progress_m'),wheel=r['wheel_deg'][0],
               throttle=r['control']['throttle'],brake=r['control']['brake'],steer=r['control']['steer'],
               heading=error,lateral=lateral,half=wp.lane_width/2,**point(r))
        if 'gap' in q:
            a=math.radians(error)
            q['tangent']=q['aim_x']*math.sin(a)+q['aim_right']*math.cos(a)
        metric.append(q)
    p=[r for r in metric if 'x1' in r]
    assert len(p)>0 and 0<=report['model_updates']-sum(r['fresh'] for r in metric)<=1
    cross=next((r for r in p if abs(r['lateral'])>r['half']),None)
    end=(cross or p[-1])['t']
    first=[r for r in p if r['t']<1.5]
    one=[r for r in p if r['t']<1.]
    summary.update(ticks=len(acts),fresh=sum(r['fresh'] for r in acts),
          progress=max(r['progress'] or 0 for r in p),cross=cross['t'] if cross else None,
          side=('右' if cross['lateral']>0 else '左') if cross else None,
          first=p[0]['t'],x1=p[0]['x1'],slowest=min(r['x1'] for r in first),
          onset=next((r['t'] for r in p if r['brake']>0 and r['source']=='learned'),None),
          first_second=summarize(one),skipped=summarize([r for r in one if (r['frame']-acts[0]['frame'])%2]),
          final=summarize([r for r in p if end-2<r['t']<=end]))
    return dict(stats=summary,rows=metric)


def main(stage):
    if stage=='one':
        version,mode,number=sys.argv[2:5]
        assert version in (*REF,'v156') and mode in ('drive','rolling') and number in ('06','07')
        item=run(WEB/version/mode/number)
        atomic(WEB/version/(mode+number+'.json'),item)
        print(version,mode,number,item['stats'])
        return
    if stage=='archive':
        old={version:{mode+number:run(folder/mode/number,True) for mode in ('drive','rolling') for number in ('06','07')}
             for version,folder in REF.items()}
        atomic(WEB/'archive.json',old)
        print('old telemetry',[(k,v['drive07']['missing']) for k,v in old.items()])
        return
    output={}
    for version in (REF if stage in ('reference','partial') else ['v156']):
        output[version]={}
        for mode in ('drive','rolling'):
            for number in ('06','07'):
                key=mode+number
                if stage=='partial' and not (WEB/version/mode/number/'run.json').exists():
                    continue
                item=run(WEB/version/mode/number)
                output[version][key]=item['stats']
                atomic(WEB/version/(key+'.json'),item)
                print(version,key,item['stats'])
    atomic(WEB/(stage+'.json'),{k:val for k,val in output.items() if val})


if __name__=='__main__':
    main(sys.argv[1])
