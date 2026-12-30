"""Independent acquisition audit. Label-pose calculations here are for review only."""
import sys
import numpy as np
from data_acs_v155 import OUT, WEB, N, read
from route_acs_v153 import atomic


def inspect(site,mode):
    path=OUT/mode/(site['tag']+'-recover')
    rec=read(path/'record.json')
    s=rec['stats']
    assert s['split']==site['split'] and s['kind']==site['kind']
    if not s['valid']:
        return dict(**s,used=0)
    rows=rec['rows']
    assert len(rows)==s['n'] and rows[N-1]['sim_time_s']+3.075<rows[-1]['sim_time_s']
    required={'lidar'}
    if mode=='rgb':
        required.update(('front','left','right','rear'))
    times=np.array([r['sim_time_s'] for r in rows])
    assert (0<np.diff(times)).all() and np.diff(times).max()<.16
    for key in required:
        files=[path/r['files'][key] for r in rows]
        assert len(set(files))==len(files) and all(p.stat().st_size for p in files)
    yaw=np.unwrap([r['label_pose']['yaw_rad'] for r in rows[:N]])
    lateral=np.abs([r['offset_right'] for r in rows[:N]])
    return dict(**s,used=N,abs_yaw_travel_deg=float(np.rad2deg(abs(np.diff(yaw)).sum())),
                abs_offset_m=[float(lateral[a:b].mean()) for a,b in [(0,24),(24,60),(60,N)]],
                training_eligible=s['split']=='train')


def audit(modes):
    sites=read(OUT/'corridors.json')
    assert len({s['path_id'] for s in sites})==len(sites)==16
    result={'intervals_s':[[0,2.4],[2.4,6],[6,12.6]],'clips':[],'summary':{}}
    for m in modes:
        clips=[inspect(s,m) for s in sites]
        result['clips'].extend(clips)
        for split in ('train','hold'):
            ok=[r for r in clips if r['valid'] and r['split']==split]
            result['summary'][m+'_'+split]=dict(n=len(ok),frames=sum(r['n'] for r in ok),
                usable=sum(r['used'] for r in ok),dist_m=sum(r['dist'] for r in ok),
                kinds={kind:sum(r['kind']==kind for r in ok) for kind in ('left','right','ordinary')},
                offset_m=np.mean([r['abs_offset_m'] for r in ok],axis=0).tolist())
    print(result['summary'])
    atomic(WEB/'audit.json',result)


if __name__=='__main__':
    audit(sys.argv[1:] or ['laser','rgb'])
