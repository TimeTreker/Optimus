"""Freeze collection corridors, training expansion and model-selection folds before driving."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from acs_native_data import load,read,ROOT
from sparse_nav import SDRouteProgress
from route_acs_v153 import mission_plan,road_packet,atomic
from road_network import load_network
from town15_intent import town,mission
import carla

OUT=Path('/out57')
WEB=OUT/'web'


def matrix(sd,rows,terminal):
    packets=[]
    for row in rows:
        pos=row['gnss']
        sd.observe(pos['latitude'],pos['longitude'])
        packets.append(road_packet(sd,row,terminal))
    return np.stack(packets)


def run():
    m=read(ROOT/'manifest.json')
    assert m['locked']==len(read('/locks.json')['sites'])==6
    network=load_network('/maps/Town15-navigation.osm')
    sites={s['id']:s for f in ('/paths.json','/out/recordings.json') for s in read(f)['sites']}
    protected=[np.asarray(sites[e['route']]['path'])[:,:2] for e in m['dev']]
    for key in ('06','07'):
        route=read('/routes/bev-suite-v1/town15-bev-'+key+'.json')
        pts=network.plan(route)[0]['sd_route']['points']
        pts=[town().geolocation_to_transform(carla.GeoLocation(*p)) for p in pts]
        protected.append(np.array([[p.x,p.y] for p in pts]))
    old=read('/out56/corridors.json')
    indices=read('/out56/start-index.json')
    for p in old:p['start']=indices[p['tag']]
    train=[p for p in old if p['split']=='train']
    held=[p for p in old if p['split']=='hold']
    for p in held:protected.append(np.asarray(p['road'])[:,:2])
    protected.extend(np.asarray(p['road'])[:,:2] for p in read(OUT/'corridors.json') if p['split']=='tune')
    avoid=cKDTree(np.concatenate(protected))
    taken={e['tag'] for e in read('/out53/routes.json')['train']+read(OUT/'extra.json')}
    wait={r['tag'] for r in read(OUT/'source.json') if r['after_wait']}
    arr={}
    parts=[]
    for e in m['train']:
        key=e['tag']
        if key not in wait or key in taken or e.get('nearest',0)<75:continue
        rows,meta=load(e)
        pos=np.array([r['label_pose']['xyz_m'][:2] for r in rows])
        ok=avoid.query(pos)[0]
        motion=np.array([r['vehicle']['speed_mps'] for r in rows])
        from acs_native_data import times_of,targets
        y,v=targets(rows,times_of(rows))
        still=motion<.05
        a=np.arange(1,len(rows)+1)
        elapsed=a-np.maximum.accumulate(np.where(still,0,a))
        i=np.flatnonzero((elapsed>=10)&v[:,1]&(y[:,1,0]>=.5))[0]
        valid_back=np.flatnonzero((np.diff(times_of(rows))>150000)|(ok[:-1]<25))
        begin=max([int(p)+1 for p in valid_back if p<i]+[0])
        finish=min([int(p)+1 for p in valid_back if p>=i]+[len(rows)])
        start=max(int(i)-60,begin)
        end=min(int(i)+42,finish-11)
        end=start+(end-start)//6*6
        if i-start<10 or end-i<6 or ok[start:min(finish,end+31)].min()<25:continue
        try:trip=mission_plan(network,mission(meta)['route'])
        except ValueError:continue
        sd=SDRouteProgress(trip['sd_route'])
        arr[key]=matrix(sd,rows,trip['anchors'][-1]['command']=='stop')
        arr[key+'_frame']=np.array([r['frame'] for r in rows])
        parts.append(dict(tag=key,sha=e['sha'],start=start,end=end,n=e['n'],name='expert',split='train',
                          dist=float(ok[start:min(finish,end+31)].min())))
    print('wait-release',len(parts),len(wait),[e['tag'] for e in parts])
    np.savez(OUT/'wait.npz',**arr)
    atomic(OUT/'wait.json',parts)


if __name__=='__main__':
    run()
