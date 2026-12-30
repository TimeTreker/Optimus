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
    previous=read('/out54/corridors.json')+read('/out55/corridors.json')+old
    used={e['tag'] for e in read('/out53/routes.json')['train']}|{p['tag'] for p in previous}
    avoid=cKDTree(np.concatenate(protected))
    legacy=[np.array(p['road'])[:,:2] for p in previous]
    for e in m['train']:
        if e['tag'] in used:
            rows,_=load(e)
            legacy.append(np.array([r['label_pose']['xyz_m'][:2] for r in rows]))
    extra=[]
    census={e['tag']:e for e in read(OUT/'source.json')}
    rng=np.random.default_rng(157)
    scale=[e for e in m['train'] if e['name']=='scale' and e['tag'] not in used]
    rng.shuffle(scale)
    for e in scale:
        site=sites[e['route']]
        xy=np.array(site['path'])[:,:2]
        if e['gaps'] or e['n']<184 or site['distance_to_frozen_sites_m']<75:continue
        if avoid.query(xy)[0].min()<78:continue
        extra.append(e)
    print('unlocked extra roads',len(extra))
    legacy=[np.asarray(s['road'])[:,:2] for s in train]
    tune=[]
    for e in sorted(extra,key=lambda e:-cKDTree(np.concatenate(legacy)).query(np.array(sites[e['route']]['path'])[:,:2])[0].min()):
        s=sites[e['route']]
        way=np.array(s['path'])
        separation=float(cKDTree(np.concatenate(legacy)).query(way[:,:2])[0].min())
        if len(way)<33 or separation<35:continue
        a=np.unwrap(np.deg2rad(way[:,3]))
        if np.abs(np.diff(a)).sum()>1.9:continue
        rows,meta=load(e)
        try:trip=mission_plan(network,mission(meta)['route'])
        except ValueError:continue
        if SDRouteProgress(trip['sd_route']).distances[-1]<47:continue
        i=np.argmin(np.linalg.norm(way[:,:3]-rows[0]['label_pose']['xyz_m'],axis=1))
        if i>len(way)-24:i=0
        p=dict(path_id=e['path'],start=int(i),tag=e['tag'],trip=trip,kind='ordinary',split='tune',
               road=s['path'],guard=s['distance_to_frozen_sites_m'])
        print('test corridor',e['tag'],separation)
        tune.append(p)
        legacy.append(way[:,:2])
        protected.append(way[:,:2])
        if len(tune)==3:break
    assert len(tune)==3 and len(train)==12 and len(held)==6
    corridors=train[:1]+tune+held+train[1:]
    assert len({p['path_id'] for p in corridors})==len(corridors)
    atomic(OUT/'corridors.json',corridors)
    print('physical',[(s['tag'],s['split']) for s in corridors])
    avoid=cKDTree(np.concatenate(protected))
    experts=[e for e in m['train'] if e['name']=='expert' and e['tag'] not in used
             and e['nearest']>=75 and e['n']>=184 and not e['gaps']]
    rng.shuffle(experts)
    experts.sort(key=lambda e:-census[e['tag']]['sustained'])
    records=[]
    skip=[]
    arrays={}
    for name,pool,limit in [('scale',extra,84),('expert',experts,12)]:
        i=0
        for e in pool:
            if e['tag'] in {s['tag'] for s in corridors}:continue
            rows,meta=load(e)
            xy=np.array([r['label_pose']['xyz_m'][:2] for r in rows])
            dist=float(avoid.query(xy)[0].min())
            if dist<55:continue
            try:trip=mission_plan(network,mission(meta)['route'])
            except ValueError:
                skip.append(e['tag'])
                continue
            sd=SDRouteProgress(trip['sd_route'])
            if sd.distances[-1]<5:continue
            key=e['tag']
            arrays[key]=matrix(sd,rows,trip['anchors'][-1]['command']=='stop')
            arrays[key+'_frame']=np.array([r['frame'] for r in rows])
            records.append(dict(tag=key,sha=e['sha'],n=e['n'],name=name,dist=dist,
                                split='tune' if i<6 and name=='scale' else 'train'))
            i+=1
            if i==limit:break
        print(name,i)
    assert len(records)>=64
    np.savez(OUT/'extra.npz',**arrays)
    atomic(OUT/'extra.json',records)
    info=dict(train=sum(r['n'] for r in records if r['split']=='train'),
         train_clips=sum(r['split']=='train' for r in records),tune=sum(r['n'] for r in records if r['split']=='tune'),
         minimum=min(r['dist'] for r in records),unrouted=skip,
         split={k:[s['tag'] for s in corridors if s['split']==k] for k in ('train','tune','hold')})
    atomic(WEB/'prepare.json',info)
    print(info)


if __name__=='__main__':
    run()
