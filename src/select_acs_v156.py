"""Choose fresh collection corridors only from unlocked training roads."""
import json
from pathlib import Path
import math
import numpy as np
from scipy.spatial import cKDTree
from road_network import load_network
from town15_intent import town,mission
from route_acs_v153 import atomic,mission_plan
from sparse_nav import SDRouteProgress
import carla

OUT=Path('/out56')
def read(p):
    return json.loads(Path(p).read_bytes())


def run():
    m=read('/job/manifest.json')
    assert m['locked']==len(read('/locks.json')['sites'])==6
    sites={s['id']:s for f in ('/paths.json','/out/recordings.json') for s in read(f)['sites']}
    old={e['tag'] for e in read('/out53/routes.json')['train']}
    net=load_network('/maps/Town15-navigation.osm')
    protected=[np.asarray(sites[e['route']]['path'])[:,:2] for e in m['dev']]
    for key in ('06','07'):
        route=read('/routes/bev-suite-v1/town15-bev-'+key+'.json')
        path=net.plan(route)[0]['sd_route']['points']
        pts=[town().geolocation_to_transform(carla.GeoLocation(*point)) for point in path]
        protected.append(np.array([[p.x,p.y] for p in pts]))
    previous=read('/out54/corridors.json')+read('/out55/corridors.json')
    old.update(s['tag'] for s in previous)
    protected.extend(np.asarray(s['road'])[:,:2] for s in previous if s['split']=='hold')
    tree=cKDTree(np.concatenate(protected))
    options={}
    for e in m['train']:
        if e['name']!='scale' or e['tag'] in old or e['path'] in options:
            continue
        site=sites[e['route']]
        if site['distance_to_frozen_sites_m']<75: continue
        way=np.asarray(site['path'])
        if tree.query(way[:,:2])[0].min()<78.: continue
        if len(way)<33:continue
        angle=np.unwrap(np.deg2rad(way[:,3]))
        span=min(30,len(way)-2)
        changes=np.rad2deg(np.diff(angle[:span+1]))
        if np.max(abs(np.diff(angle)))>.32:continue
        turn=float(changes.sum())
        arc=float(np.abs(changes).sum())
        longest=max(abs(np.cumsum(changes)).max(),1)
        if abs(turn)>155:continue
        extended=float(np.minimum(abs(changes),5.).sum())
        options[e['path']]=dict(path_id=e['path'],tag=e['tag'],start=0,yaw=turn,arc=arc,extended=extended,
                                pitch=float((way[0,4]+180)%360-180),road=site['path'],guard=site['distance_to_frozen_sites_m'])
    print('eligible',len(options),[(s,sum(p['yaw']*s>35 for p in options.values())) for s in (-1,1)])
    picked=[]
    # Use the same held-out geography, with fresh physical trajectories.
    for p in previous:
        if p['split']!='hold' or p['kind'] not in ('left','right','bend','ordinary'):
            continue
        if p['kind']=='bend':
            p['kind']='left' if p['yaw']<0 else 'right'
        picked.append(p)
    assert len(picked)==6
    n=4
    for kind,sign in [('right',1),('left',-1),('ordinary',0)]:
        def rank(p):
            if sign:
                return .66*p['extended']+.34*sign*p['yaw']-.65*abs(86-sign*p['yaw'])-.2*p['arc']-.4*abs(p['pitch'])
            return -p['arc']-.1*abs(p['pitch'])
        valid=0
        for p in sorted(options.values(),key=rank,reverse=True):
            if sign and p['yaw']*sign<16 or not sign and p['arc']>26:continue
            if any(cKDTree(np.array(o['road'])[:,:2]).query(np.array(p['road'])[:,:2])[0].min()<(62. if o['split']=='hold' else 9.) for o in picked):continue
            route=mission(dict(route={'id':p['tag']},site={'path':p['road']}))['route']
            try:trip=mission_plan(net,route)
            except ValueError:continue
            sd=SDRouteProgress(trip['sd_route'])
            if not 47.<sd.distances[-1]<155.:continue
            # Train and hold-out drives are separated by corridor.
            p.update(kind=kind,trip=trip,split='train')
            picked.append(p)
            print(p['tag'],kind,p['split'],round(p['yaw'],1),round(p['pitch'],1),round(p['guard'],1))
            valid+=1
            if valid==n:break
    assert len(picked)==18
    atomic(OUT/'corridors.json',picked)


if __name__=='__main__':
    run()
