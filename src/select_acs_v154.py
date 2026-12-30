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

OUT=Path('/out54')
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
    tree=cKDTree(np.concatenate(protected))
    options={}
    for e in m['train']:
        if e['name']!='scale' or e['tag'] in old or e['path'] in options:
            continue
        site=sites[e['route']]
        if site['distance_to_frozen_sites_m']<75: continue
        way=np.asarray(site['path'])
        if tree.query(way[:,:2])[0].min()<78.: continue
        angle=np.unwrap(np.deg2rad(way[:,3]))
        dif=np.rad2deg(angle[7:16]-angle[:9])
        if np.max(abs(np.diff(angle)))>.32:continue
        k=int(np.argmax(abs(dif)))
        turn=float(dif[k])
        options[e['path']]=dict(path_id=e['path'],tag=e['tag'],start=k,yaw=turn,
                                pitch=float((way[k,4]+180)%360-180),road=site['path'][k:],
                                guard=site['distance_to_frozen_sites_m'])
    print('eligible',len(options))
    picked=[]
    for kind,sign,n in [('bend',-1,5),('bend',1,5),('slope',1,3),('slope',-1,3),('mild',1,4)]:
        def rank(p):
            if kind=='bend':return -abs(p['yaw']*sign-43)
            if kind=='slope':return p['pitch']*sign-.018*abs(p['yaw'])
            return -abs(abs(p['yaw'])-14)-.12*abs(p['pitch'])
        valid=0
        for p in sorted(options.values(),key=rank,reverse=True):
            if any(cKDTree(np.array(o['road'])[:,:2]).query(np.array(p['road'])[:,:2])[0].min()<78. for o in picked):continue
            route=mission(dict(route={'id':p['tag']},site={'path':p['road']}))['route']
            try:trip=mission_plan(net,route)
            except ValueError:continue
            sd=SDRouteProgress(trip['sd_route'])
            if not 40.<sd.distances[-1]<112.:continue
            # A short physical run only uses the start of a longer, fixed mission.
            p.update(kind=kind,trip=trip,split='hold' if valid==n-1 else 'train')
            picked.append(p)
            print(p['tag'],kind,p['split'],round(p['yaw'],1),round(p['pitch'],1),round(p['guard'],1))
            valid+=1
            if valid==n:break
    assert len(picked)>=14
    atomic(OUT/'corridors.json',picked)


if __name__=='__main__':
    run()
