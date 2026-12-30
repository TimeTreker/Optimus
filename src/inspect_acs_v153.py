"""Reproducible input demonstration. The slider follows the map, not a drive."""
import json
import math
from pathlib import Path
import numpy as np
from route_acs_v153 import OUT, road_packet, atomic
from sparse_nav import SDRouteProgress
from road_network import load_network


def inspect(number):
    mission=Path('/routes/bev-suite-v1/town15-bev-'+number+'.json')
    route,_=load_network('/maps/Town15-navigation.osm').plan(json.loads(mission.read_bytes()))
    sd=SDRouteProgress(route['sd_route'])
    assert route['anchors'][-1]['command']=='stop'
    distance=sd.distances[-1]
    steps=[]
    for s in [*range(math.ceil(distance)),distance]:
        sd.distance=s
        p,q=sd.point_at(max(s-1,0)),sd.point_at(s+1)
        bearing=math.atan2(q[0]-p[0],q[1]-p[1])
        pose=dict(vehicle=dict(speed_mps=0.),imu=dict(compass_rad=bearing,gyro_radps=[0.,0.,0.]))
        z=road_packet(sd,pose,True)
        assert z.shape==(33,9)
        assert (z[:,7].sum()==1)==(distance<=s+60)
        assert not z[z[:,8]==0].any()
        assert z[2,4]==0 and z[2,8]
        steps.append(dict(s=s,xy=sd.point_at(s),bearing=bearing,road=z.astype(float).round(6).tolist()))
    return dict(steps=steps,line=sd.points,turns=sd.turns)


if __name__=='__main__':
    packets={k:inspect(k) for k in ('06','07')}
    atomic(OUT/'web'/'routing.json',packets)
    for k,v in packets.items():
        print(k,v['steps'][-1]['s'],v['turns'],len(v['steps']))
