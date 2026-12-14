"""Local SD positioning for navigation. No motion controller, HD map, route or labels."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
import json,os,base64
import numpy as np
from sd_local_map import NavigationRoads,metric
from geometric_location import MARGIN,RESET_M,ConsensusFilter,rotation,observed_fields,match_scores

METRES=111319.49079
def translated(lat,lon,delta_xy):
    """Town15 tangent map x east, y south, coordinates in metres."""
    x,y=map(float,delta_xy)
    return float(lat-y/METRES),float(lon+x/(METRES*np.cos(np.deg2rad(41.5))))

def navigation_fix(pose,estimate,frame,timestamp,mission_id):
    lat,lon,compass=pose
    delta=-estimate.shift@rotation(compass).T
    out=translated(lat,lon,delta)
    source={'move':'sd_local_match','hold':'odom_hold'}.get(estimate.decision,'gnss')
    fix=dict(mission_id=mission_id,latitude=out[0],longitude=out[1],sim_time_s=timestamp,frame=frame,position_source=source)
    return dict(navigation_fix=fix,raw_gnss=[lat,lon],correction_east_north_m=[float(delta[0]),-float(delta[1])],
                **estimate.serialize())

def pack_topology(topology,field):
    """Exclude any navigation-derived roads, map IDs and model feedback from matching."""
    return dict(lanes=[{k:l[k] for k in ('id','center','confidence','age','source')} for l in topology['lanes']],
                successors=topology['successors'],surface=field,coordinate_frame='ego',units='m')

def differences(topology,roads,shift):
    """Local observations missing from the SD crop are hints, never edits to its road graph.
    In particular a lane missing from perception is not evidence of a closure.
    """
    result={'local_only':[],'direction_conflict':[]}
    if not roads or not topology:return result
    lanes=[l for l in topology['lanes'] if l['source']=='sensor' and l['confidence']>=.75]
    if not lanes:return result
    paths=np.asarray([v['center'] for v in lanes],'f4')
    p=paths[:,[1,4,7,10]]
    tangent=paths[:,[2,5,8,11]]-paths[:,[0,3,6,9]]
    tangent/=np.maximum(1.e-4,np.linalg.norm(tangent,axis=2,keepdims=True))
    lines=np.asarray([v['points'] for v in roads],'f4')+shift
    u=lines[:,1]-lines[:,0]
    length=np.linalg.norm(u,axis=1);u/=np.maximum(length[:,None],1.e-5)
    r=p[:,:,None]-lines[None,None,:,0]
    along=np.minimum(length,np.maximum(0,(r*u).sum(-1)))
    dist2=((r-u*along[...,None])**2).sum(-1)
    near=dist2<4.5**2
    same=(tangent@u.T)>.45
    opposite=(tangent@u.T)<-.6
    unmatched=(~near.any(-1)).sum(1)>=3
    conflict=(((near&opposite).any(-1))&~(near&same).any(-1)).sum(1)>=3
    for k,mask in [('local_only',unmatched),('direction_conflict',conflict)]:
        result[k]=[lanes[i]['id'] for i in np.flatnonzero(mask)]
    return result

def match_graph(topology):
    if topology.get('coordinate_frame')!='ego' or topology.get('units')!='m':
        raise ValueError('expected ego geometry in metres')
    lanes=topology['lanes']
    if not isinstance(lanes,list) or len(lanes)>128:raise ValueError('invalid topology')
    nodes={};segments=[];fresh=0
    for lane in lanes:
        center=np.asarray(lane['center'],'f4')
        if center.shape!=(12,2) or not np.isfinite(center).all() or np.abs(center).max()>150:
            raise ValueError('invalid lane geometry')
        if lane['source'] not in ('sensor','history') or not 0<=lane['age']<=1.51 or not 0<=lane['confidence']<=1:
            raise ValueError('invalid lane source, age or confidence')
        if lane['id'] in nodes:raise ValueError('repeated local ID')
        if lane['source']=='sensor':
            if lane['age']!=0:raise ValueError('invalid measurement age')
            fresh+=1
        nodes[lane['id']]=lane
        segments.append(lane)
    # A directed connection contributes only across a short observed gap.
    for link in topology['successors']:
        a=nodes[link['from']];b=nodes[link['to']]
        if a['source']!='sensor' or b['source']!='sensor':continue
        p=a['center'][-1];q=b['center'][0]
        if .3<np.linalg.norm(np.subtract(q,p))<3.:
            segments.append(dict(center=np.linspace(p,q,12),confidence=min(a['confidence'],b['confidence'],link['confidence'])))
    return dict(lanes=segments),fresh

class LocationService:
    """One instance per vehicle stream. Changing the mission resets temporal state."""
    def __init__(self,navigation):
        self.navigation=navigation
        self.reset()

    def reset(self):
        self.filter=ConsensusFilter()
        self.last=None

    def observe(self,mission_id,frame,sim_time_s,latitude,longitude,compass_rad,step,
                memory_topology=None,sd_available=True,gnss_accuracy_m=None):
        if not isinstance(mission_id,str) or not 1<=len(mission_id)<=80 or type(frame)!=int or frame<0:
            raise ValueError('invalid frame or mission')
        if type(sd_available)!=bool or len(step)!=4 or not np.isfinite([latitude,longitude,compass_rad,sim_time_s,*step]).all():
            raise ValueError('non-finite pose or invalid step')
        if not (-90<=latitude<=90 and -180<=longitude<=180):raise ValueError('invalid GNSS')
        if self.last and self.last[0]==mission_id:
            if frame<=self.last[1] or sim_time_s<=self.last[2]:raise ValueError('stale observation')
            dt=sim_time_s-self.last[2]
            if dt>.35 or abs(dt-step[0])>.02:self.filter.clear()
            if np.linalg.norm(metric(latitude,longitude)-self.last[3]-np.asarray(step[1:3])@rotation(self.last[4]).T)>RESET_M:
                self.filter.clear()
        else:self.filter.clear()
        pose=(latitude,longitude,compass_rad)
        roads=self.navigation.local(*pose,margin=MARGIN) if self.navigation and sd_available else []
        scores=None;hold=False
        if gnss_accuracy_m is not None and (not np.isfinite(gnss_accuracy_m) or gnss_accuracy_m<0):
            raise ValueError('invalid GNSS accuracy')
        if roads and memory_topology is not None and (gnss_accuracy_m is None or gnss_accuracy_m>1.):
            if 'surface_u8' in memory_topology:
                binary=base64.b64decode(memory_topology['surface_u8'],validate=True)
                field=np.frombuffer(binary,'u1').reshape(5,64,64).astype('f4')/255
            elif 'surface' in memory_topology:
                field=np.asarray(memory_topology['surface'],'f4')
            else:
                field=np.zeros((5,64,64),'f4')
                field[4]=.5
            if field.shape!=(5,64,64) or not np.isfinite(field).all() or field.min()<0 or field.max()>1.001:
                raise ValueError('invalid map probability layers')
            graph,fresh=match_graph(memory_topology)
            hold=True
            # Empty observations cannot establish location from the ego-position prior alone.
            if np.max(field[1])+np.max(field[3])>.05 or fresh:
                scores=match_scores(observed_fields(field,graph,validate=True),roads,validate=True)
        estimate=self.filter.estimate(scores,step,hold=hold)
        self.last=(mission_id,frame,sim_time_s,metric(latitude,longitude),compass_rad)
        report=navigation_fix(pose,estimate,frame,sim_time_s,mission_id)
        report['reason']=self.filter.reason
        report['differences']=differences(memory_topology if hold else None,roads,estimate.shift)
        return report

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*_):pass
    def reply(self,status,data):
        out=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(out)))
        self.end_headers()
        self.wfile.write(out)
    def do_GET(self):
        if self.path=='/health':
            self.reply(200,dict(status='ready',sd=self.server.node.navigation is not None))
        else:self.reply(404,dict(error='unknown endpoint'))
    def do_POST(self):
        if self.path!='/locate':
            self.reply(404,dict(error='unknown endpoint'));return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 1<=length<=1500000:raise ValueError('invalid input size')
            data=json.loads(self.rfile.read(length))
            result=self.server.node.observe(**data)
        except (KeyError,TypeError,ValueError,OverflowError,AttributeError) as e:
            self.reply(400,dict(error=str(e)));return
        self.reply(200,result)

def server(host,port,osm):
    node=LocationService(NavigationRoads(osm) if osm and Path(osm).is_file() else None)
    service=HTTPServer((host,port),Handler)
    service.node=node
    return service

if __name__=='__main__':
    with server('0.0.0.0',8081,
                os.getenv('SD_OSM','/maps/Town15-navigation.osm')) as app:
        print('Town15 location service ready on 8081',flush=True)
        app.serve_forever()
