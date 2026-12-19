"""Local, read-only camera / memory review. Every trace belongs to a frozen checkpoint."""
import json
import re
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import gzip
import numpy as np

from serve_metis_query import Handler, MANIFEST, VIEW, read, sequence
from metis_joint_data import RIG, CAMERAS
from lidar_camera_alignment import silhouettes, project
from score_lidar_alignment import BIAS

PREVIOUS = Path('/previous/viewer')
PARENT = Path('/parent/viewer')
TRAIN = dict(base=Path('/original'), query=PREVIOUS, context=PARENT, guarded=VIEW)
SCORES = dict(base=PREVIOUS, query=PREVIOUS, context=PARENT, guarded=VIEW, control=VIEW)
LIVE = ('limit', 'completed', 'stale', 'best', 'total', 'steps', 'frames', 'device', 'phase', 'speed', 'epoch', 'curve', 'updated', 'losses', 'clip', 'lr')


def status():
    arms = {}
    for key, source in TRAIN.items():
        state = read(source / 'live.json', {})
        folder = SCORES[key]
        run = read(folder / (key+'.json'), {})
        done = {c['tag']: c['n'] for c in run.get('clips', [])}
        progress = sum(done.values())
        for path in (folder / key).glob('*.partial.json'):
            if path.name.split('.')[0] not in done:
                progress += read(path, {'n': 0})['n']
        arms[key] = dict(live={k:state.get(k) for k in LIVE}, count=progress, done=done,
                         complete=run.get('complete',False), model=run.get('model'),
                         last=(state.get('history') or [None])[-1],
                         summary=run.get('summary') if run.get('complete') else None)
    ctrl = read(VIEW / 'alignment.json', {})
    fork = read(VIEW / 'fork.json')
    device=read(VIEW/'device.json',{})
    return dict(arms=arms, now=time.time(), device={k:device.get(k) for k in ('next','device','checked','switching')}, paired=read(VIEW / 'paired-summary.json'),
                previous=read(VIEW/'losses.json'),density=read(VIEW/'sparsity.json'),
                attention=read(VIEW/'context-age.json'),combined=read(VIEW/'paired-density.json'),control={e['tag']:e['frames'] for e in ctrl.get('clips', [])},
                clips=[dict(tag=t, n=e['end']-e['begin']) for t,e in MANIFEST.items()],
                start=fork['start'], target=fork['end'])


def edge_points(tag,index,name):
    root,items=sequence(tag)
    cloud=np.load(root/items[index]['files']['lidar'],allow_pickle=False)
    points=silhouettes(cloud,RIG['lidar'])
    with gzip.open(VIEW/'alignment'/(tag+'.json.gz'),'rt') as f:
        row=json.load(f)['rows'][index]
    assert row['frame']==items[index]['frame']
    with gzip.open(VIEW/'submap'/(tag+'.json.gz'),'rt') as f:
        bank=json.load(f)['rows'][index]
    assert bank['frame']==row['frame']
    observed=len(points)
    points=np.concatenate((points,np.array(bank['extra'],'f4').reshape(-1,3)/100.))
    sensor=RIG[name]
    i=CAMERAS.index(name)
    result=[]
    for j,signs in enumerate(BIAS):
        yaw=sensor['mount']['yaw_deg']+signs[i]
        chosen=yaw+row['readings'][j][i]['delta']
        # Draw exactly the points inside the intersection of the search frusta.
        from lidar_camera_alignment import CameraYaw
        a,b,d=project(points,sensor,yaw+CameraYaw.delta)
        keep=((d>1.)&(a>=2)&(a<477)&(b>=2)&(b<267)).all(0)
        aligned=yaw+bank['readings'][j][i]['delta']
        u,v,z=project(points[keep],sensor,[yaw,chosen,aligned])
        result.append(np.round(np.stack((u[0],v[0],u[1],v[1],z[0],u[2],v[2],np.flatnonzero(keep)>=observed),1),2).tolist())
    return dict(frame=row['frame'],points=result)


class CameraHandler(Handler):
    def do_GET(self):
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?', self.headers.get('Host','')):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == '/':
            return self.out('text/html; charset=utf-8', Path('metis_guarded.html').read_bytes())
        if path == '/guarded.js':
            return self.out('text/javascript; charset=utf-8', Path('metis_guarded.js').read_bytes())
        if path == '/losses.json':
            return self.out('application/json',(VIEW/'losses.json').read_bytes())
        if path == '/camera.js':
            return self.out('text/javascript; charset=utf-8', Path('metis_camera.js').read_bytes())
        if path == '/review.css':
            css = Path('metis_query.html').read_text().split('<style>',1)[1].split('</style>',1)[0]
            return self.out('text/css; charset=utf-8', css.encode())
        if path == '/status.json':
            return self.out('application/json', json.dumps(status(),allow_nan=False).encode())
        if path in ('/metrics.json','/van.js','/query.js') or path.startswith('/camera/'):
            return super().do_GET()
        m = re.fullmatch(r'/edges/(dev-\d+)/(\d{1,4})/(front|left|right|rear)\.json',path)
        if m and m[1] in MANIFEST:
            try:
                data=edge_points(m[1],int(m[2]),m[3])
            except (ValueError,IndexError,OSError):
                return self.send_error(404)
            return self.out('application/json',json.dumps(data,allow_nan=False).encode(),cache=True)
        m = re.fullmatch(r'/data/(base|query|guarded|context|control)/(dev-\d+)\.json', path)
        if m and m[2] in MANIFEST:
            if m[1]=='control':
                with gzip.open(VIEW/'alignment'/(m[2]+'.json.gz'),'rt') as f:
                    rows=json.load(f)['rows']
                with gzip.open(VIEW/'submap'/(m[2]+'.json.gz'),'rt') as f:
                    bank=json.load(f)['rows']
                for a,b in zip(rows,bank,strict=True):
                    assert a['frame']==b['frame']
                    a.update(combined=b['readings'],stats=b['stats'])
                return self.out('application/json',gzip.compress(json.dumps(rows).encode(),compresslevel=1),
                                zipped=True,cache=True)
            folder = m[1]
            file = SCORES[m[1]] / folder / (m[2]+'.json.gz')
            if file.is_file():
                return self.out('application/json', file.read_bytes(), zipped=True, cache=True)
        self.send_error(404)


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000), CameraHandler).serve_forever()
