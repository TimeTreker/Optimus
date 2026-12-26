"""Read-only, loopback-published viewer for the isolated V1.3 comparison."""
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

OUT = Path('/result')
ROOT = Path('/job')
MANIFEST = json.loads((ROOT/'manifest.json').read_text())
BY_TAG = {e['tag']:e for e in MANIFEST['train']}
TAGS = json.loads(Path('/diag/shards.json').read_text())['first_shard_subsets'][0]['tags']
SOURCES = ('native','lidar')
VIEWS = ('front','rear','left','right')


def read(p):
    return json.loads(p.read_text()) if p.exists() else None


@lru_cache(28)
def images(tag):
    e = BY_TAG[tag]
    with np.load(ROOT/'ego'/(e['sha']+'.npz'),allow_pickle=False) as z:
        return z['files'].astype(str),z['frame']


@lru_cache(2)
def arrays(source):
    with np.load(OUT/('study-'+source)/'trajectories.npz',allow_pickle=False) as z:
        return dict(z)


def status():
    data = {}
    for source in SOURCES:
        study = OUT / ('study-'+source)
        done = read(study/'results.json')
        data[source] = dict(complete=bool(done),progress=read(study/'progress.json'))
        if done:
            data[source]['counts'] = [done['frames'],done['active'],done['complete']]
            data[source]['metrics'] = {k:{s:rows[s] for s in ('pid','expert_fit','moving','slow',
                                                'near_straight','left','right')}
                                       for k,rows in done['metrics'].items()}
        else:
            data[source]['last'] = (read(study/'interim.json') or {}).get('completed',[])
    data['replay'] = sum((read(OUT/(tag+'.json')) or {}).get('frames',0) for tag in TAGS)
    data['tags'] = TAGS
    return data


def segment(source,tag,seed):
    if source not in SOURCES or seed not in ('1701','1702','1703') or tag not in TAGS:
        raise ValueError('selection')
    if not (OUT/('study-'+source)/'results.json').exists():
        raise ValueError('incomplete')
    z = arrays(source)
    idx = np.flatnonzero(z['cid']==TAGS.index(tag))
    if not np.array_equal(z['frame'][idx],images(tag)[1]):
        raise ValueError('frame mismatch')
    keys = ['single_cv_'+seed,'single_turn_'+seed,'six_turn_'+seed,'ctrv']
    if 'frozen_e2' in z:
        keys.append('frozen_e2')
    rows=[]
    for i in idx:
        # Only complete paired frames are shown, including the explicit clip offset.
        if z['valid'][i]:
            rows.append([int(i-idx[0]),int(z['frame'][i]),float(z['speed'][i]),
                         *[z[k][i].astype(float).round(5).tolist() for k in ['truth',*keys]]])
    return rows


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        req = urlparse(self.path)
        query = parse_qs(req.query)
        try:
            mime = 'application/json; charset=utf-8'
            if req.path=='/':
                data = Path('acs_v13_review.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif req.path=='/architecture.svg':
                mime='image/svg+xml'
                data=Path('/architecture.svg').read_bytes()
            elif req.path=='/status':
                data=json.dumps(status(),allow_nan=False).encode()
            elif req.path=='/clip':
                data=json.dumps(segment(query['source'][0],query['tag'][0],query['seed'][0]),allow_nan=False).encode()
            elif req.path=='/image':
                tag,offset,view=query['tag'][0],int(query['i'][0]),query['view'][0]
                if tag not in TAGS or view not in VIEWS or not 0<=offset<BY_TAG[tag]['n']:
                    raise ValueError('unavailable')
                folder=Path(BY_TAG[tag]['folder'])
                rel=images(tag)[0][offset,('front','left','right','rear').index(view)]
                pic=(folder/rel).resolve()
                if folder.resolve() not in pic.parents or pic.suffix.lower() not in ('.jpg','.jpeg','.png'):
                    raise ValueError('invalid image')
                data=pic.read_bytes()
                mime='image/png' if pic.suffix.lower()=='.png' else 'image/jpeg'
            else:
                self.send_error(404)
                return
        except (ValueError,IndexError,KeyError,FileNotFoundError):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','private,max-age=3600' if mime.startswith('image/') else 'no-store')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def log_message(self,*args):
        pass


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
