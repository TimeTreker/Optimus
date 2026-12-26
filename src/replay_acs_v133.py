"""Read-only, single-request CPU replay against both V1.31 control weights."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import os
import threading
import json
import torch
import cv2
from acs_v113_loss import verified
from clock_acs_v132 import observations, Stream
from evaluate_acs_v131 import combine, png, score, setup, current_scan
from evaluate_acs_v133 import replay as network_replay
from metis_memory_v133 import setup as model
from test_acs_v132 import read, ROOT, TRIAL

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']


def replay(entry,limit,path):
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    trained=ck['progress']['trained']
    assert ck['progress']['scheme']=='Space-33'
    current=model('cpu').eval()
    current.load_state_dict(ck['model'],strict=True)
    del ck
    size=min(limit,entry['n'])
    yield dict(tag=entry['tag'],size=size,trained=trained)
    models=dict(v17=setup('cpu',ROOT/'groups/group-004.pt').eval(),
                initial=setup('cpu',ROOT/'extended/groups/group-045.pt').eval(),joint=current)
    clip=Stream(entry,0,hold=-1,drop=False)
    clock=list(observations(clip))
    labels=verified(entry['tag'],entry['sha'])
    clip.supervision.future.fill(-1)
    for f,pred in network_replay(models,'cpu',entry,size):
        i=f.index
        r=labels[i]
        assert r['frame']==f.frame and r['i']==i
        labels_i=clip.supervision.batch(i,i+1)
        assert bool(labels_i['valid'][0,0])==r['valid']
        maps=labels_i['maps'][0].numpy()
        truth=combine(labels_i['state'][0,0].numpy(),maps[:,1:])+32*(maps[:,0]&int(r['valid']))
        for z in r['cells']:
            k=z['k']
            assert truth[k]&3==z['old']
            truth[k]=(truth[k]&252)|z['new']
        cams=[base64.b64encode((Path(entry['folder'])/clip.files[i][v]).read_bytes()).decode()
              for v in ('front','rear','left','right')]
        d=dict(tag=entry['tag'],index=i,frame=f.frame,valid=r['valid'],path=entry.get('path',entry['route']),
               fresh=current_scan(f) is not None,split='custom',fixed=png(truth),cells=r['cells'],
               clock=clock[i],cams=cams,**pred)
        yield dict(rows=[score(d)])


class Handler(BaseHTTPRequestHandler):
    def answer(self,code):
        self.send_response(code)
        self.send_header('Access-Control-Allow-Origin',ORIGIN)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Type','application/x-ndjson')
        self.end_headers()

    def do_OPTIONS(self):
        if self.headers.get('Origin')!=ORIGIN:
            return self.send_error(403)
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin',ORIGIN)
        self.send_header('Access-Control-Allow-Methods','POST')
        self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.end_headers()

    def do_POST(self):
        if self.path!='/replay' or self.headers.get('Origin')!=ORIGIN:
            return self.send_error(403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=256 or self.headers.get_content_type()!='application/json':
                raise ValueError()
            q=json.loads(self.rfile.read(size))
            entry=entries[q['tag']]
            number=q.get('checkpoint',0)
            if type(number)!=int or not 0<=number<=45:
                raise ValueError()
            path=TRIAL/(f'groups/group-{number:03d}.pt' if number else 'latest.pt')
            if not path.is_file() or not (ROOT/'labels'/(entry['tag']+'.json')).is_file():
                raise ValueError()
            limit={'check':5,'short':40,'all':entry['n']}[q['length']]
        except (ValueError,TypeError,KeyError):
            return self.answer(400)
        if not LOCK.acquire(blocking=False):
            return self.answer(409)
        try:
            self.answer(200)
            for part in replay(entry,limit,path):
                self.wfile.write(json.dumps(part,separators=(',',':'),allow_nan=False).encode()+b'\n')
                self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError):
            pass
        finally:
            LOCK.release()


if __name__=='__main__':
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    m=read(ROOT/'manifest.json')
    plan=read(ROOT/'extended/plan.json')
    ids={tag for group in plan['groups'] for tag in group['tags']}
    entries={e['tag']:e for e in m['train'] if e['tag'] in ids}
    assert not set(entries)&set(plan['excluded'])
    entries.update({e['tag']:e for e in m['dev']})
    assert len(entries)==1841
    print('READY',len(entries),ORIGIN)
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
