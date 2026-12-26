"""Serial CPU-only clip inference against the latest atomic V1.30 snapshot."""
import json,threading,os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import torch,cv2
from acs_staged import ROOT,protocol
from train_acs_v16_full import SNAP,WEB,read,validate,grouped_order
from evaluate_acs_v115 import paired,checkpoint as base_checkpoint
from evaluate_acs_v117 import checkpoint
from evaluate_acs_v130 import adapt as adapt30,checkpoint as read30
from history_acs_v130 import History,DIM
import numpy as np
from evaluate_acs_v116 import checkpoint as prior
from refine_acs_v117 import apply,probabilities
from evaluate_acs_v116 import adapt as older,probabilities as original
from evaluate_acs_v117 import adapt
from prepare_acs_v116 import Stream,Returns,evidence
from pathlib import Path

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']


def replay(entry,limit,path):
    new,row=read30(path)
    trained=row['frames']
    net,n17=checkpoint(Path('/v117/groups/group-004.pt'))
    assert n17==40000
    size=min(limit,entry['n'])
    yield dict(tag=entry['tag'],size=size,trained=trained)
    base,n=base_checkpoint(Path('/v115/groups/group-004.pt'))
    assert n==40000
    old,steps=prior(Path('/v116/groups/group-004.pt'))
    assert steps==40000
    src=Stream(entry,0,hold=-1,drop=False)
    memory=Returns()
    history=History(entry['folder'],src.files)
    # No cached development predictions in custom mode. Use the same raw clip
    # and arrival policy as the frozen model including the training clip menu.
    for row,d in paired(base,'cpu',entry,'custom',True,size,True):
        f=src.steps[d['index']]
        assert d['frame']==f.frame
        k,x=evidence(src,f,memory)
        x=x.astype('f2').astype('f4')
        t=torch.from_numpy(x)
        scores=probabilities(net,t)
        v16=older(d,k,x,original(old,t),True)
        v17=adapt(v16,k,x,scores)
        old17=apply(v17,k,x,scores)
        late=history.ingest(f)
        assert late!=old17['fresh']
        idx,h=history.query(f) if late else (np.empty(0,'i4'),np.empty((0,DIM),'f4'))
        yield dict(rows=[adapt30(old17,idx,h.astype('f2').astype('f4'),new)])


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
            if type(number)!=int or not 0<=number<=4:
                raise ValueError()
            path=(SNAP/f'group-{number:03d}.pt') if number else SNAP/'group-004.pt'
            if not path.is_file():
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
    m,_=protocol()
    train,_=grouped_order(m,validate(m,read(WEB/'groups-10k.json')),1)
    dev=m['dev']
    entries={e['tag']:e for e in train[:163]+dev}
    assert len(entries)==206
    print('READY',len(entries),ORIGIN)
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
