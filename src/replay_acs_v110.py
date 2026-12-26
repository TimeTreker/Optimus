"""Read-only paired inference on any eligible training clip or development route."""
import base64
from pathlib import Path
import json
import threading
import os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import torch
import cv2
from acs_staged import amp,ROOT,protocol
from acs_v16 import attach
from acs_v19 import load_model as previous
from acs_v110 import load_model
from acs_v110_review import masks,native_metrics,fresh_points,PREV
from train_acs_v16_full import SNAP,WEB,read,validate,grouped_order
from acs_v12_labels import Stream

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']


@torch.inference_mode()
def replay(entry,limit,path):
    new,step,trained=load_model(path)
    group=max(1,(trained+9999)//10000)
    old,_,other=previous(PREV/f'groups/group-{group:03d}.pt',True)
    assert other==group*10000
    clip=Stream(entry,0,hold=-1,drop=False)
    states=[None,None]
    end=min(entry['n'],limit)
    yield dict(tag=entry['tag'],size=end,trained=trained,reference=other,step=step,group=group,locked=path.name=="locked-004.pt")
    for a,b,batch in clip.batches(n=5,learn=False):
        raw,_,_,_,labels=batch
        attach(entry,raw)
        values=[]
        for k,net in enumerate((old,new)):
            with amp('cpu'):out=net(raw,states[k],auxiliary=True)
            states[k]=out['state']
            values.append(((out['chart']>=0).numpy(),out['surface'].argmax(-1).byte().numpy()))
            del out
        chunk=[]
        for j,f in enumerate(raw[0][:end-a]):
            y=labels['state'][j,0].numpy()
            valid=bool(labels['valid'][j,0])
            maps=labels['maps'][j].numpy()
            core=maps[:,0].astype(bool)&valid
            cams=[base64.b64encode((Path(entry['folder'])/clip.files[f.index][n]).read_bytes()).decode()
                  for n in ('front','rear','left','right')]
            chunk.append(dict(tag=entry['tag'],frame=f.frame,index=f.index,valid=valid,cams=cams,
                fresh=fresh_points(f),truth=masks(core,maps[:,1:].astype(bool),y),
                pred=[masks(core,x[j],s[j]) for x,s in values],
                metrics=[dict(native_metrics(x[j],s[j],maps,y)) if valid else {} for x,s in values]))
        yield dict(rows=chunk)
        if b>=end:break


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
            if type(number)!=int or not -1<=number<=4:
                raise ValueError()
            path={0:ROOT/'latest.pt',-1:SNAP/'locked-004.pt'}.get(number,SNAP/f'group-{number:03d}.pt')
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
