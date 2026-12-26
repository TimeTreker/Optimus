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
from acs_v111 import load_model
from acs_v111_review import extra
from acs_v112 import load_low
from motion_acs_v112 import Motion
from evaluate_acs_v112 import calc,area,DEST,REF
from acs_v110_review import png
from acs_v111_rim import narrow
from calibrate_acs_v111 import adjusted
from acs_v110_review import masks,native_metrics,fresh_points
from train_acs_v16_full import SNAP,WEB,read,validate,grouped_order
from acs_v12_labels import Stream

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']


@torch.inference_mode()
def replay(entry,limit,path,variant):
    net,head,_=load_model(REF.parent/'groups/group-004.pt')
    low=load_low(path)
    group=int(path.stem.split('-')[-1])
    trained=group*10000
    scale=read(REF/'amplitude.json')['scale']
    engine=Motion(low)
    annotations=read(DEST/(entry['tag']+'.json'))['rows']
    clip=Stream(entry,0,hold=-1,drop=False)
    state=None
    end=min(entry['n'],limit)
    yield dict(tag=entry['tag'],size=end,variant=variant,trained=trained,reference=40000,group=group)
    for a,b,batch in clip.batches(n=5,learn=False):
        raw,_,_,_,labels=batch
        attach(entry,raw)
        with amp('cpu'):
            out=net(raw,state)
            state=out['state']
            proposal=head(out)
            anchor=out['chart'][...,1]
            proposal['chart'][...,1]=adjusted(anchor,proposal['chart'][...,1],scale)
            chart=(proposal['chart']>=0).numpy()
            surface=proposal['surface'].argmax(-1).byte().numpy()
            del out,proposal
        chunk=[]
        for j,f in enumerate(raw[0][:end-a]):
            current=raw[2].get(f.index,(None,))[0]
            local,static,moving,info=engine.update(f,current,chart[j,:,0],surface[j])
            y=labels['state'][j,0].numpy()
            valid=bool(labels['valid'][j,0])
            maps=labels['maps'][j].numpy()
            core=maps[:,0].astype(bool)&valid
            t=y+4*maps[:,1]+8*maps[:,2]+16*maps[:,3]+32*core
            p=surface[j]+4*chart[j,:,0]+8*chart[j,:,1]+16*chart[j,:,2]
            rec=annotations[f.index]
            assert rec['frame']==f.frame
            truth=t.copy()
            for c in rec['cells']:
                k=c['k']
                truth[k]=(truth[k]&252)|c['new']
            cams=[base64.b64encode((Path(entry['folder'])/clip.files[f.index][n]).read_bytes()).decode()
                  for n in ('front','rear','left','right')]
            change={}
            scores={}
            for key,s in [('base',surface[j]),('local',local),('static',static),('moving',moving)]:
                change[key]=(surface[j]!=s).nonzero()[0].tolist()
                r=(p&252)|s
                scores[key]=dict(orig=calc(t,r,rec['cells']),fixed=calc(truth,r,rec['cells']))
            chunk.append(dict(tag=entry['tag'],frame=f.frame,index=f.index,valid=valid,cams=cams,
                fresh=fresh_points(f),truth=png(t),fixed=png(truth),base=png(p),area=area(t,p),cells=rec['cells'],
                counts=scores,change=change,history=info))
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
            if type(number)!=int or not 0<=number<=4:
                raise ValueError()
            path=SNAP/f'group-{number or 4:03d}.pt'
            variant=q.get('variant','moving')
            if variant not in ('local','static','moving'):raise ValueError()
            if not path.is_file():
                raise ValueError()
            limit={'check':5,'short':40,'all':entry['n']}[q['length']]
        except (ValueError,TypeError,KeyError):
            return self.answer(400)
        if not LOCK.acquire(blocking=False):
            return self.answer(409)
        try:
            self.answer(200)
            for part in replay(entry,limit,path,variant):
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
