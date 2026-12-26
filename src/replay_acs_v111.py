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
from acs_v111_bridge import Bridge
from acs_v111_rim import narrow
from calibrate_acs_v111 import adjusted
from acs_v110_review import masks,native_metrics,fresh_points
from train_acs_v16_full import SNAP,WEB,read,validate,grouped_order
from acs_v12_labels import Stream

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']


@torch.inference_mode()
def replay(entry,limit,path,variant):
    net,head,progress=load_model(path)
    trained=progress['trained']
    scale=read(WEB/'amplitude.json')['scale'] if variant in ('scaled','memory') else 1.
    bridge=Bridge() if variant=='memory' else None
    group=max(1,(trained+9999)//10000)
    clip=Stream(entry,0,hold=-1,drop=False)
    state=None
    end=min(entry['n'],limit)
    yield dict(tag=entry['tag'],size=end,variant=variant,trained=trained,reference=40000,step=progress["steps"],group=group)
    for a,b,batch in clip.batches(n=5,learn=False):
        raw,_,_,_,labels=batch
        attach(entry,raw)
        values=[]
        with amp('cpu'):
            out=net(raw,state)
            state=out['state']
            proposal=head(out)
            if variant in ('scaled','memory'):
                anchor=out['chart'][...,1]
                proposal['chart'][...,1]=adjusted(anchor,proposal['chart'][...,1],scale)
            for v in [out,proposal]:
                values.append(((v['chart']>=0).numpy(),v['surface'].argmax(-1).byte().numpy()))
            if variant=='thin':
                for j in range(len(raw[0])):values[1][0][j]=narrow(values[0][0][j],values[1][0][j])
            del out,v,proposal
        chunk=[]
        for j,f in enumerate(raw[0][:end-a]):
            history=None
            if bridge is not None:
                chart,states=values[1]
                current=raw[2].get(f.index,(None,))[0]
                states[j],history=bridge.update(f,current,chart[j,:,0],states[j])
            y=labels['state'][j,0].numpy()
            valid=bool(labels['valid'][j,0])
            maps=labels['maps'][j].numpy()
            core=maps[:,0].astype(bool)&valid
            cams=[base64.b64encode((Path(entry['folder'])/clip.files[f.index][n]).read_bytes()).decode()
                  for n in ('front','rear','left','right')]
            meta=[]
            for x,s in values:
                if not valid:
                    meta.append({})
                    continue
                t=y+4*maps[:,1]+8*maps[:,2]+32*core
                p=s[j]+4*x[j,:,0]+8*x[j,:,1]
                meta.append(dict(native_metrics(x[j],s[j],maps,y),**extra(t,p)))
            chunk.append(dict(tag=entry['tag'],frame=f.frame,index=f.index,valid=valid,cams=cams,
                fresh=fresh_points(f),truth=masks(core,maps[:,1:].astype(bool),y),
                pred=[masks(core,x[j],s[j]) for x,s in values],
                metrics=meta,history=history))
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
            path=ROOT/'latest.pt' if number==0 else SNAP/f'group-{number:03d}.pt'
            variant=q.get('variant','raw')
            if variant not in ('raw','thin','scaled','memory') or (variant in ('scaled','memory') and (number!=4 or not (WEB/'scaled4/complete.json').exists())):
                raise ValueError()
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
