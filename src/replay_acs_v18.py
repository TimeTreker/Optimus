"""Local CPU-only read-only paired replay, serial requests and exact group checkpoint."""
import json
import threading
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
import cv2
from acs_staged import amp,ROOT,protocol
from acs_v16 import attach
from acs_v18 import load_model
from review_acs_v18_nms import conservative
from train_acs_v16_full import FIRST, SNAP, WEB, read, validate, grouped_order
from acs_v18_review import display as pack, reference, angles, heading
from collections import Counter
from acs_v12_labels import Stream

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']


@torch.inference_mode()
def replay(entry,limit,path,arm='normal'):
    new,step,trained=load_model(path,True)
    group=max(1,(trained+9999)//10000)
    base,_=reference(group,"cpu")
    clip=Stream(entry,0,hold=-1,drop=False)
    states=[None,None]
    end=min(entry['n'],limit)
    yield dict(arm=arm,step=step,group=group,stage=1,tag=entry['tag'],size=end,trained=trained)
    for a,b,batch in clip.batches(n=5,learn=False):
        if a>=end:
            break
        raw,_,_,_,labels=batch
        attach(entry,raw)
        chunks=[]
        for k,net in enumerate((base,new)):
            with amp('cpu'):
                out=net(raw,states[k],auxiliary=True)
            states[k]=out['state']
            if k and arm!='normal':
                out=conservative(net,out,arm=='protect',floor_only=arm=='floor')
            rows=pack(net,out,labels,raw,clip,k==1)[:end-a]
            fixed=net.lanes.geometry(out['tile'],labels['slot'])['xy'].numpy()
            for j,row in enumerate(rows):
                if labels['valid'][j,0]:
                    mask=labels['mask'][j].numpy()
                    c=Counter()
                    angles(c,fixed[j,mask],labels['centers'][j].numpy()[mask])
                    row['angle']=heading(c)['fixed']['mae']
            chunks.append(rows)
        yield dict(base=chunks[0],rows=chunks[1])
        if b>=end:
            break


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
            arm=q.get('arm','normal')
            if arm not in ('normal','nms','protect','floor'):
                raise ValueError()
            number=q.get('checkpoint',0)
            if type(number)!=int or not 0<=number<=4:
                raise ValueError()
            path=ROOT/'latest.pt' if number==0 else SNAP/f'group-{number:03d}.pt'
            if not path.is_file():
                raise ValueError()
            limit={'short':40,'all':entry['n']}[q['length']]
        except (ValueError,TypeError,KeyError):
            return self.answer(400)
        if not LOCK.acquire(blocking=False):
            return self.answer(409)
        try:
            self.answer(200)
            for part in replay(entry,limit,path,arm):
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


