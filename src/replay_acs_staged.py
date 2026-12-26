"""One user-requested CPU replay at a time. No checkpoint or dataset writes."""
import base64
import json
import os
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import cv2
import torch
from acs_staged import (ARCH, WEB, student, REF, ROOT, NoTrajectory, protocol, read, amp, sensor_batch)
from acs_v12 import ACS12
from acs_v12_labels import Stream
from acs_v12_review import encode, map_score, png, tracks
from acs_native_data import VIEWS

LOCK = threading.Lock()
ORIGIN = os.environ['STAGED_ORIGIN']


def model(weights,stage):
    upgraded=any(k.startswith('fusion.') for k in weights)
    net=(student() if upgraded else ACS12()).eval()
    if stage<3:
        net.planner=NoTrajectory()
    # The registration probe is an offline training task without pose writeback.
    net.load_state_dict({k:v for k,v in weights.items() if not k.startswith('registration.')})
    return net


def latest():
    live=read(WEB/'live.json')
    stage=live['stage']
    ck=torch.load(ROOT/f'latest-{stage}.pt',weights_only=True,map_location='cpu')
    assert ck['progress']['arch']==ARCH and ck['spec']['stage']==stage
    assert ck['spec']['pilot']['manifest']==manifest_id
    return model(ck['model'],stage),stage,ck['progress']['steps']


def pack(net,out,labels,raw,clip,with_camera):
    images=encode(out)
    for j,f in enumerate(raw[0]):
        lines,links,_=tracks(net,out,j)
        stats=Counter()
        map_score(stats,lines,links,labels,j)
        row=images[j]
        row.update(frame=f.frame,lanes=lines.round(3).tolist(),links=links,stats=dict(stats),
                   road=png(out['chart'][j,:,0].sigmoid().cpu().numpy()*255),
                   dynamic=png(out['flow'][j,:,0].sigmoid().cpu().numpy()*255))
        if with_camera:
            fpaths=clip.files[f.index]
            cams={k:base64.b64encode((Path(clip.e['folder'])/fpaths[k]).read_bytes()).decode() for k in VIEWS}
            truth=labels['centers'][j,labels['mask'][j]]
            row.update(cams=cams,speed=f.ego[0]*12,truth=truth.numpy().round(3).tolist())
    return images


@torch.inference_mode()
def replay(entry,limit):
    new,stage,step=latest()
    clip=Stream(entry,0,hold=-1,drop=False)
    states=[None,None]
    end=min(entry['n'],limit)
    yield dict(step=step,stage=stage,tag=entry['tag'],size=end)
    for a,b,batch in clip.batches(n=5,learn=False):
        if a>=end:
            break
        raw,_,_,_,labels=sensor_batch(batch,stage)
        chunks=[]
        for k,net in enumerate((fixed,new)):
            with amp('cpu'):
                out=net(raw,states[k],auxiliary=True)
            states[k]=out['state']
            chunks.append(pack(net,out,labels,raw,clip,k==1)[:end-a])
            del out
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
            limit={'short':40,'all':entry['n']}[q['length']]
        except (ValueError,TypeError,KeyError):
            return self.answer(400)
        if not LOCK.acquire(blocking=False):
            return self.answer(409)
        try:
            self.answer(200)
            for part in replay(entry,limit):
                self.wfile.write(json.dumps(part,separators=(',',':'),allow_nan=False).encode()+b'\n')
                self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError):
            pass
        finally:
            LOCK.release()


if __name__=='__main__':
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    m,info=protocol()
    manifest_id=info['manifest']
    entries={e['tag']:e for key in ('dev','train') for e in m[key]}
    assert len(entries)==1854
    fixed=model(torch.load(REF/'epoch-003.pt',weights_only=True,map_location='cpu')['model'],3)
    print('READY',len(entries),ORIGIN)
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
