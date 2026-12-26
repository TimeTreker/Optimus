"""Serial CPU-only clip inference against the latest atomic METIS joint snapshot."""
import json,threading,os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import torch,cv2
from acs_staged import ROOT,protocol
from train_acs_v16_full import SNAP,WEB,read,validate,grouped_order
from pathlib import Path
from evaluate_acs_v131 import replay as network_replay,score,setup
from replay_acs_v117 import replay as old_replay

LOCK=threading.Lock()
ORIGIN=os.environ['STAGED_ORIGIN']
EXTENDED=bool(os.getenv('ACS_EXTENDED'))


def replay(entry,limit,path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    trained=ck['progress']['trained']
    current=setup('cpu').eval()
    current.load_state_dict(ck['model'],strict=True)
    del ck
    size=min(limit,entry['n'])
    yield dict(tag=entry['tag'],size=size,trained=trained)
    models=dict(initial=setup('cpu').eval(),joint=current)
    old=old_replay(entry,size,Path('/v117/groups/group-004.pt'))
    assert next(old)['trained']==40000
    for f,p in network_replay(models,'cpu',entry,size):
        d=next(old)['rows'][0]
        assert d['index']==f.index and d['frame']==f.frame
        row={k:d[k] for k in ('fixed','cells','index','frame','path','tag','split','valid','fresh','cams')}
        for k in p:row[k]=dict(v17=d[k]['trial'],**p[k])
        yield dict(rows=[score(row)])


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
            if type(number)!=int or not 0<=number<=(45 if EXTENDED else 4):
                raise ValueError()
            path=(SNAP/f'group-{number:03d}.pt') if number else ROOT/'latest.pt'
            if EXTENDED and number>4:path=ROOT/f'extended/groups/group-{number:03d}.pt'
            if EXTENDED and number==0 and (ROOT/'extended/latest.pt').exists():
                path=ROOT/'extended/latest.pt'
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
    m,_=protocol()
    train,_=grouped_order(m,validate(m,read(WEB/'groups-10k.json')),1)
    dev=m['dev']
    entries={e['tag']:e for e in train[:163]+dev}
    if EXTENDED:
        plan=read(ROOT/'extended/plan.json')
        ids={tag for group in plan['groups'] for tag in group['tags']}
        entries={e['tag']:e for e in train if e['tag'] in ids}
        assert not set(entries)&set(plan['excluded'])
        entries.update({e['tag']:e for e in dev})
    assert len(entries)==(1841 if EXTENDED else 206)
    print('READY',len(entries),ORIGIN)
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
