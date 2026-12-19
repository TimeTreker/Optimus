"""Read-only local query investigation. Serve indexed dev sensors and derived outputs only."""
from functools import lru_cache
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
import re
import json
import hashlib
from pathlib import Path
import time

from metis_joint_data import splits, CAMERAS

VIEW=Path('/joint/viewer')
ARMS={'base':Path('/original'),'protected':Path('/zero'),'query':VIEW}
MANIFEST={r['tag']:r for r in splits()[1]}


def read(path,default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


@lru_cache(12)
def sequence(tag):
    e=MANIFEST[tag]
    folder=Path(e['folder']).resolve()
    raw=(folder/'samples.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=e['sha']:
        raise ValueError('Recording changed')
    return folder,[json.loads(t) for t in raw.splitlines()]


def status():
    arms={}
    for arm,folder in ARMS.items():
        state=read(folder/'live.json',{})
        run=read(VIEW/(arm+'.json'),{})
        done={c['tag']:c['n'] for c in run.get('clips',[])}
        progress=sum(done.values())
        for part in (VIEW/arm).glob('*.partial.json'):
            if part.name.split('.')[0] not in done:
                progress+=read(part)['n']
        arms[arm]=dict(live={k:state.get(k) for k in ('steps','frames','device','phase','speed','epoch','curve','updated','losses','clip','lr')},
            count=progress,done=done,summary=run.get('summary'),complete=run.get('complete',False),model=run.get('model'))
    extra={}
    for key,prefix in [('estimates','estimates'),('sensitivity','calibration')]:
        extra[key]={name:item for name in ('start','query')
                    if (item:=read(VIEW/(prefix+'-'+name+'.json'))) is not None}
    return dict(diagnostics=extra,arms=arms,now=time.time(),paired=read(VIEW/'paired-summary.json'),
        clips=[dict(tag=tag,n=e['end']-e['begin']) for tag,e in MANIFEST.items()],
        start=read(VIEW/'fork.json')['start'],target=read(VIEW/'fork.json')['end'])


class Handler(BaseHTTPRequestHandler):
    def out(self,mime,content,*,zipped=False,cache=False):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        if zipped:
            self.send_header('Content-Encoding','gzip')
        self.send_header('Cache-Control','private,max-age=3600' if cache else 'no-store')
        self.send_header('Content-Length',str(len(content)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?',self.headers.get('Host','')):
            return self.send_error(403)
        path=urlsplit(self.path).path
        try:
            if path=='/':
                return self.out('text/html; charset=utf-8',Path('metis_query.html').read_bytes())
            if path=='/van.js':
                return self.out('text/javascript; charset=utf-8',Path('metis_van.js').read_bytes())
            if path=='/query.js':
                return self.out('text/javascript; charset=utf-8',Path('metis_query.js').read_bytes())
            if path=='/coverage.json':
                return self.out('application/json',(VIEW/'coverage.json').read_bytes())
            if path=='/status.json':
                return self.out('application/json',json.dumps(status(),allow_nan=False).encode())
            if path=='/metrics.json':
                return self.out('application/json',(VIEW/'paired-summary.json').read_bytes())
            m=re.fullmatch(r'/data/(base|protected|query)/(dev-\d+)\.json',path)
            if m and m[2] in MANIFEST:
                return self.out('application/json',(VIEW/m[1]/(m[2]+'.json.gz')).read_bytes(),zipped=True,cache=True)
            m=re.fullmatch(r'/camera/(dev-\d+)/(\d{1,4})/(front|rear|left|right)\.jpg',path)
            if m:
                folder,rows=sequence(m[1])
                assert m[3] in CAMERAS
                file=(folder/rows[int(m[2])]['files'][m[3]]).resolve()
                if file.is_relative_to(folder):
                    return self.out('image/jpeg',file.read_bytes(),cache=True)
            self.send_error(404)
        except (OSError,IndexError,KeyError,ValueError):
            self.send_error(404)

    def log_message(self,*args):
        pass


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
