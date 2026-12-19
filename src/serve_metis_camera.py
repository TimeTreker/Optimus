"""Local, read-only camera / memory review. Every trace belongs to a frozen checkpoint."""
import json
import re
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from serve_metis_query import Handler, MANIFEST, VIEW, read

PREVIOUS = Path('/previous/viewer')
TRAIN = dict(base=Path('/original'), query=PREVIOUS, camera=Path('/isolated/viewer'), context=VIEW)
SCORES = dict(base=PREVIOUS, query=PREVIOUS, camera=VIEW, context=VIEW, control=VIEW)
LIVE = ('steps', 'frames', 'device', 'phase', 'speed', 'epoch', 'curve', 'updated', 'losses', 'clip', 'lr')


def status():
    arms = {}
    for key, source in TRAIN.items():
        state = read(source / 'live.json', {})
        folder = SCORES[key]
        run = read(folder / (key+'.json'), {})
        done = {c['tag']: c['n'] for c in run.get('clips', [])}
        progress = sum(done.values())
        for path in (folder / key).glob('*.partial.json'):
            if path.name.split('.')[0] not in done:
                progress += read(path, {'n': 0})['n']
        arms[key] = dict(live={k:state.get(k) for k in LIVE}, count=progress, done=done,
                         complete=run.get('complete',False), model=run.get('model'),
                         last=(state.get('history') or [None])[-1],
                         summary=run.get('summary') if run.get('complete') else None)
    ctrl = read(VIEW / 'control-calibration.json', {})
    fork = read(VIEW / 'fork.json')
    return dict(arms=arms, now=time.time(), paired=read(VIEW / 'paired-summary.json'),
                control={e['tag']:e['n'] for e in ctrl.get('clips', [])},
                clips=[dict(tag=t, n=e['end']-e['begin']) for t,e in MANIFEST.items()],
                start=fork['start'], target=fork['end'])


class CameraHandler(Handler):
    def do_GET(self):
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?', self.headers.get('Host','')):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == '/':
            return self.out('text/html; charset=utf-8', Path('metis_camera.html').read_bytes())
        if path == '/camera.js':
            return self.out('text/javascript; charset=utf-8', Path('metis_camera.js').read_bytes())
        if path == '/review.css':
            css = Path('metis_query.html').read_text().split('<style>',1)[1].split('</style>',1)[0]
            return self.out('text/css; charset=utf-8', css.encode())
        if path == '/status.json':
            return self.out('application/json', json.dumps(status(),allow_nan=False).encode())
        if path in ('/metrics.json','/van.js','/query.js') or path.startswith('/camera/'):
            return super().do_GET()
        m = re.fullmatch(r'/data/(base|query|camera|context|control)/(dev-\d+)\.json', path)
        if m and m[2] in MANIFEST:
            folder = 'control-calibration' if m[1]=='control' else m[1]
            file = SCORES[m[1]] / folder / (m[2]+'.json.gz')
            if file.is_file():
                return self.out('application/json', file.read_bytes(), zipped=True, cache=True)
        self.send_error(404)


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000), CameraHandler).serve_forever()
