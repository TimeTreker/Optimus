"""Read-only loopback dashboard. No serving directories or checkpoint downloads."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,os
from pathlib import Path


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        path=self.path.split('?')[0]
        if path=='/':
            body=Path('/app/acs_progress.html').read_text()
            for tag in ['E7','LOCATION','LIB']:
                body=body.replace('@'+tag+'@','http://127.0.0.1:'+str(int(os.environ[tag]))+'/')
            body=body.encode()
            mime='text/html'
        elif path=='/state':
            files=dict(e7='/e7/live.json',device='/e7/device.json',
                       pilot='/p1/pilot/live.json',fit='/p1/fit/live.json')
            try:
                body=json.dumps({k:json.loads(Path(p).read_bytes()) for k,p in files.items()}).encode()
            except (OSError,ValueError):
                self.send_error(503)
                return
            mime='application/json'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000),Dashboard).serve_forever()
