"""Serve camera views and launch the verified Town15 mission inside Docker."""

from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from road_network import load_network

ROOT = Path('/data/bev-v1/live')
CHECKPOINT = Path('/data/bev-v1/model-expanded/policy.pt')
TOPOLOGY_CHECKPOINT = Path('/data/bev-v1/model-topology/policy.pt')
ROUTE = Path('/routes/bev-suite-v1/town15-bev-07.json')
MAPS = Path('/data/bev-v1/maps')
OSM = MAPS / 'Town15-navigation.osm'
MAP_DOWNLOADS = {'/maps/' + name: MAPS / name for name in
                 ('Town15-navigation.osm', 'Town15.xodr', 'Town15-delivery-area.xosc')}
STATIC = {'/': ('bev_viewer.html', 'text/html; charset=utf-8'),
          '/viewer.js': ('bev_viewer.js', 'text/javascript; charset=utf-8')}
VIEWS = {'chase', 'front'}


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


@lru_cache(maxsize=1)
def network_view():
    return load_network(OSM).display(read_json(ROUTE))


class Run:
    def __init__(self):
        self.lock = Lock()
        self.directory = None
        self.proc = None
        self.stopping = False

    def start(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                return False
            checkpoint = TOPOLOGY_CHECKPOINT if TOPOLOGY_CHECKPOINT.is_file() else CHECKPOINT
            if not checkpoint.is_file() or not ROUTE.is_file():
                raise FileNotFoundError('The verified Town15 route or checkpoint is missing')
            if not OSM.is_file():
                raise FileNotFoundError('The Town15 navigation OSM is missing; run export_maps.py first')
            label = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:6]
            self.directory = ROOT / label
            self.directory.mkdir(parents=True)
            self.stopping = False
            command = [sys.executable, '-u', str(Path(__file__).with_name('test_bev.py')),
                       '--checkpoint', str(checkpoint), '--route', str(ROUTE), '--navigation-osm', str(OSM), '--preview',
                       '--output', str(self.directory / 'result.json')]
            with (self.directory / 'run.log').open('xb') as log:
                self.proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            return True

    def stop(self):
        with self.lock:
            proc = self.proc
            if proc is not None and proc.poll() is None and not self.stopping:
                self.stopping = True
                proc.terminate()
            return proc

    def status(self):
        with self.lock:
            directory = self.directory
            running = self.proc is not None and self.proc.poll() is None
            stopping = self.stopping
        if directory is None:
            return {'phase': 'ready', 'running': False, 'views': []}
        state = read_json(directory / 'status.json')
        state.update(run_id=directory.name, running=running,
                     views=sorted(view for view in VIEWS if (directory / f'{view}.jpg').is_file()))
        if stopping:
            state['phase'] = 'stopping' if running else 'stopped'
        elif not running:
            result = read_json(directory / 'result.json')
            state.update(phase=result.get('result', 'error'), goal_distance_m=result.get('goal_distance_m', state.get('goal_distance_m')),
                         traveled_m=result.get('traveled_m', state.get('traveled_m')),
                         speed_kmh=result.get('speed_mps', 0) * 3.6, model_updates=result.get('model_updates', state.get('model_updates')))
        else:
            state.setdefault('phase', 'loading')
        return state

    def image(self, name):
        with self.lock:
            directory = self.directory
        if directory is None or name not in VIEWS:
            return None
        try:
            return (directory / f'{name}.jpg').read_bytes()
        except FileNotFoundError:
            return None

    def diagnostics(self, filename='diagnostics.json', run_id=None):
        with self.lock:
            directory = ROOT / run_id if run_id else self.directory
        if directory is None:
            return {}
        data = read_json(directory / filename)
        return {**data, 'run_id': directory.name} if data else {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, content, body):
        self.send_response(code)
        self.send_header('Content-Type', content)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, code, data):
        self.reply(code, 'application/json', json.dumps(data).encode())

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path in STATIC:
            name, content = STATIC[path]
            return self.reply(200, content, Path(__file__).with_name(name).read_bytes())
        if path == '/api/state':
            return self.json(200, self.server.run.status())
        if path == '/api/diagnostics':
            return self.json(200, self.server.run.diagnostics())
        if path == '/api/map-example':
            run_id = parse_qs(url.query).get('run', [None])[0]
            if run_id and not re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{6}', run_id):
                return self.json(400, {'error': 'Invalid run ID'})
            return self.json(200, self.server.run.diagnostics('map-example.json', run_id))
        if path == '/api/network':
            if OSM.is_file():
                return self.json(200, network_view())
        if path == '/api/scene-network':
            scene = read_json(MAPS / 'scene-network.json')
            if scene:
                return self.json(200, scene)
        if path in MAP_DOWNLOADS and MAP_DOWNLOADS[path].is_file():
            return self.reply(200, 'application/xml', MAP_DOWNLOADS[path].read_bytes())
        if path.startswith('/frame/'):
            image = self.server.run.image(path.removeprefix('/frame/'))
            if image:
                return self.reply(200, 'image/jpeg', image)
        self.json(404, {'error': 'Not found'})

    def do_POST(self):
        if self.headers.get('X-Optimus-Viewer') != '1':
            return self.json(403, {'error': 'Local viewer request required'})
        if self.path == '/api/start':
            try:
                started = self.server.run.start()
            except OSError as error:
                return self.json(503, {'error': str(error)})
            return self.json(202 if started else 409, {'started': started})
        if self.path == '/api/stop':
            self.server.run.stop()
            return self.json(202, {'stopping': True})
        self.json(404, {'error': 'Not found'})


def main():
    def shutdown(*_):
        raise SystemExit

    signal.signal(signal.SIGTERM, shutdown)
    with ThreadingHTTPServer(('0.0.0.0', 8080), Handler) as server:
        server.run = Run()
        print('TemporalBEV viewer listening on port 8080', flush=True)
        try:
            server.serve_forever()
        finally:
            proc = server.run.stop()
            if proc is not None:
                try:
                    proc.wait(timeout=14)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    main()
