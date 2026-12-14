"""Small Docker service for a sparse GNSS delivery route."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from threading import Lock

from sparse_nav import SparseNavigator


class Mission:
    def __init__(self, route):
        SparseNavigator(route['anchors'], route.get('sd_route'))
        self.route = route
        self.lock = Lock()
        self.id = None
        self.navigator = None
        self.cue = None
        self.updates = 0

    def start(self, mission_id):
        if not isinstance(mission_id, str) or not 1 <= len(mission_id) <= 80:
            raise ValueError('Invalid mission id')
        with self.lock:
            if mission_id != self.id:
                self.id = mission_id
                self.navigator = SparseNavigator(self.route['anchors'], self.route.get('sd_route'))
                self.cue = None
                self.updates = 0
            return {'mission_id': self.id, 'route': self.route}

    def observe(self, data):
        latitude, longitude, frame = data['latitude'], data['longitude'], data['frame']
        if type(frame) is not int or frame < 0 or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError('Invalid GNSS fix')
        if not math.isfinite(data['sim_time_s']):
            raise ValueError('Invalid sensor time')
        source = data.get('position_source', 'gnss')
        if source not in ('gnss','odom_hold','sd_local_match'):
            raise ValueError('Unrecognized position source')
        with self.lock:
            if self.navigator is None or data['mission_id'] != self.id:
                raise ValueError('Mission is not active')
            if self.cue is None or frame > self.cue['frame']:
                self.cue = {'mission_id': self.id, 'frame': frame, 'sim_time_s': data['sim_time_s'],
                            **self.navigator.update(latitude, longitude), 'position_source': source}
                self.updates += 1
            return self.cue

    def status(self):
        with self.lock:
            return {'route': self.route['id'], 'mission_id': self.id, 'updates': self.updates, 'cue': self.cue}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, code, data):
        payload = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def body(self):
        size = int(self.headers.get('Content-Length', 0))
        if not 0 < size <= 2048:
            raise ValueError('Invalid payload length')
        return json.loads(self.rfile.read(size))

    def do_GET(self):
        if self.path == '/health':
            self.respond(200, {'status': 'ready'})
        elif self.path == '/status':
            self.respond(200, self.server.mission.status())
        else:
            self.respond(404, {'error': 'Unknown endpoint'})

    def do_PUT(self):
        if self.path != '/mission':
            self.respond(404, {'error': 'Unknown endpoint'})
            return
        try:
            result = self.server.mission.start(self.body()['mission_id'])
        except (KeyError, TypeError, ValueError) as error:
            self.respond(400, {'error': str(error)})
            return
        self.respond(200, result)

    def do_POST(self):
        if self.path != '/observe':
            self.respond(404, {'error': 'Unknown endpoint'})
            return
        try:
            result = self.server.mission.observe(self.body())
        except (KeyError, TypeError, ValueError) as error:
            self.respond(400, {'error': str(error)})
            return
        self.respond(200, result)


def main():
    path = Path(os.environ.get('ROUTE_FILE', Path(__file__).with_name('default-route.json')))
    route = json.loads(path.read_text())
    with ThreadingHTTPServer(('0.0.0.0', 8080), Handler) as server:
        server.mission = Mission(route)
        print(f"Navigation ready: {route['id']} ({len(route['anchors'])} sparse GNSS anchors)")
        server.serve_forever()


if __name__ == '__main__':
    main()
