"""Read-only, localhost-only paired replay. Expose viewer assets, never training state."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit

class Review(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        uri = urlsplit(path).path
        if uri in ('/', '/index.html', '/detail.js'):
            return str(Path(__file__).with_name('metis_detail.'+('js' if uri.endswith('js') else 'html')))
        if re.fullmatch(r'/(gated|fixed)/(live|device|fork|pilot|throughput|comparison|junction|junction-before|progress|full)\.json', uri):
            return uri
        if re.fullmatch(r'/gated/frames/dev-\d+/\d+\.png', uri):
            return uri
        return '/missing'

    def end_headers(self):
        self.send_header('Cache-Control','no-store' if not self.path.endswith('.png') else 'private, max-age=1800')
        self.send_header('X-Content-Type-Options','nosniff')
        super().end_headers()

if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000),Review).serve_forever()
