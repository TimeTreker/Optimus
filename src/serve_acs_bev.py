"""Local, read-only training status and recording-indexed replay for ACS experiments."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import json
import re
from urllib.parse import urlsplit

from serve_metis_query import Handler, VIEW, read, MANIFEST


class ACSReview(Handler):
    def do_GET(self):
        if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:[0-9]+)?',self.headers.get('Host','')):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path in ('/','/design'):
            f = 'acs_review.html' if path=='/' else 'acs_design.html'
            return self.out('text/html; charset=utf-8',Path(f).read_bytes())
        if path=='/progress.json':
            data = {k:read(VIEW/(k+'.json')) for k in ('pair','pilot','targets','scores','preview','partial','device')}
            data['failed'] = any((VIEW/(k+'-error.json')).exists() for k in ('pair','score'))
            return self.out('application/json',json.dumps(data,allow_nan=False).encode())
        if path=='/preview.json' and (f:=VIEW/'preview.json.gz').is_file():
            return self.out('application/json',f.read_bytes(),zipped=True)
        match = re.fullmatch(r'/result/(dev-\d+)\.json',path)
        if match and match[1] in MANIFEST:
            f = VIEW/'results'/(match[1]+'.json.gz')
            if f.is_file():
                return self.out('application/json',f.read_bytes(),zipped=True,cache=True)
        if path=='/van.js' or (path.startswith('/camera/') and path.split('/')[2] in MANIFEST):
            return super().do_GET()
        return self.send_error(404)


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000),ACSReview).serve_forever()
