"""Serve only public metrics, never routes, recordings, checkpoints or filesystem paths."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path('/run-data')


def read(path):
    if path.is_file():
        return json.loads(path.read_bytes())
    return {}


def series(folder):
    report = read(folder/'progress.json')
    if not report:
        return {}
    split = report.get('split',{})
    def stats(val):
        if 'miou' in val:
            return [val['miou'],val['per_class']['交通灯']['iou'],val['per_class']['道路标线']['iou']]
        return [val['vectors']['macro_f1'],val['graph']['successor_f1'],val['graph']['lane_recall'],
                val['road']['iou'],val['adjacency']['f1'],val['space']['classes']['free']['iou'],
                val['occupied']['iou'],val['future_1s']['iou'],val['virtual_divider']['f1'],
                val.get('painted_stop',{}).get('positive_recall')]
    points = [[0,None,stats(report['initial'])]]
    for row in report['history']:
        loss = sum(row['loss'].values()) if 'loss' in row else row['train']['loss']
        points.append([row['epoch'],loss,stats(row['validation'])])
    return dict(points=points,done=(folder/'report.json').exists(),selected=report.get('selected_epoch'),
                frames=split.get('training_total',split.get('training')),validation=split.get('validation'),
                current=read(folder/'batch.json'))


def status():
    store = read(ROOT/'inventory.json')
    if (ROOT/'stage.txt').exists():
        stage = (ROOT/'stage.txt').read_text().strip()
    else:
        stage = 'preparation'
    captured = store['new_frames']
    if stage == 'capture':
        logs = list(ROOT.glob('collect-*.log'))
        if logs:
            with max(logs,key=lambda p:p.stat().st_mtime).open('rb') as stream:
                stream.seek(max(0,stream.seek(0,2)-32768))
                for line in reversed(stream.readlines()):
                    try:
                        record = json.loads(line)
                        captured = max(captured,record.get('collision_free_frames',record.get('resuming_frames',0)))
                    except (ValueError,AttributeError):
                        continue
    return dict(training=store['training'],target=store['target'],captured=captured,
                budget=store['capture_goal'],stage=stage,encoded=read(ROOT/'extra/progress.json').get('frames',0),
                pilot=series(Path('/pilot/fit')),warmup=series(ROOT/'warmup'),fit=series(ROOT/'fit'),
                pixels=series(ROOT/'pixels'),archive=read(ROOT/'prior-v2/progress.json').get('frames',0))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.partition('?')[0]
        if path == '/':
            content = Path('/project/scene_progress.html').read_bytes()
            kind = 'text/html'
        elif path == '/metrics':
            content = json.dumps(status(),ensure_ascii=False,allow_nan=False).encode()
            kind = 'application/json'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self,*args):
        pass


if __name__=='__main__':
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()
