"""Collect published native ACS-BEV windows without changing the training process.

Mount the trainer's web directory read-only at /watch, a private directory for
SQLite at /state, and a new viewer subdirectory at /reports. No model access.
"""
import json
import sqlite3
import time
from pathlib import Path

TERMS = ('plan', 'cl', 'mv', 'temp', 'mask')
HEADINGS = ('轨迹', '点云蒸馏', '多视角', '时序', '遮蔽恢复')


def open_db(path):
    db = sqlite3.connect(path)
    db.executescript("""
      CREATE TABLE IF NOT EXISTS windows (
          epoch INTEGER, frame INTEGER, step INTEGER, device TEXT, loss REAL,
          plan REAL, cl REAL, mv REAL, temp REAL, mask REAL,
          PRIMARY KEY (epoch,frame));
      CREATE TABLE IF NOT EXISTS ends (
          epoch INTEGER PRIMARY KEY, step INTEGER, elapsed REAL, skipped INTEGER);
    """)
    return db


def capture(db, s):
    # sample/switch/dev repeat the preceding last training window. On replay
    # after rollback, discard any observations beyond the trainer's cursor.
    ep, frame = s['epoch'], s['frames']
    with db:
        if s['phase'] == 'done':
            return
        db.execute('DELETE FROM windows WHERE epoch>? OR (epoch=? AND frame>?)',
                   (ep, ep, frame))
        if frame < s['total']:
            db.execute('DELETE FROM ends WHERE epoch>=?', (ep,))
        if frame and s['last']:
            last = s['last']
            if last.get('loss') is not None:
                db.execute('INSERT OR REPLACE INTO windows VALUES (?,?,?,?,?,?,?,?,?,?)',
                           (ep, frame, s['steps'], s['device'], last['loss'],
                            *(last['terms'].get(k) for k in TERMS)))
        if frame == s['total']:
            db.execute('INSERT OR IGNORE INTO ends VALUES (?,?,?,?)',
                       (ep, s['steps'], s['elapsed'], s['skips']))


def summary(db, ep, s, dev=None):
    fields = ['loss', 'CASE WHEN plan IS NOT NULL THEN loss END',
              'CASE WHEN plan IS NULL THEN loss END', *TERMS]
    names = ('all', 'with_plan', 'without_plan', *TERMS)
    query = ','.join(f'count({x}),avg({x})' for x in fields)
    row = db.execute('SELECT min(step),max(step),'+query+
                     ' FROM windows WHERE epoch=?', (ep,)).fetchone()
    metrics = {name: {'n': row[2+2*i], 'mean': row[3+2*i]} for i,name in enumerate(names)}
    previous = (0,0) if ep == 1 else db.execute(
        'SELECT step,skipped FROM ends WHERE epoch=?', (ep-1,)).fetchone()
    current = db.execute('SELECT step,skipped FROM ends WHERE epoch=?', (ep,)).fetchone()
    if current is None and s['epoch'] == ep:
        current = (s['steps'], s['skips'])
    expected, skipped = (None, None) if not previous or not current else (
        current[0]-previous[0], current[1]-previous[1])
    devices = dict(db.execute('SELECT device,count(*) FROM windows WHERE epoch=? GROUP BY device', (ep,)))
    return dict(epoch=ep, first_step=row[0], last_step=row[1], observed=metrics['all']['n'],
                expected=expected, skipped=skipped, devices=devices, metrics=metrics, dev=dev)


def html(report):
    def fmt(x):
        return '—' if x is None else f'{x:.4f}'
    def line(r):
        metrics, dev = r['metrics'], r['dev'] or {}
        coverage = str(r['observed']) + ' / ' + str(r['expected'] or '未知')
        cells = [str(r['epoch']), '已评估' if dev else '尚未完成', coverage]
        for k in ('all', 'with_plan', 'without_plan', *TERMS):
            cells.append(fmt(metrics[k]['mean'])+'<small>'+str(metrics[k]['n'])+' 步</small>')
        cells.extend(fmt(dev.get(k)) for k in ('ade','fde','linear'))
        return '<tr>'+''.join('<td>'+x+'</td>' for x in cells)+'</tr>'
    heads = ('轮次','状态','记录 / 更新','联合','有轨迹监督','无轨迹监督',
             *HEADINGS,'ADE (m)','FDE (m)','匀速 ADE (m)')
    items = ([report['current']] if report['current'] else []) + report['completed'][::-1]
    link = ''
    if any((r.get('dev') or {}).get('protocol')=='town15-opendrive-v1' and
           (r['dev'].get('original') or {}).get('epoch')==1 for r in report['completed']):
        link = ('<p><a href="../nav-v1/">首轮导航坐标修正与全部回放 ↗</a>　'
                '第 1 轮按相同权重复测，保留原始结果。后续轮次采用统一坐标。</p>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="60">
<title>ACS-BEV 逐轮训练报告</title><style>
body{margin:3vw;background:#0b1523;color:#e0edf8;font:15px system-ui}
h1{font-size:24px}a,small{color:#57e1cc}p{color:#b1c4d9;line-height:1.8}
div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
th,td{padding:14px 10px;text-align:right;border-bottom:1px solid #284057}
th{background:#172b40;color:#98d8fe}small{display:block;margin-top:5px}
</style><a href="/">← 返回训练与回放</a><h1>ACS-BEV　逐轮训练报告</h1>""" + link + """
<p>每个更新窗口权重相同。分项只统计有对应监督的窗口，显示加权前的均值。联合损失按训练权重计算。<br>
记录数少于更新数时，均值只覆盖已记录的窗口。完成 9,598 帧开发集评估后才显示轨迹误差。页面每分钟刷新。</p>
<div><table><thead><tr>""" + ''.join('<th>'+h+'</th>' for h in heads) + (
        '</tr></thead><tbody>'+''.join(map(line,items))+'</tbody></table></div></html>')


def write(directory, name, data):
    path = directory / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(data, encoding='utf-8')
    tmp.replace(path)


def publish(db, directory, s):
    done = []
    for h in s['history']:
        if h['n'] != 9598:
            continue
        ep = h['epoch']
        path = directory / f'epoch-{ep:03}.json'
        if path.exists() and (item := json.loads(path.read_text()))['dev'] == h:
            done.append(item)
        else:
            item = summary(db, ep, s, h)
            write(directory, path.name, json.dumps(item, allow_nan=False))
            done.append(item)
    current = None if s['phase'] == 'done' else summary(db, s['epoch'], s)
    report = dict(updated=s['updated'], phase=s['phase'], completed=done, current=current)
    write(directory, 'report.json', json.dumps(report, allow_nan=False))
    write(directory, 'index.html', html(report))


def main():
    live = Path('/watch/live.json')
    db = open_db('/state/windows.sqlite3')
    mark = None
    last = 0
    phase = None
    while True:
        stat = live.stat()
        key = (stat.st_ino, stat.st_mtime_ns)
        if key != mark:
            s = json.loads(live.read_bytes())
            capture(db, s)
            current = (s['epoch'], s['phase'])
            if current != phase or time.monotonic()-last >= 30:
                publish(db, Path('/reports'), s)
                last = time.monotonic()
                phase = current
            mark = key
            if s['phase'] == 'done':
                return
        time.sleep(.2)


if __name__ == '__main__':
    main()
