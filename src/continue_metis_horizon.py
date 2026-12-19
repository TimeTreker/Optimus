"""Bounded CPU continuation and validation. Never choose checkpoints on replay data."""
import fcntl
import sys
import subprocess
import time
from pathlib import Path
from train_metis_horizon import fit,read,ROOT,notify,atomic_json,digest


def status(text,failed=False,done=False):
    notify('long',text,failed=failed,done=done)


def run(key,*args):
    with (ROOT/('long-'+key+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-u','report_metis_horizon.py','long-'+key,*map(str,args)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def check(epoch):
    folder=ROOT/'long'
    current=folder/'chosen.json'
    status(f'已完成第 {epoch} 轮 · 开发集检查不限额版连接和车道')
    while not (ROOT/'fit'/'chosen.json').exists():
        if read(ROOT/'viewer'/'queue.json')['failed']:
            raise RuntimeError('initial validation failed')
        time.sleep(10)
    if not current.exists() or max(r['epoch'] for r in read(current)['rows'])<epoch:
        run('dev',epoch)
    data=read(current)
    assert data['sha']==digest(folder/'training.json')
    summary=[]
    peak=-1.e9
    stale=0
    for turn in [2,4,*range(6,epoch+1,6)]:
        rows=[r for r in data['rows'] if r['epoch']==turn]
        ready=[r for r in rows if r['auto']['new_lanes']+r['timed']['new_lanes']>0]
        top=max(ready or rows,key=lambda r:r['score'])
        summary.append(dict(epoch=turn,score=top['score'],active=bool(ready),
                            auto=top['auto']['successor_recall'],timed=top['timed']['successor_recall'],
                            f1=top['auto']['f1'],half=top['auto']['half'],miss=top['timed']['miss'],
                            fp=top['auto']['fp_known'],switches=top['auto']['switches']))
        if ready and top['score']>peak+.0001:
            peak=top['score']
            stale=0
        elif turn>6:
            stale+=1
    stop=stale>=3 and epoch>=24
    progress=dict(rows=summary,epoch=epoch,best=data['epoch'],stale=stale,stop=stop,ceiling=60)
    atomic_json(ROOT/'viewer'/'long-dev.json',progress)
    atomic_json(folder/f'check-{epoch}.json',data)
    status(f'已完成第 {epoch} 轮开发集检查 · 当前选中第 {data["epoch"]} 轮')
    return stop


def main():
    status('不限额续训已排队 · 等待第 6 轮完整权重')
    assert (ROOT/'trial-more'/'training.json').exists()
    assert not (ROOT/'viewer'/'long-ready.json').exists()
    start=ROOT/'fit'/'training.json'
    while not start.exists() or len(read(start)['curves'])<6:
        if read(ROOT/'viewer'/'queue.json')['failed']:
            raise RuntimeError('first six epochs')
        time.sleep(5)
    status('从第 6 轮权重继续 · 不限额选模 · 上限 60 轮')
    fit(False,extend=True,check=check)
    folder=ROOT/'long'
    n=len(read(folder/'training.json')['curves'])
    best=read(folder/'chosen.json')['epoch']
    why='开发集连续三次未达到改善幅度，提前结束' if n<60 else '达到训练上限'
    for k,label in [('held','路径组'),('fresh','专家组'),('old','原片'),('web','回放发布')]:
        status(f'第 {n} 轮{why} · 使用第 {best} 轮核对{label}')
        run(k)
    status(f'共训练 {n} 轮 · 开发集选中第 {best} 轮 · 已完成同帧复核',done=True)


if __name__=='__main__':
    lock=(ROOT/'long.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        main()
    except Exception as exc:
        status('续训暂停 · '+str(exc),failed=True)
        raise
