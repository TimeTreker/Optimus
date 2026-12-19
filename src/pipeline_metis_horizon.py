"""One finite, detached CPU job. Abort on any failed step and preserve evidence."""
from pathlib import Path
import subprocess
import sys
import time
import json
import fcntl

ROOT=Path('/horizon')


def status(text,failed=False,done=False):
    print(text,flush=True)
    path=ROOT/'viewer'/'queue.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(text=text,updated=time.time(),failed=failed,done=done)))
    tmp.replace(path)


def start(script,action,*args):
    path=ROOT/(action+'.log')
    with path.open('a') as log:
        return subprocess.Popen([sys.executable,'-u',script+'.py',action,*args],stdout=log,stderr=subprocess.STDOUT)


def pipeline():
    assert (ROOT/'pilot-ok.json').exists()
    assert not (ROOT/'prepare-failed').exists()
    assert not (ROOT/'fit'/'training.json').exists()
    status('正在生成扩展网格，首轮同步训练车道与有向接点')
    reader=start('prepare_metis_horizon','prepare')
    trainer=start('train_metis_horizon','train','stream')
    try:
        while reader.poll() is None:
            if trainer.poll() not in (None,0):
                raise RuntimeError('train')
            time.sleep(3)
        if reader.returncode:
            (ROOT/'prepare-failed').touch()
            raise RuntimeError('prepare')
        status('全量训练输入已就绪，正在准备开发集与回放集')
        if start('prepare_metis_horizon','sample').wait():
            raise RuntimeError('sample')
        status('完整回放输入已就绪，等待候选分支训练完成')
        if trainer.wait():
            raise RuntimeError('train')
    finally:
        for task in (reader,trainer):
            if task.poll() is None:
                task.terminate()
                task.wait()
    for key,message in [('dev','正在用开发集按核心区表现选择轮次'),('held','正在核对路径组'),
                        ('fresh','正在核对专家组'),('old','正在复核原片'),('web','正在校验并发布回放')]:
        status(message)
        if start('report_metis_horizon',key).wait():
            raise RuntimeError(key)
    status('全量训练与候选入图对照已完成',done=True)


if __name__=='__main__':
    lock=(ROOT/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        pipeline()
    except Exception as err:
        status('流水线中止，请核查日志 · '+str(err),failed=True)
        raise
