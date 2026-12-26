"""Single run. Yield GPU at an optimizer boundary if another compute job appears."""
from pathlib import Path
import os
import signal
import sys
import time
import subprocess
import fcntl
import json
from monitor_metis_joint import probe

root=Path(os.environ['ACS18_RUN']).resolve()
assert root.parent==Path('/mnt/DATA/optimus-town15') and root.name.startswith('acs-v18-')
mode=os.getenv('ACS18_MODE','cuda')
assert mode in ('cuda','audit','nms','floor')
stop=False
flag=root/'yield-request'


def halt(*_):
    global stop
    stop=True


def report(state,info):
    p=root/'web'/'device.json'
    p.with_suffix('.tmp').write_text(json.dumps(dict(info,state=state)))
    p.with_suffix('.tmp').replace(p)


def execute():
    signal.signal(signal.SIGTERM,halt)
    signal.signal(signal.SIGINT,halt)
    while not stop:
        gpu=probe()
        if not gpu['allowed']:
            report('waiting',gpu)
            if mode=='audit':
                return 75
            for _ in range(300):
                if stop:
                    return
                time.sleep(1)
            continue
        flag.unlink(missing_ok=True)
        report('cuda',gpu)
        worker=subprocess.Popen(['bash','src/run_acs_v18.sh',mode])
        next_check=time.monotonic()+20
        while worker.poll() is None:
            if stop:
                flag.touch(exist_ok=True)
            if time.monotonic()>next_check and not flag.exists():
                try:
                    rows=subprocess.check_output(['docker','top','optimus-'+root.name+'-'+mode,'-eo','pid'],
                                                 text=True,timeout=8)
                    gpu=probe(set(map(int,rows.split()[1:])))
                    report('cuda',gpu)
                    if not gpu['allowed']:
                        flag.touch()
                except (ValueError,subprocess.SubprocessError):
                    flag.touch()
                next_check=time.monotonic()+30
            time.sleep(1)
        if worker.returncode==75 and mode!='audit':
            continue
        report('error' if worker.returncode else 'done',dict(gpu,code=worker.returncode))
        return worker.returncode
    report('stopped',probe())


if __name__=='__main__':
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Only return the GPU to our own explicitly handed-off service.
        handoff=root/'resume-v16'
        try:
            raise SystemExit(execute())
        finally:
            if handoff.exists():
                old=Path('/mnt/DATA/optimus-town15/acs-v16-full-7yrskocD')
                assert handoff.read_text().strip()==str(old)
                subprocess.run(['bash','src/run_acs_v16_full.sh','train'],check=True,
                               env=dict(os.environ,ACS16_RUN=str(old)))
                handoff.replace(root/('returned-v16-'+mode))

