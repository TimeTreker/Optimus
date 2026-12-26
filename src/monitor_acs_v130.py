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

root=Path(os.environ['ACS130_RUN']).resolve()
assert root.parent==Path('/mnt/DATA/optimus-town15') and root.name.startswith('acs-v130-')
mode=os.getenv('ACS130_MODE','cuda')
assert mode in ('cuda','validation','delayed')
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
        device='cuda' if gpu['allowed'] else 'cpu'
        available=next(int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
        if device=='cpu' and (available<26*1024**2 or os.getloadavg()[0]>56):
            report('waiting',gpu)
            for _ in range(300):
                if stop:
                    return
                time.sleep(1)
            continue
        flag.unlink(missing_ok=True)
        report(device,gpu)
        worker=subprocess.Popen(['bash','src/run_acs_v130.sh',device if mode=='cuda' else mode,device])
        next_check=time.monotonic()+(20 if device=='cuda' else 300)
        while worker.poll() is None:
            if stop:
                flag.touch(exist_ok=True)
            if time.monotonic()>next_check and not flag.exists():
                if device=='cpu':
                    gpu=probe()
                    report('cpu',gpu)
                    if gpu['allowed']:flag.touch()
                    next_check=time.monotonic()+300
                    continue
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
        if worker.returncode==75:
            continue
        report('error' if worker.returncode else 'done',dict(gpu,code=worker.returncode))
        return worker.returncode
    report('stopped',probe())


if __name__=='__main__':
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(execute())
