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

root=Path(os.environ['ACS131_RUN']).resolve()
assert root.parent==Path('/mnt/DATA/optimus-town15') and root.name.startswith('acs-v131-')
mode=os.getenv('ACS131_MODE','cuda')
assert mode in ('cuda','expanded')
stop=False
flag=root/'yield-request'


def halt(*_):
    global stop
    stop=True


def report(state,info):
    p=root/'web'/('device.json' if mode=='cuda' else 'extended-device.json')
    p.with_suffix('.tmp').write_text(json.dumps(dict(info,state=state)))
    p.with_suffix('.tmp').replace(p)


def execute():
    signal.signal(signal.SIGTERM,halt)
    signal.signal(signal.SIGINT,halt)
    while not stop:
        gpu=probe()
        if not gpu['allowed']:
            report('waiting',gpu)
            for _ in range(300):
                if stop:
                    return
                time.sleep(1)
            continue
        flag.unlink(missing_ok=True)
        report('cuda',gpu)
        worker=subprocess.Popen(['bash','src/run_acs_v131.sh',mode])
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
        if worker.returncode==75:
            continue
        report('error' if worker.returncode else 'done',dict(gpu,code=worker.returncode))
        return worker.returncode
    report('stopped',probe())


def remaining():
    # One continuation of the current job. Never start if the baseline run failed.
    state=json.loads((root/'web/live.json').read_bytes())
    assert state['phase']=='done' and state['closed']==4 and state['frames']==40000
    assert all((root/'web/review/g4'/(name+'.json')).is_file() for name in ('g4','validation','blind'))
    proof=root/'extended/ready.json'
    if not proof.is_file():
        container='optimus-'+root.name+'-prepare-all'
        running=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True)
        if container in running.splitlines():
            subprocess.run(['docker','wait',container],check=False)
        if not proof.is_file():
            subprocess.run(['bash','src/run_acs_v131.sh','prepare-all'],check=True)
    assert proof.is_file()


if __name__=='__main__':
    with (root/'worker.lock').open('a') as lock:
        if mode=='expanded':
            report('queued',dict(waiting_for='four-group-evaluation'))
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                remaining()
            except Exception:
                report('blocked',dict(waiting_for='four-group-evaluation or data'))
                raise
        else:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(execute())
