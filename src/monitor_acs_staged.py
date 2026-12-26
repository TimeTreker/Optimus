"""Host scheduling only. Probe external jobs, detach cleanly, all ML stays in Docker."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from monitor_metis_joint import probe

root=Path(os.environ['ACS_STAGED_RUN']).resolve()
stop=False
request=root/'yield-request'
CPU_POLL_SECONDS=5*60
GPU_POLL_SECONDS=30


def on_stop(*_):
    global stop
    stop=True


def store(device,info,delay=None):
    path=root/'web'/'device.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(info,device=device,interval_seconds=delay,
                                  next=info['checked']+delay if delay else None)))
    tmp.replace(path)


def main():
    signal.signal(signal.SIGTERM,on_stop)
    signal.signal(signal.SIGINT,on_stop)
    while not stop:
        gpu=probe()
        worker='cuda' if gpu['allowed'] else 'cpu'
        interval=GPU_POLL_SECONDS if worker=='cuda' else CPU_POLL_SECONDS
        request.unlink(missing_ok=True)
        store(worker,gpu,interval)
        print(worker,gpu,flush=True)
        proc=subprocess.Popen(['bash','src/run_acs_staged.sh',worker])
        due=time.monotonic()+interval
        while proc.poll() is None:
            if stop and not request.exists():
                request.touch()
            if not request.exists() and time.monotonic()>=due:
                own=None
                if worker=='cuda':
                    try:
                        output=subprocess.check_output(['docker','top','optimus-'+root.name+'-cuda','-eo','pid'],
                                                       text=True,timeout=8)
                        own=set(map(int,output.split()[1:])) or None
                    except (ValueError,subprocess.SubprocessError):
                        pass
                gpu=probe(own)
                if (worker=='cuda')!=gpu['allowed']:
                    request.touch()
                    gpu['switching']=True
                store(worker,gpu,interval)
                due=time.monotonic()+interval
            time.sleep(1)
        if proc.returncode==75:
            if stop:
                store('stopped',gpu)
                return
            continue
        if proc.returncode:
            store('error',dict(gpu,exit_code=proc.returncode))
            raise SystemExit(proc.returncode)
        store('done',gpu)
        return


if __name__=='__main__':
    assert root.parent==Path('/mnt/DATA/optimus-town15') and root.name.startswith('acs-staged-')
    with (root/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
