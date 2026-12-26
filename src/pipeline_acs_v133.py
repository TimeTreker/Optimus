"""Optional execution pipeline. Unchanged math, batch order and restart format."""
import copy
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import torch
from parallel_acs_v133 import Twin,partner
import train_acs_v133 as engine
from train_acs_v133 import job

VERIFIED=job.PUBLIC/'io-checked.json'
CAPACITY=160*1024**2
ORIGINAL=job.atomic


class Link:
    """One outstanding request. The mailbox changes owner only at a pipe message."""
    def __init__(self,conn,storage):
        self.conn=conn
        self.storage=storage

    def offer(self,buf):
        if len(buf)>self.storage.numel():
            self.conn.send(('direct',buf))
            return
        memoryview(self.storage.numpy())[:len(buf)]=buf
        self.conn.send(('shared',len(buf)))

    def receive(self):
        kind,v=self.conn.recv()
        if kind=='shared':
            if not 0<=v<=self.storage.numel():raise ValueError(v)
            # The original decoder copies to a local BytesIO before the next reply.
            return memoryview(self.storage.numpy())[:v]
        if kind!='direct':raise ValueError(kind)
        return v

    def send(self,message):
        ok,data=message
        if ok and isinstance(data,bytes):
            self.offer(data)
        else:self.conn.send(('direct',message))

    def recv(self):
        msg=self.receive()
        return (True,msg) if isinstance(msg,(bytes,memoryview)) else msg

    def send_bytes(self,buf):self.offer(buf)
    def recv_bytes(self):return self.receive()
    def poll(self,timeout):return self.conn.poll(timeout)
    def close(self):self.conn.close()


class FastTwin(Twin):
    def start(self,net):
        ctx=torch.multiprocessing.get_context('spawn')
        self.shared=torch.empty(sum(p.numel() for p in engine.variables(net))).share_memory_()
        mailbox=torch.empty(CAPACITY,dtype=torch.uint8).share_memory_()
        a,b=ctx.Pipe()
        self.pipe=Link(a,mailbox)
        self.proc=ctx.Process(target=partner,args=(Link(b,mailbox),self.shared,self.mode),daemon=True)
        self.proc.start()
        b.close()
        assert self.receive()=='ready'


def freeze(x):
    if torch.is_tensor(x):
        return x.detach().to('cpu',copy=True)
    if isinstance(x,dict):
        d=copy.copy(x)
        for k,v in x.items():d[k]=freeze(v)
        return d
    if isinstance(x,(tuple,list)):
        return type(x)(map(freeze,x))
    return copy.deepcopy(x)


class AsyncCheckpoints:
    def __init__(self):
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.pending=None

    def flush(self):
        if self.pending is not None:
            self.pending.result()
            self.pending=None

    def submit(self,path,state):
        self.flush()
        if (path!=job.LAST or job.STOP.exists() or not state['memory'] or
            state['progress']['slot']%64):
            ORIGINAL(path,state)
            return
        self.enqueue(path,state)

    def enqueue(self,path,state,testing=False):
        start=time.monotonic()
        # Idle memory tensors are detached on CPU and replaced, never mutated.
        # Copy their dictionary now, and snapshot all mutable tensors separately.
        frozen={k:(dict(v) if k=='memory' else freeze(v)) for k,v in state.items()}
        staging=time.monotonic()-start
        steps=frozen['progress']['steps']
        def save():
            ORIGINAL(path,frozen)
            if not testing:
                job.save(job.PUBLIC/'io-last.json',dict(step=steps,staging_s=staging,
                    total_s=time.monotonic()-start,bytes=path.stat().st_size))
        self.pending=self.pool.submit(save)

    def close(self):
        try:self.flush()
        finally:self.pool.shutdown()


def consumer(link):
    from parallel_acs_v133 import decode,encode
    link.send((True,'ready'))
    for _ in range(2):
        x=decode(link.recv_bytes())
        link.send((True,encode(x)))
    assert not link.recv_bytes()
    link.close()


def identical(x,y):
    if torch.is_tensor(x):
        assert torch.equal(x,y) and x.dtype==y.dtype
    elif isinstance(x,dict):
        assert x.keys()==y.keys()
        for k,v in x.items():identical(v,y[k])
    elif isinstance(x,(list,tuple)):
        for a,b in zip(x,y,strict=True):identical(a,b)
    else:assert x==y


def check():
    from parallel_acs_v133 import decode,encode
    torch.set_num_threads(4)
    ctx=torch.multiprocessing.get_context('spawn')
    memory=torch.empty(8*1024**2,dtype=torch.uint8).share_memory_()
    a,b=ctx.Pipe()
    p=ctx.Process(target=consumer,args=(Link(b,memory),),daemon=True)
    p.start()
    b.close()
    link=Link(a,memory)
    assert link.poll(90) and link.recv()==(True,'ready')
    for n in (1000000,3000000):
        msg=torch.arange(n,dtype=torch.float32)
        link.send_bytes(encode(msg))
        assert link.poll(90)
        ok,result=link.recv()
        assert ok and torch.equal(msg,decode(result))
    link.send_bytes(b'')
    p.join(timeout=60)
    assert p.exitcode==0
    link.close()
    print('MAILBOX PASS',flush=True)
    state=torch.load(job.LAST,map_location='cpu',weights_only=True,mmap=True)
    assert state['experiment']==job.signature() and state['memory']
    scratch=job.TRIAL/'io-probe.pt'
    assert not scratch.exists()
    expected_steps=state['progress']['steps']
    writer=AsyncCheckpoints()
    writer.enqueue(scratch,state,testing=True)
    first=next(k for k,x in state['model'].items() if x.dtype==torch.float32 and x.numel()>0)
    original=state['model'][first]
    state['model'][first]=original.clone()
    state['progress']['steps']=-1
    original_memory=state['memory'].copy()
    state['memory'].clear()
    writer.close()
    state['model'][first]=original
    state['progress']['steps']=expected_steps
    state['memory']=original_memory
    reread=torch.load(scratch,map_location='cpu',weights_only=True,mmap=True)
    identical(state,reread)
    _,db,ix=job.dataset()
    job.verify(reread['progress'],job.Memories('cpu',reread['memory']),ix,db)
    scratch.unlink()
    job.save(VERIFIED,dict(steps=expected_steps,memories=len(original_memory),
        code=job.digest(Path(__file__).read_bytes()),replay=True))
    print('CHECKPOINT PASS',expected_steps,len(original_memory),flush=True)


def run():
    if engine.DISABLE.exists() or not VERIFIED.exists():
        return engine.main()
    assert job.read(VERIFIED)['code']==job.digest(Path(__file__).read_bytes())
    bench=job.read(engine.BENCH)
    assert bench['spec']==engine.spec() and bench['selected']
    writer=AsyncCheckpoints()
    engine.Twin=FastTwin
    job.atomic=writer.submit
    print('SHARED MAILBOX AND SNAPSHOT PIPELINE',flush=True)
    try:
        try:engine.resume(bench['selected'])
        finally:writer.close()
    except (RuntimeError,TimeoutError,EOFError,BrokenPipeError,AssertionError,ValueError) as error:
        import traceback
        traceback.print_exc()
        engine.DISABLE.write_text(str(error)[:700])
        if job.STOP.exists():raise SystemExit(75)
        os.execv(sys.executable,[sys.executable,'-Bu','session_acs_v133.py','cuda'])


if __name__=='__main__':
    if sys.argv[1:]==['test']:check()
    else:run()
