"""Qualify throughput changes on a disposable fork of the last exact checkpoint."""
import gc
import os
import sys
import time
import traceback
from pathlib import Path
import cv2
import torch
import train_acs_v132 as job
from delay_acs_v132 import DelayStream
from parallel_acs_v132 import Twin, configure, variables, flat

BENCH=job.PUBLIC/'throughput-fixed.json'
DISABLE=job.TRIAL/'serial-only'
ORIG_SETUP=job.setup
ORIG_STEP=job.step


def spec():
    return dict(source={f:job.digest(Path(f).read_bytes()) for f in
                ['speed_acs_v132.py','parallel_acs_v132.py']},experiment=job.signature())


def trial_pairs():
    m,db,ix=job.dataset()
    pairs=job.chronology(ix['groups'][0],db,ix)[:4]
    clips={}
    batches=[]
    for pair in pairs:
        samples=[]
        for _,e,epoch,a,b in pair:
            tag=e['tag']
            if tag not in clips:clips[tag]=DelayStream(e,epoch)
            c=clips[tag]
            raw,aux,y,mask,labels=c.training_window(a,b)
            samples.append((c,a,b,(raw,aux,y,mask,{k:v.pin_memory() for k,v in labels.items()}),0.))
        batches.append(samples)
    return list(zip(pairs,batches))


def run_case(mode,state,examples,peer):
    dual=mode.startswith('pair')
    torch.cuda.set_per_process_memory_fraction(.45 if dual else .88)
    net=configure(ORIG_SETUP('cuda'),mode)
    net.load_state_dict(state['model'],strict=True)
    opt=job.optimizer(net,'cuda')
    opt.load_state_dict(state['optimizer'])
    for group in opt.param_groups:
        group['fused']=True
        for p in group['params']:
            if 'step' in opt.state[p]:opt.state[p]['step']=opt.state[p]['step'].to('cuda')
    memory=job.Memories('cuda')
    compute=peer.step if dual else ORIG_STEP
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['cuda'])
    torch.cuda.reset_peak_memory_stats()
    samples=[]
    gradients=[]
    for i,(pair,batch) in enumerate(examples):
        if job.STOP.exists():raise SystemExit(75)
        # Each candidate starts each pair from exactly the same parameter
        # tensor. Timing still includes backward, clipping and optimizer.step.
        # Recurrent state is not reset between windows of the same sequence.
        net.load_state_dict(state['model'],strict=True)
        torch.cuda.synchronize()
        start=time.perf_counter()
        result,norm,_=compute(net,opt,memory,pair,iter(batch),'cuda')
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        samples.append(dict(frames=sum(b-a for _,_,_,a,b in pair),seconds=elapsed,
                   norm=norm,loss=[t['loss'] for t in result],counts=[t['counts'] for t in result]))
        gradients.append(flat(variables(net),True).cpu())
    meta={k:(v[0],v[1]['version'],v[1]['published'],v[1]['stamp']) for k,v in memory.save().items() if v[1]}
    summary=dict(mode=mode,samples=samples,fps=sum(x['frames'] for x in samples[1:])/sum(x['seconds'] for x in samples[1:]),
                 main_mib=torch.cuda.max_memory_allocated()//2**20,peer_mib=peer.peak)
    summary['peak_mib']=summary['main_mib']+summary['peer_mib']
    return summary,gradients,meta,flat(variables(net)).cpu()


def check(ref,val):
    a,g,meta,params=val
    b,h,old,orig=ref
    a['same_clock']=meta.keys()==old.keys() and all(v[:3]==old[k][:3] and torch.equal(v[3],old[k][3]) for k,v in meta.items())
    a['same_counts']=all(x['counts']==y['counts'] for x,y in zip(a['samples'],b['samples']))
    a['loss_diff']=max(abs(u-v) for x,y in zip(a['samples'],b['samples'])
                       for u,v in zip(x['loss'],y['loss']))
    a['gradient_cos']=min(float(torch.nn.functional.cosine_similarity(
                  u.double(),v.double(),dim=0)) for u,v in zip(g,h,strict=True))
    a['relative_l2']=max(float((u-v).double().norm()/v.double().norm()) for u,v in zip(g,h,strict=True))
    a['params_rms']=float((params-orig).square().mean().sqrt())
    a['max_diff']=float((params-orig).abs().max())
    a['passed']=a['same_clock'] and a['same_counts'] and a['loss_diff']<.0005 and a['gradient_cos']>.9999 and a['params_rms']<2.e-6
    a['safe_peak']=a['peak_mib']<26600 and (not a['peer_mib'] or max(a['main_mib'],a['peer_mib'])<12800)
    return a


def qualify():
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    state=torch.load(job.LAST,map_location='cpu',weights_only=True)
    assert state['experiment']==job.signature()
    print('QUALIFY',state['progress']['steps'],flush=True)
    trials=trial_pairs()
    report=dict(spec=spec(),start=state['progress']['frames'],tests=[],selected=None)
    reference=None
    for mode in ('baseline','repeat','retain','pair-writer','pair'):
        if job.STOP.exists():raise SystemExit(75)
        gc.collect()
        torch.cuda.empty_cache()
        peer=Twin(mode)
        try:
            print('BENCH',mode,flush=True)
            # Reload the optimizer on every attempt. State stays on the CPU.
            fresh=torch.load(job.LAST,map_location='cpu',weights_only=True)
            val=run_case(mode,fresh,trials,peer)
            if reference is None:
                assert mode=='baseline'
                reference=val
            row=check(reference,val)
            del val,fresh
            print('RESULT',{k:v for k,v in row.items() if k!='samples'},flush=True)
        except Exception as exc:
            row=dict(mode=mode,passed=False,error=traceback.format_exc()[-1600:])
            print('SKIPPED',mode,str(exc)[:280],flush=True)
            if reference is None:raise
        finally:
            peer.close()
        report['tests'].append(row)
        job.save(BENCH,report)
    best=max((r for r in report['tests'] if r['passed'] and r['safe_peak'] and r['mode']!='repeat'),key=lambda r:r['fps'])
    report['selected']=best['mode'] if best['fps']>1.03*reference[0]['fps'] else 'baseline'
    job.save(BENCH,report)
    print('SELECT',report['selected'],flush=True)


def resume(mode):
    peer=Twin(mode)
    dual=mode.startswith('pair')
    def prepare(device):
        return configure(ORIG_SETUP(device),mode)
    job.setup=prepare
    job.step=peer.step if dual else ORIG_STEP
    torch.cuda.set_per_process_memory_fraction(.45 if dual else .88)
    original_record=job.record
    def tracked(s,*a,**kw):
        original_record(s,*a,**kw)
        s['execution']=mode
        s['peer_peak_mib']=peer.peak
    job.record=tracked
    print('EXECUTION',mode,flush=True)
    try:
        job.train()
    finally:
        peer.close()


def main():
    if DISABLE.exists():
        job.train()
        return
    try:
        if not BENCH.exists() or not job.read(BENCH)['selected']:
            qualify()
            os.execv(sys.executable,[sys.executable,'-Bu',__file__])
        record=job.read(BENCH)
        assert record['spec']==spec()
        resume(record['selected'])
    except (RuntimeError,TimeoutError,EOFError,BrokenPipeError,AssertionError,ValueError) as error:
        # Recover with the unchanged V1.32 entry point from an atomic boundary.
        traceback.print_exc()
        DISABLE.write_text(str(error)[:700])
        if job.STOP.exists():raise SystemExit(75)
        os.execv(sys.executable,[sys.executable,'-Bu','train_acs_v132.py','cuda'])


def preflight():
    from parallel_acs_v132 import encode, decode, distribute
    torch.set_num_threads(5)
    ck=torch.load(job.LAST,map_location='cpu',weights_only=True)
    assert ck['experiment']==spec()['experiment']
    net=ORIG_SETUP('cpu')
    net.load_state_dict(ck['model'],strict=True)
    v=variables(net)
    assert sum(p.numel() for p in v)==22360474
    assert not any(m.training and m.p>0 for m in net.modules() if isinstance(m,torch.nn.Dropout))
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats for m in net.modules())
    x=flat(v)
    distribute(v,x)
    assert torch.equal(x,flat(v))
    g=torch.randn_like(x)
    distribute(v,g,[True]*len(v))
    distribute(v,g,[True]*len(v))
    assert torch.equal(g*2,flat(v,True))
    for name in ('retain','writer','pair','pair-writer','baseline'):
        configure(net,name)
    _,db,ix=job.dataset()
    for pair in job.chronology(ix['groups'][0],db,ix)[:4]:
        assert len(pair)==2 and pair[0][1]['sha']!=pair[1][1]['sha']
        for _,e,epoch,a,b in pair:assert b-a==10
    assert list(ck['memory'])==list(decode(encode(ck['memory'])))
    print('SPEEDCHECK PASS',ck['progress']['frames'],len(v),len(ck['memory']))


if __name__=='__main__':
    if sys.argv[1:]==['check']:preflight()
    else:main()
