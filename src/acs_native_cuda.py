"""Optional CUDA activation retention and paired qualification for native ACS.

The normal launcher is unchanged unless a run explicitly requests a comparison
or opts into a profile with matching source hashes. Trials never save weights.
"""
import time
import sys
from pathlib import Path
from statistics import median

import torch
import train_acs_native as train
from acs_native import NativeACS
from acs_native_stream import Clip
from acs_native_data import ROOT, read, save, digest

REQUEST = ROOT / 'cuda-compare.request'
ENABLED = ROOT / 'cuda-keep.enabled'
if (ROOT/'nav-v1/qualification/web/pilot.json').exists():
    ENABLED = ROOT/'nav-v1/cuda-keep.enabled'


def signature():
    return dict(native=train.digest_source(), execution=digest(Path(__file__).read_bytes()))


def retain_allowed(photos, writes, events, budget_mib):
    # Keep the original checkpoint path for bursts and smaller cards.
    return photos <= 40 and writes <= 46 and events <= 50 and budget_mib >= 28500


class RetainedACS(NativeACS):
    def forward(self, raw, state=None):
        if self.training and self.pixels.is_cuda and torch.is_grad_enabled():
            frames, images, scans, _ = raw
            writes = sum(len(f.writes) for f in frames)
            free = torch.cuda.mem_get_info()[0]
            reuse = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            self.writer.checkpoint_writes = not retain_allowed(
                len(images), writes, len(images)+len(scans), (free+reuse)//2**20)
        return super().forward(raw, state)


def source_check():
    spec = train.pilot_spec()
    assert train.FAST and spec['fast'] and spec['arch'] == train.VERSION
    assert spec['source'] == train.digest_source()
    assert spec['manifest'] == digest((ROOT/'manifest.json').read_bytes())
    return spec['manifest']


def trial_state(net, frozen, opt):
    net.load_state_dict(frozen['model'])
    # load_state_dict creates new CUDA storage for optimizer tensors from CPU.
    opt.load_state_dict(frozen['optimizer'])
    torch.set_rng_state(frozen['rng'])
    if frozen['cuda'] is not None:
        torch.cuda.set_rng_state(frozen['cuda'])


def interrupted():
    if (ROOT/'yield-request').exists():
        raise InterruptedError('yield requested')


def compare(target):
    manifest_hash = source_check()
    saved = torch.load(ROOT/'latest.pt', map_location='cpu', weights_only=True)
    assert saved['digest'] == manifest_hash and saved['arch'] == train.VERSION
    s = saved['progress']
    for group in saved['optimizer']['param_groups']:
        group['fused'] = True
    net, teacher = train.setup('cuda')
    fast = RetainedACS().to('cuda').train()
    opt, fast_opt = [train.optimizer(m,'cuda') for m in (net,fast)]
    # Record CUDA stream boundaries without forcing intermediate synchronizations.
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    def track(f,index):
        def timed(*args,**kwargs):
            value=f(*args,**kwargs)
            marks[index].record()
            return value
        return timed
    for m,o in [(net,opt),(fast,fast_opt)]:
        m.encode=track(m.encode,1)
        m.register_forward_hook(lambda *_:marks[2].record())
        o.register_step_pre_hook(lambda *_:marks[4].record())
    train.objective=track(train.objective,3)
    jobs = train.order(s['epoch'])
    current = jobs[s['slot']]
    # Compare the resumed temporal state, plus a full expert window and
    # a masked sequence. Never feed an expert target to the student.
    cases = [(Clip(current, s['epoch']),s['offset'],train.restore(saved['memory'],'cuda')),
             (Clip(next(e for e in jobs if e['name']=='expert' and e['n']>50),
                   s['epoch'],hold=-1,drop=False),20,None),
             (Clip(next(e for e in jobs if e['name']=='scale' and e['n']>50),
                   s['epoch'],hold=1,drop=True),0,None)]
    result = dict(step=s['steps'],frames=s['frames'],manifest=manifest_hash,
                  signature=signature(),torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(),cases=[])
    print('paired CUDA check',s['steps'],flush=True)
    for ix,(clip,start,initial) in enumerate(cases):
        interrupted()
        before=time.monotonic()
        a,b,batch=next(clip.batches(offset=start,n=10))
        load=time.monotonic()-before
        raw=batch[0]
        info=dict(tag=clip.e['tag'], start=a, n=b-a, read_seconds=load,
                  images=len(raw[1]),scans=len(raw[2]),writes=sum(len(f.writes) for f in raw[0]))
        baseline=None
        measurements=[[],[]]
        for rep in range(3):
            for variant in ((0,1) if rep!=1 else (1,0)):
                interrupted()
                m,o=(net,opt) if not variant else (fast,fast_opt)
                m.zero_grad(set_to_none=True)
                trial_state(m,saved,o)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                marks[0].record()
                out,d=train.update(m,teacher,o,batch,initial,clip,'cuda')
                marks[-1].record()
                torch.cuda.synchronize()
                took=time.perf_counter()-begin
                peak=torch.cuda.max_memory_allocated()/2**20
                measurements[variant].append(took)
                name='new' if variant else 'old'
                if rep:
                    phases=[a.elapsed_time(b) for a,b in zip(marks,marks[1:])]
                    info.setdefault(name+'_phase_ms',[]).append(phases)
                info[name+'_peak_mib']=max(peak,info.get(name+'_peak_mib',0))
                info[name+'_recomputed']=m.writer.checkpoint_writes
                print(ix,rep,name,round(took,3),round(peak),d['loss'],m.writer.checkpoint_writes,flush=True)
                if rep==0:
                    grad=torch.cat([p.grad.detach().float().flatten() for p in m.parameters()
                                    if p.grad is not None]).cpu()
                    if not variant:
                        baseline=(d,grad,out.value.cpu(),out.stamp.cpu())
                    else:
                        old,ref,x,stamp=baseline
                        assert old['counts']==d['counts'] and old['terms'].keys()==d['terms'].keys()
                        assert torch.equal(stamp,out.stamp.cpu())
                        info['loss']=d['loss']
                        info['counts']=d['counts']
                        info['term_delta']=max(abs(v-old['terms'][k]) for k,v in d['terms'].items())
                        info['state_delta']=float((x-out.value.cpu()).abs().max())
                        info['gradient_cosine']=float(torch.cosine_similarity(grad.double(),ref.double(),dim=0))
                        info['gradient_relative']=float((grad-ref).norm()/ref.norm().clamp_min(1.e-10))
                        info['stamp_equal']=True
                del out
        info.update(old=measurements[0][1:],new=measurements[1][1:])
        result['cases'].append(info)
        save(target/'trial.json',result)
    result['gain']=sum(median(i['old']) for i in result['cases'])/sum(median(i['new']) for i in result['cases'])
    result['ok']=all(r['term_delta']<1.e-5 and r['state_delta']<1.e-4 and
                     r['gradient_cosine']>.9999 and r['gradient_relative']<.01 and
                     r['new_peak_mib']<27500 for r in result['cases']) and result['gain']>1.03
    save(target/'result.json',result)
    print('paired result',result['ok'],result['gain'],flush=True)


def main():
    train.manifest=read(ROOT/'manifest.json')
    if REQUEST.exists():
        run=REQUEST.read_text().strip()
        if not run.isalnum():
            raise ValueError('invalid trial name')
        target=ROOT/('cuda-trial-'+run)
        target.mkdir()
        REQUEST.rename(target/'request')
        try:
            compare(target)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            save(target/'error.json',dict(error=str(exc)))
        # The scheduling service checks other users again before resuming.
        sys.exit(75)
    if ENABLED.exists():
        profile=read(ENABLED)
        if profile.get('ok') and profile['signature']==signature() and profile['manifest']==source_check():
            train.NativeACS=RetainedACS
            print('CUDA retaining write activations',flush=True)
        else:
            print('CUDA profile no longer matches, using default',flush=True)
    train.train('cuda')


if __name__=='__main__':
    main()
