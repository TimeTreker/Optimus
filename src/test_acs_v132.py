"""CPU-only contracts on disposable inputs. No optimizer state is kept."""
from pathlib import Path
import math
import time
import torch
import numpy as np
import cv2
from acs_v17 import attach_packet, schedule as early
from acs_v113_loss import WEIGHTS
from acs_native_stream import DEADLINE
from test_acs_v131 import audit, contracts
from scope_acs_v131 import plan, schedule, PLAN, BASE, PROOF
from joint_acs_v131 import SEED, VERSION, ROOT, WEB, setup, optimizer, digest, read, save, RATES
from delay_acs_v132 import CONFIG, DelayStream, splat, memory_loss, loss_for, amp, current_scan
from acs_v12_labels import Stream

TRIAL=Path('/trial')
PUBLIC=TRIAL/'web'
STEPS=22424


def chronology(g,db,ix):
    jobs=[db[t] for t in g['tags']]
    order=(early if g['id']<=4 else schedule)(jobs,ix['seed']+g['id'])
    assert sum(b-a for pair in order for _,_,_,a,b in pair)==g['frames']
    return order


def dataset():
    m,db,p=plan()
    ix=read(PLAN)
    assert all(ix[k]==p[k] for k in ('frames','manifest','seed','excluded','isolated','reserved'))
    assert ix['frames']==440756 and ix['isolated']==6
    for g,r in zip(ix['groups'],p['groups'],strict=True):
        assert all(g[k]==v for k,v in r.items())
    old=read(WEB/'extended-live.json')
    assert old['phase']=='done' and old['arch']==VERSION and old['steps']==STEPS
    assert old['loss_weights']==WEIGHTS and old['rates']==RATES and old['frames']==ix['frames']
    assert read(WEB/'tested.json')['seed']==digest(SEED.read_bytes())
    assert read(PROOF)['plan']==digest(PLAN.read_bytes())
    return m,db,ix


def label_hashes(ix):
    return {t:digest((ROOT/'labels'/(t+'.json')).read_bytes()) for g in ix['groups'] for t in g['tags']}


def test():
    torch.set_num_threads(12)
    cv2.setNumThreads(1)
    PUBLIC.mkdir(exist_ok=True,parents=True)
    contracts()
    m,db,ix=dataset()
    labels=label_hashes(ix)
    assert len(labels)==1798 and all(labels[k]==v for k,v in read(PROOF)['labels'].items())
    history=read(WEB/'group-results.json')+read(WEB/'extended-results.json')
    updates=[len(chronology(g,db,ix)) for g in ix['groups']]
    # Fully invalid windows count toward the schedule, not optimizer steps.
    assert updates==[(r['windows']+1)//2 for r in history]
    assert sum(r['updates'] for r in history)==STEPS
    assert all(n>=r['updates'] for n,r in zip(updates,history,strict=True))
    # Known translations and 90 degree rotations in the local x-forward y-left grid.
    field=np.zeros((2,20000),np.float32)
    splat(field,np.array([5050]),np.array([2]),(.4,0,0),0,1)
    assert abs(field[1,5150]-1)<1e-5
    splat(field,np.array([5050]),np.array([1]),(0,0,math.pi/2),0,1)
    assert abs(field[0,4950]-1)<1e-5
    key=ix['groups'][0]['tags'][0]
    entry=db[key]
    trial=DelayStream(entry,1)
    plain=Stream(entry,1,supervise=False)
    zero=DelayStream(entry,1,dict(CONFIG,probability=0))
    def events(s):
        return [(f.deadline, f.live,[(w.cutoff,w.published,[(a.index,a.source,a.depth) for a in w.items])
                                  for w in f.writes]) for f in s.steps]
    assert events(plain)==events(zero)
    assert events(trial)==events(DelayStream(entry,1))
    assert events(trial)!=events(plain) and trial.hidden==plain.hidden
    assert all(f.cap+75000==f.deadline for f in trial.steps)
    assert any(a.index<f.index and a.source==4 for f in trial.steps for w in f.writes for a in w.items)
    for f in trial.steps:
        for k in trial.past[f.index]:
            assert k<f.index and not any(k<i<=f.index for i in trial.resets)
            assert any(a.source==4 and a.index==k and w.published<=f.deadline
                       for j in range(k,f.index+1) for w in trial.steps[j].writes for a in w.items)
    x=next(i for i,s in enumerate(trial.steps) if i>=3 and i<entry['n']-1 and not s.live[4]
           and trial.past[i] and trial.rows[i]['valid'])
    raw,_,_,_,y=trial.training_window(x-2,x+1)
    assert y['late'][-1] and y['past'][-1].sum()>0
    assert all(not hasattr(f,'past') for f in raw[0])
    assert all(a.index<=f.index for f in raw[0] for w in f.writes for a in w.items)
    # Augmented supervision may only have a gradient at labelled, supported
    # positions on frames without a published current LiDAR measurement.
    occ=torch.zeros_like(y['past'],requires_grad=True)
    free=torch.zeros_like(occ,requires_grad=True)
    fake=dict(occ=occ,free=free,available=torch.ones(len(occ),dtype=torch.bool))
    loss,c=memory_loss(fake,y)
    assert torch.isfinite(loss) and loss>0
    loss.backward()
    ok=y['late'][:,None] & (y['past']>0) & y['maps'][:,:,0].bool()
    assert torch.equal(occ.grad!=0,ok) and torch.equal(free.grad!=0,ok)
    no_support=dict(y,past=torch.zeros_like(y['past']))
    assert memory_loss(fake,no_support)[0]==0
    print('TIMELINE PASS',key,c,flush=True)
    # Audit a sample with positive support too. This search only chooses a
    # test fixture. It cannot change training order, weights or sampling.
    found=False
    for tag in labels:
        data=read(ROOT/'labels'/(tag+'.json'))
        if not data['counts'].get('confirmed'):continue
        clip=DelayStream(db[tag],1)
        for i,row in enumerate(data['rows']):
            if i<2 or clip.steps[i].live[4] or not clip.before[i] or not clip.past[i]:continue
            if not any(z.get('raised') for z in row['cells']):continue
            a,b=max(i-2,0),min(i+2,db[tag]['n'])
            raw,_,_,_,y=clip.training_window(a,b)
            sel=(y['past']>0)&y['raised']&y['maps'][:,:,0].bool()
            if not sel.any() or not any(clip.steps[j].live[4] for j in range(a,b)):continue
            occ=torch.zeros_like(y['past'],requires_grad=True)
            free=torch.zeros_like(occ,requires_grad=True)
            fake=dict(occ=occ,free=free,available=torch.ones(len(occ),dtype=torch.bool))
            memory_loss(fake,y)[0].backward()
            assert (occ.grad[sel]<0).all() and (free.grad[sel]>0).all()
            print('OCC GRAD PASS',tag,i,int(sel.sum()),flush=True)
            found=True
            entry=db[tag]
            break
        if found:break
    assert found
    net=setup('cpu')
    opt=optimizer(net,'cpu')
    attach_packet(entry,raw)
    with amp('cpu'):
        out=net(raw)
        total,terms,counts=loss_for(entry,raw,out,y)
    assert torch.isfinite(total) and terms['history']>0 and counts['hist_raised']>0
    total.backward()
    info=audit(net)
    assert min(info['blocks'])>0 and all(info['grads'][k]>0 for k in
                  ('local','fusion','evidence','writer','visual','occ','free','road'))
    assert all(p.grad is None for p in net.net.planner.parameters())
    torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    opt.step()
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==22360474
    save(TRIAL/'hashes.json',labels)
    save(PUBLIC/'preflight.json',dict(frames=ix['frames'],groups=len(updates),updates=updates,
         manifest=ix['manifest'],seed=digest(SEED.read_bytes()),params=22360474,controls=[4,45],
         cfg=CONFIG,trial_counts=counts,grads=info['grads'],time=time.time()))
    print('PASS',float(total.detach()),counts,flush=True)


if __name__=='__main__':
    test()
