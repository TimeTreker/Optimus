"""A single, resumable optimizer with explicit review boundaries."""
from collections import deque
from pathlib import Path
import time
import sys
import torch

from acs_staged import (v12, ROOT, WEB, REF, ARCH, V14, ENDS, weights, protocol, setup,
                        optimizer, update, digest, read, save)
from acs_staged_review import evaluate
from acs_v12_loader import parallel
from train_acs_native import atomic, order, serialize, restore
from acs_shards import INDEX,validate,grouped_order
from acs_quick_review import boundary,progress as group_progress

TOTAL=v12.TOTAL
SWITCH=ROOT/'yield-request'


def source(stage):
    names=['acs_staged.py','train_acs_staged.py','acs_staged_review.py',
           'acs_v12_loader.py','acs_v12_review.py']
    if V14:
        names.append('acs_v14.py')
    names.extend(['acs_shards.py','acs_quick_review.py'])
    if stage>=2:
        names.extend(['acs_staged_pose.py','acs_v13_pose.py','acs_v13.py'])
    return {name:digest(Path(name).read_bytes()) for name in names}


def begin(stage):
    first=1 if stage==1 else ENDS[stage-2]+1
    return dict(arch=ARCH,stage=stage,epoch=first,frames=0,trained=(first-1)*TOTAL,total=TOTAL,
                steps=0,slot=0,offset=0,limit=ENDS[stage-1],groups=dict(scale=0,expert=0),
                curve=[],history=[],sums={},num={},counts={},preview=-1,timing={},cosines=[])


def check_position(s,jobs):
    assert sum(e['n'] for e in jobs[:s['slot']])+s['offset']==s['frames']
    assert (s['epoch']-1)*TOTAL+s['frames']==s['trained']


def check_resume(ck,spec,m,index):
    if ck['spec']==spec:
        return False
    if V14:
        raise ValueError('V1.4 requires matching model, data, optimizer and code')
    # One-time conversion of the running ungrouped S1 job only. Verify the
    # old source hash and every past/partially consumed recording before reuse.
    legacy=dict(spec)
    legacy.pop('data_order')
    code=dict(legacy['source'])
    for name in ('acs_shards.py','acs_quick_review.py'):
        code.pop(name)
    code['train_acs_staged.py']='b447d25c8c5ae564ff6f4add3563a32dc435c355cde336a1c0faab2571bc832b'
    legacy['source']=code
    s=ck['progress']
    if (spec['stage']!=1 or s['epoch']!=1 or spec['data_order']['only'] is not None
            or ck['spec']!=legacy or s['frames']>=index['size']):
        raise ValueError('unrecognized training specification')
    old=order(1)
    new,_=grouped_order(m,index,1)
    n=s['slot']+int(s['offset']>0)
    assert old[:n]==new[:n] and (s['offset']==0 or ck['memory'] is not None)
    check_position(s,new)
    return True


def main(device):
    m,ref=protocol()
    pilot=read(WEB/'pilot.json')
    assert pilot['initial']==digest((REF/'start.pt').read_bytes())
    assert pilot['source']==digest(Path('acs_staged.py').read_bytes())
    if V14:
        assert pilot['fusion_source']==digest(Path('acs_v14.py').read_bytes())
    assert pilot['manifest']==ref['manifest'] and pilot['arch']==ARCH
    stage=int((ROOT/'stage').read_text()) if (ROOT/'stage').exists() else 1
    loss_weights=weights(stage)
    spec=dict(source=source(stage),pilot=pilot,stage=stage,weights=loss_weights)
    if not INDEX.exists():
        from acs_shards import create
        create()
    index=validate(m,read(INDEX))
    only_path=ROOT/'only-group'
    only=int(only_path.read_text()) if only_path.exists() else None
    if only is not None:
        assert stage==1 and 1<=only<=len(index['groups'])
    spec['data_order']=dict(sha=digest(INDEX.read_bytes()),only=only)
    latest=ROOT/f'latest-{stage}.pt'
    models=setup(device,stage)
    net=models[0]
    opt=optimizer(net,device)
    if stage==3:
        for group in opt.param_groups:
            group['lr']*=.5
    state=None
    s=begin(stage)
    if only is not None:
        s.update(total=index['groups'][only-1]['frames'],limit=1,only=only)
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=True)
        if check_resume(ck,spec,m,index):
            backup=ROOT/'before-groups-1.pt'
            if not backup.exists():
                backup.hardlink_to(latest)
            print('Verified original prefix',ck['progress']['frames'],ck['progress']['steps'])
        net.load_state_dict(ck['model'])
        for group in ck['optimizer']['param_groups']:
            group['fused']=device=='cuda'
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng'])
        if device=='cuda' and ck['cuda'] is not None:
            torch.cuda.set_rng_state(ck['cuda'])
        state=restore(ck['memory'],device)
        s=ck['progress']
        del ck
    elif stage>1:
        previous=torch.load(ROOT/f'latest-{stage-1}.pt',map_location='cpu',weights_only=True)
        progress=previous['progress']
        assert previous['spec']['pilot']==pilot and progress['stage']==stage-1
        assert progress['epoch']==s['epoch'] and progress['trained']==s['trained']
        assert progress['history'][-1]['n']==9598 and progress['history'][-1]['epoch']==s['epoch']-1
        missing,extra=net.load_state_dict(previous['model'],strict=False)
        prefix='registration.' if stage==2 else 'planner.'
        assert not extra and all(k.startswith(prefix) for k in missing)
        s.update(history=progress['history'],steps=progress['steps'])
        del previous
    s.update(device=device,loss_weights=loss_weights,params=sum(p.numel() for p in net.parameters()))
    s.pop('rate',None)
    recent=deque(maxlen=64)
    tick=time.monotonic()

    def report(phase,**kw):
        means={k:v/s['num'][k] for k,v in s['sums'].items()}
        save(WEB/'live.json',dict(s,phase=phase,means=means,updated=time.time(),**kw))
        return means

    def persist():
        atomic(latest,dict(spec=spec,progress=s,model=net.state_dict(),memory=serialize(state),
                           optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                           cuda=torch.cuda.get_rng_state() if device=='cuda' else None))

    def interrupt():
        if SWITCH.exists():
            report('switch')
            persist()
            raise SystemExit(75)

    print('START',stage,device,s['epoch'],s['frames'],s['steps'],s['params'],loss_weights)
    while s['epoch']<=s['limit']:
        epoch=s['epoch']
        jobs,groups=grouped_order(m,index,epoch)
        if only is not None:
            groups=[groups[only-1]]
            tags=set(groups[0]['tags'])
            jobs=[e for e in jobs if e['tag'] in tags]
        def review_boundary():
            s['group']=group_progress(s,groups)
            if s['group']['frames']==s['group']['total'] and not s['group']['complete']:
                assert state is None
                boundary(net,device,stage,s,m,groups,index,interrupt,report,persist)
                s['group']=group_progress(s,groups)

        check_position(s,jobs)
        timing=s['timing'].setdefault(device,dict(frames=0,seconds=0.,dev_seconds=0.))
        review_boundary()
        report('train')
        it=(parallel(jobs,epoch,s['slot'],s['offset'],True,workers=3) if device=='cuda'
            else v12.prefetch(jobs,epoch,s['slot'],s['offset'],False))
        tick=time.monotonic()
        for slot,clip,a,b,batch,stall in it:
            interrupt()
            assert (slot,a)==(s['slot'],s['offset']) and (a==0 or state is not None)
            audit=s['steps'] in (0,1,2,8) or s['steps']%256==0 or (
                stage==3 and clip.e['name']=='expert' and s['steps']%32==0)
            state,d=update(models,opt,clip,batch,state,device,stage,audit)
            wall=time.monotonic()-tick
            timing['seconds']+=wall
            timing['frames']+=b-a
            recent.append((b-a,wall,stall))
            count,total,waiting=map(sum,zip(*recent))
            s['rate']=dict(fps=count/total,epoch_hours=s['total']*total/count/3600,windows=len(recent),
                wait_fraction=waiting/total,peak_mib=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else None)
            s.update(last=d,offset=b,tag=clip.e['tag'],frames=s['frames']+b-a,trained=s['trained']+b-a)
            s['groups'][clip.e['name']]+=b-a
            if 'grads' in d:
                s['grads']=d['grads']
            if d.get('cosine') is not None:
                s['cosines'].append([s['steps'],d['cosine']])
            for k,v in d['counts'].items():
                s['counts'][k]=s['counts'].get(k,0)+v
            if d['loss'] is not None:
                s['steps']+=1
                for k,v in dict(total=d['loss'],**d['terms']).items():
                    s['sums'][k]=s['sums'].get(k,0.)+v
                    s['num'][k]=s['num'].get(k,0)+1
                s['curve']=(s['curve']+[[s['steps'],d['loss'],clip.e['name'],d['terms']]])[-256:]
            if b==clip.e['n']:
                state=None
                s.update(offset=0,slot=slot+1)
            review_boundary()
            report('train')
            interrupt()
            step=s['steps']
            if step in (1,4,16,32) or step%128==0:
                persist()
            if (step in (1,32,128) or step%512==0) and step!=s['preview']:
                report('sample')
                evaluate(net,device,stage,step,interrupt,dest='preview',limit=40)
                s['preview']=step
                persist()
                print('PREVIEW',step,s['frames'],s['rate'])
                report('train')
            tick=time.monotonic()
        check_position(s,jobs)
        assert s['closed']==len(groups)
        if only is not None:
            assert s['frames']==s['total']==s['trained']
            persist()
            report('trial_done')
            return
        assert s['frames']==TOTAL and s['groups']==dict(scale=321046,expert=123831)
        assert sum(t['frames'] for t in s['timing'].values())==TOTAL
        assert all(s['counts'].get(k,0)>0 for k in loss_weights)
        means=report('dev',dev_frames=0)
        persist()
        start=time.monotonic()
        results=evaluate(net,device,stage,s['steps'],interrupt,dest=f'epoch-{epoch}',report=report)
        timing['dev_seconds']+=time.monotonic()-start
        metrics=dict(epoch=epoch,stage=stage,steps=s['steps'],means=means,counts=s['counts'],
                     windows=s['num'],timing=s['timing'],cosines=s['cosines'],**results)
        s['history'].append(metrics)
        ck=dict(model=net.state_dict(),spec=spec,stats=metrics)
        atomic(ROOT/f'epoch-{epoch:03d}.pt',ck)
        # Preserve distinct winners. No selection by total loss across different stages.
        best=s.setdefault('best',{})
        for key in ('lane_f1','half','recall','depth','ade'):
            if key not in metrics or metrics[key] is None:
                continue
            value=metrics[key]
            if key not in best or (value<best[key]['value'] if key in ('depth','ade') else value>best[key]['value']):
                best[key]=dict(epoch=epoch,value=value)
        save(WEB/'epochs.json',s['history'])
        print('EPOCH',metrics)
        s.update(epoch=epoch+1,frames=0,slot=0,offset=0,counts={},sums={},num={},timing={},
                 groups=dict(scale=0,expert=0),cosines=[],closed=0,group_start={})
        persist()
    assert s['trained']==s['limit']*TOTAL
    report('done' if stage==3 else 'review')


if __name__=='__main__':
    assert sys.argv[1] in ('cpu','cuda')
    main(sys.argv[1])
