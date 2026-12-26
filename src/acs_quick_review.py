"""Small fixed, held-out check at each independent whole-clip boundary."""
from collections import Counter
import time
import torch
from acs_staged import ROOT, WEB, REF, amp, sensor_batch, read, save
from acs_staged_review import metrics, Stream, tracks, spatial, map_score
from acs_v12 import ACS12
from train_acs_native import atomic


@torch.inference_mode()
def score(net,device,stage,m,index,interrupt,on_progress):
    dev={e['tag']:e for e in m['dev']}
    training=net.training
    total=Counter()
    net.eval()
    try:
        for tag in index['quick']:
            clip=Stream(dev[tag],0)
            state=None
            for a,b,batch in clip.batches(n=10,learn=False):
                interrupt()
                raw,_,_,_,labels=sensor_batch(batch,stage)
                with amp(device):
                    out=net(raw,state,auxiliary=True)
                state=out['state']
                spatial(total,out,labels,raw)
                for j in range(b-a):
                    lanes,links,_=tracks(net,out,j)
                    map_score(total,lanes,links,labels,j)
                total.update(n=b-a,available=int(out['available'].sum()))
                on_progress(total['n'])
                del out
        assert total['n']==index['quick_n']
        result=metrics(total)
        result.pop('chart_iou')
        return result
    finally:
        net.train(training)


def progress(s,groups):
    closed=s.get('closed',0)
    i=min(closed,len(groups)-1)
    g=groups[i]
    offset=sum(x['frames'] for x in groups[:i])
    done=s['frames']-offset
    assert 0<=done<=g['frames']
    return dict(id=g['id'],number=i+1,parts=len(groups),frames=done,total=g['frames'],
                clips=g['clips'],complete=closed==len(groups))


def difference(s):
    prior=s.get('group_start',{})
    def delta(key):
        return {k:v-prior.get(key,{}).get(k,0) for k,v in s[key].items()}
    num=delta('num')
    means={k:v/num[k] for k,v in delta('sums').items() if num[k]}
    return dict(means=means,counts=delta('counts'),windows=num,groups=delta('groups'))


def boundary(net,device,stage,s,m,groups,index,interrupt,report,persist):
    info=progress(s,groups)
    if info['complete'] or info['frames']!=info['total']:
        return
    assert s['offset']==0
    g=groups[info['number']-1]
    row=dict(epoch=s['epoch'],stage=stage,group=info['id'],number=info['number'],
             trained=s['trained'],steps=s['steps'],frames=g['frames'],**difference(s))
    assert row['groups']=={k:g[k] for k in ('scale','expert')}
    persist()  # Pending evaluation survives a device hand-off at a group boundary.
    target=ROOT/'group-weights'/f"epoch-{s['epoch']:03d}"
    target.mkdir(exist_ok=True,parents=True)
    atomic(target/f"group-{g['id']:03d}.pt",dict(model=net.state_dict(),training=row,
           manifest=index['manifest'],tags=g['tags']))
    basefile=WEB/'quick-v12-e3.json'
    def evaluate(model,which,label):
        def show(n):
            report('quick',quick_model=label,dev_frames=n,quick_total=index['quick_n'])
        show(0)
        return score(model,device,which,m,index,interrupt,show)
    if not basefile.exists():
        # Model construction must not perturb the training stream.
        with torch.random.fork_rng(devices=[0] if device=='cuda' else []):
            base=ACS12()
            ck=torch.load(REF/'epoch-003.pt',map_location='cpu',weights_only=True)
            assert ck['stats']['epoch']==3 and ck['stats']['n']==9598
            base.load_state_dict(ck['model'])
            del ck
            base.writer.fast=device=='cuda'
            result=evaluate(base.to(device),3,'V1.2 E3')
            save(basefile,dict(tags=index['quick'],metrics=result))
            del base
    base=read(basefile)
    assert base['tags']==index['quick']
    start=time.monotonic()
    result=evaluate(net,stage,'ACS-BEV')
    assert all(result[k]==base['metrics'][k] for k in ('n','lanes','edges'))
    row.update(seconds=time.monotonic()-start,metrics=result)
    output=WEB/'group-results.json'
    rows=read(output) if output.exists() else []
    rows=[r for r in rows if (r['epoch'],r['number'])<(row['epoch'],row['number'])]
    save(output,rows+[row])
    s['group_start']={k:dict(s[k]) for k in ('num','counts','sums','groups')}
    s['closed']=info['number']
    s['last_group']=row
    persist()
    print('GROUP',row['epoch'],row['group'],row['frames'],row['means']['total'],result)
