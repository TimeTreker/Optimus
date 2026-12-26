"""Four paired checkpoints, existing audited routes, then unselected development routes."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import base64
from pathlib import Path
import time
import numpy as np
import cv2
import torch
from acs_v110_review import png,Stream,ROOT,WEB,read,save,amp
from acs_v111_review import decode
from acs_v111 import load_model
from acs_v112 import geometry,delivered,promote,load_low
from acs_v113 import START,SCALE,setup
from acs_v17 import attach_packet
from evaluate_acs_v112 import calc,area,Motion,DEST,current_scan,cloud,native
from acs_staged_review import camera_files
from calibrate_acs_v111 import adjusted

PREV=Path('/v112')
OLD=PREV/'web'
COUNTS=dict(quick=904,positive=446,repeated=1138,new=7110)
SOURCES=['base','moving','local','gate','pure']


def splits(m,ix):
    selected=set(ix['quick'])|{'dev-772','dev-1541'}
    routes={e['path'] for e in m['dev'] if e['tag'] in selected}
    seen=set(t for g in ix['groups'][:4] for t in g['tags'])
    train={e['path'] for e in m['train'] if e['tag'] in seen and 'path' in e}
    assert len(seen)==163 and len(routes)==5 and m['locked']==6
    groups={k:[] for k in COUNTS}
    for e in m['dev']:
        assert e['path'] not in train and e['tag'] not in seen
        split=('quick' if e['tag'] in ix['quick'] else 'positive' if e['tag'] in selected else
               'repeated' if e['path'] in routes else 'new')
        groups[split].append(e)
    assert {k:sum(e['n'] for e in v) for k,v in groups.items()}==COUNTS
    return groups


def rules(f,points,p):
    # Pure has no neural map, no learned threshold, no history. Mark uncertain
    # planes unknown. Gate is the old V1.12 ablation on the V1.11 background.
    pure=np.zeros_like(p)
    ids=np.empty(0,dtype=int)
    if current_scan(f) is not None:
        k,x,ok=geometry(delivered(f,points))
        plane=(x[:,-1]>0)&(abs(x[:,0])<=.12)&(x[:,1]<=.12)
        pure[k[plane]]=1
        ids=k[ok]
        pure[ids]=2
    gate=(p&252)|promote(p&3,ids,(p&4)>0)[0]
    return dict(pure=pure,gate=gate)


def counts(y,p,cells,h=None,conflict=None,pure=False):
    c=calc(y,p,cells)
    core=(y&32)>0
    known=core&((y&3)>0)
    c['abstain']=int((known&((p&3)==0)).sum())
    c['known']=int(known.sum())
    if not pure:
        c.update(area(y,p))
        # .4 m: the four axis neighbours are within .5 m, diagonals are not.
        def near(a):
            return cv2.dilate(a.reshape(200,100).astype('u1'),
                              cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))).ravel()>0
        a=core&((y&8)>0)
        b=core&((p&8)>0)
        c.update(edge_hit=int((a&near(b)).sum()),edge_valid=int((b&near(a)).sum()),edge_pred=int(b.sum()))
    if h is not None:
        c.update(conflict=int((conflict&core).sum()))
        for z in cells:
            if z.get('raised') or z.get('flat'):
                err=abs(float(h[z['k']])-max(0.,z['h']))
                c.update(h_n=1,h_sum=err)
                if z.get('raised'):c.update(high_n=1,high_sum=err)
    return c


def pack(y,preds,r,h=None,conflict=None):
    result=dict(fixed=png(y),masks={},scores={},cells=r['cells'],frame=r['frame'],index=r['i'],
                fresh=r['fresh'],valid=r['valid'])
    for k,p in preds.items():
        result['masks'][k]=png(p)
        result['scores'][k]=counts(y,p,r['cells'],h if k=='trial' else None,conflict,k=='pure')
    if h is not None:
        result['height']=png(np.rint(h*80).clip(0,255))
        result['conflict']=png(conflict.astype('u1'))
    return result


def export(folder,e,split,r,record):
    tag=e['tag']
    root=folder/tag
    root.mkdir(exist_ok=True,parents=True)
    loc=dict(tag=tag,path=e['path'],split=split)
    save(root/f"{r['i']}.json",dict(record,**loc))
    return dict(loc,**{k:record[k] for k in ('index','frame','valid','fresh','scores')})


def reference(task):
    split,e=task
    tag=e['tag']
    clip=Stream(e,0,hold=-1,drop=False)
    labels=read(DEST/(tag+'.json'))
    assert labels['sha']==e['sha']
    rows=[]
    for f,r in zip(clip.steps,labels['rows'],strict=True):
        z=read(OLD/'frames'/tag/f'{f.index}.json')
        assert z['frame']==f.frame==r['frame'] and f.index==r['i']
        y,p=decode(z['fixed']),decode(z['base'])
        assert r['valid']==bool((y&32).any()) and r['fresh']==(current_scan(f) is not None)
        points=native(cloud(clip.supervision.files[f.index]))[1] if r['fresh'] else None
        pred=dict(base=p,**rules(f,points,p))
        for name in ('moving','local'):
            q=p.copy()
            ids=z['change'][name]
            q[ids]=(q[ids]&252)|2
            pred[name]=q
        r=dict(r,cells=z['cells'])
        rows.append(export(WEB/'ref',e,split,r,pack(y,pred,r)))
    print('paired',tag,len(rows),flush=True)
    return rows


def aggregate(rows):
    parts=defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        if not r['valid']:continue
        for key in (r['split'],r['tag'],'path-'+str(r['path']),r['split']+('-now' if r['fresh'] else '-late')):
            for name,c in r['scores'].items():
                parts[key][name].update(c)
    return parts


def prepare():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    groups=splits(read(ROOT/'manifest.json'),read(WEB/'groups-10k.json'))
    tasks=[(k,e) for k in ('quick','positive') for e in groups[k]]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=[r for block in pool.map(reference,tasks) for r in block]
    totals=aggregate(rows)
    old=read(OLD/'scores.json')
    for s in ['quick','positive']:
        for name in ['base','local','moving']:
            c=totals[s][name]
            assert all(c[k]==v for k,v in old[s]['scores'][name]['fixed'].items())
            assert all(c[k]==old[s]['area'][k] for k in ('road_tp','road_union','long'))
    save(WEB/'ref'/'index.json',rows)
    save(WEB/'baseline.json',totals)
    print('BASELINES PASS',len(rows),totals['quick']['base'],flush=True)

def checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    s=ck['progress']
    assert s['scheme']=='V1.13' and s['trained']>0
    model=setup('cpu')
    model.load_state_dict(ck['model'],strict=True)
    return model.eval(),s['trained']


def old_models(device):
    net,head,_=load_model(START,device)
    return net,head,read(SCALE)['scale'],load_low(PREV/'groups/group-004.pt')


def combine(state,chart):
    return state+4*chart[:,0].astype('u1')+8*chart[:,1].astype('u1')+16*chart[:,2].astype('u1')


def paired(net,device,entry,split,refs=None,limit=None,stream=False,interrupt=lambda:None):
    tag=entry['tag']
    clip=Stream(entry,0,hold=-1,drop=False)
    labels=read(DEST/(tag+'.json'))
    assert labels['sha']==entry['sha']
    if refs is not None:
        base,head,scale,low=refs
        engine=Motion(low)
    state=prev=None
    end=entry['n'] if limit is None else min(entry['n'],limit)
    for a,b,(raw,_,_,_,target) in clip.batches(n=5 if stream else 10,learn=False):
        interrupt()
        attach_packet(entry,raw)
        with torch.no_grad(),amp(device):
            pred=net(raw,state)
            state=pred['state']
            chart=(pred['chart']>=0).cpu().numpy()
            occ=pred['label'].cpu().numpy()
            height=pred['height'].float().cpu().numpy()
            conflicts=pred['conflict'].cpu().numpy()
            del pred
            assert np.isfinite(height).all()
            if refs is not None:
                z=base(raw,prev)
                prev=z['state']
                proposal=head(z)
                proposal['chart'][...,1]=adjusted(z['chart'][...,1],proposal['chart'][...,1],scale)
                ref_chart=(proposal['chart']>=0).cpu().numpy()
                ref_label=proposal['surface'].argmax(-1).byte().cpu().numpy()
                del z,proposal
        for j,f in enumerate(raw[0][:end-a]):
            r=labels['rows'][f.index]
            assert r['frame']==f.frame and r['i']==f.index and r['fresh']==(current_scan(f) is not None)
            predictions=dict(trial=combine(occ[j],chart[j]))
            if refs is not None:
                points=raw[2].get(f.index,(None,))[0]
                p=combine(ref_label[j],ref_chart[j])
                local,_,moving,_=engine.update(f,points,ref_chart[j,:,0],ref_label[j])
                predictions.update(base=p,local=(p&252)|local,moving=(p&252)|moving,**rules(f,points,p))
            # Offline masks and sparse label fixes never enter either network.
            y=target['state'][j,0].numpy()
            maps=target['maps'][j].numpy()
            assert bool(target['valid'][j,0])==r['valid']
            t=combine(y,maps[:,1:])+32*(maps[:,0]&int(r['valid']))
            for cell in r['cells']:
                k=cell['k']
                assert t[k]&3==cell['old']
                t[k]=(t[k]&252)|cell['new']
            if refs is None:
                cached=read(WEB/'ref'/tag/f'{f.index}.json')
                assert np.array_equal(t,decode(cached['fixed'])) and cached['frame']==f.frame
                r=dict(r,cells=cached['cells'])
            d=pack(t,predictions,r,height[j],conflicts[j])
            if refs is None:
                for key in ('masks','scores'):
                    d[key].update(cached[key])
            if stream:
                d['cams']=[base64.b64encode((Path(entry['folder'])/clip.files[f.index][view]).read_bytes()).decode()
                           for view in ('front','rear','left','right')]
            elif split not in ('quick','positive'):
                camera_files(clip,f)
            yield r,dict(d,tag=tag,path=entry.get('path',entry['route']),split=split)
        if b>=end:break


def evaluate(net,m,ix,group,report,interrupt,device):
    groups=splits(m,ix)
    dest=WEB/f'g{group}'
    dest.mkdir(exist_ok=True)
    rows=[]
    refs=None
    net.eval()
    total=9598 if group==4 else 1350
    try:
        for split,entries in groups.items():
            if split in ('new','repeated'):
                if group<4:break
                if refs is None:refs=old_models(device)
            for e in entries:
                for r,d in paired(net,device,e,split,refs,interrupt=interrupt):
                    rows.append(export(dest,e,split,r,d))
                    if len(rows)%20==0:
                        report('evaluate',dev_frames=len(rows),dev_total=total)
                print('review',group,e['tag'],len(rows),flush=True)
        assert len(rows)==total and len({(r['tag'],r['index']) for r in rows})==total
        parts=aggregate(rows)
        for split in ['quick','positive']:
            for name in SOURCES:
                assert parts[split][name]==read(WEB/'baseline.json')[split][name]
        assert parts['quick']['trial']['n']==900
        if group==4:assert sum(r['valid'] for r in rows)==9555
        save(dest/'index.json',rows)
        save(dest/'metrics.json',parts)
        return parts
    finally:
        net.train()


def preview():
    # Independent, frozen snapshot for UI and end-to-end evaluator checks.
    torch.set_num_threads(12)
    cv2.setNumThreads(1)
    m=read(ROOT/'manifest.json')
    model,n=checkpoint(ROOT/'latest.pt')
    folder=WEB/'preview'
    rows=[]
    for split,tag,limit in [('quick','dev-26',10),('positive','dev-772',90)]:
        entry=next(e for e in m['dev'] if e['tag']==tag)
        for r,d in paired(model,'cpu',entry,split,limit=limit):
            rows.append(export(folder,entry,split,r,d))
            if len(rows)%10==0:
                save(folder/'index.json',rows)
                save(WEB/'preview.json',dict(trained=n,frames=len(rows),metrics=aggregate(rows)))
                print('preview',n,len(rows),flush=True)
    assert len(rows)==100
    # Check the live V1.11/V1.12 regeneration path with two training frames.
    # No additional unseen route is inspected before the final group.
    tag=read(WEB/'groups-10k.json')['groups'][0]['tags'][0]
    entry=next(e for e in m['train'] if e['tag']==tag)
    sample=list(paired(model,'cpu',entry,'custom',old_models('cpu'),2,True))
    assert len(sample)==2 and set(sample[0][1]['scores'])==set(SOURCES+['trial'])
    save(WEB/'preview-check.json',dict(trained=n,clip=tag,frames=2))


if __name__=='__main__':
    import sys
    if 'preview' in sys.argv:preview()
    else:prepare()
