"""V1.14 frozen-threshold paired evaluation, grouped by path and driving surface."""
from pathlib import Path
from collections import Counter
import base64
import numpy as np
import torch
from evaluate_acs_v113 import (WEB,ROOT,read,save,counts,amp,Stream,combine,
    export,aggregate,png,decode,DEST,attach_packet,Motion,old_models,adjusted,
    current_scan,splits)
from audit_acs_v114 import OLD,zones
from acs_v114 import setup
from test_acs_v114 import invariant

SOURCES=['moving','frozen','guard','uniform','trial']


def checkpoint(path):
    ck=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    p=ck['progress']
    assert p['scheme']=='V1.14' and p['trained']>0
    model=setup('cpu')
    model.branch.load_state_dict(ck['model'],strict=True)
    model.uniform.load_state_dict(ck['uniform'],strict=True)
    return model.eval(),p['trained']


def regions(y,p,masks):
    good=((y&32)>0)&((y&3)>0)
    q=(p&3)==2
    t=(y&3)==2
    c={}
    for k,r in zip(('focus','rim','far'),masks):
        keep=good&r
        for name,z in [('gt',t),('tp',q&t),('fp',q&~t),('bad',t&((p&3)==1))]:
            c[k+'_'+name]=int((keep&z).sum())
    c.update(free_fp=int((good&((y&3)==1)&q).sum()))
    return c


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
            eq=pred['uniform']
            for p in [pred,eq]:invariant(p)
            old=(pred['original_chart']>=0).cpu().numpy()
            packed={}
            for name,p in [('trial',pred),('uniform',eq)]:
                packed[name]=((p['chart']>=0).cpu().numpy(),p['label'].cpu().numpy(),
                              p['height'].float().cpu().numpy(),p['conflict'].cpu().numpy())
            packed['frozen']=(old,pred['original'].cpu().numpy(),pred['original_height'].float().cpu().numpy(),
                               pred['original_conflict'].cpu().numpy())
            packed['guard']=(old,pred['protected'].cpu().numpy(),None,None)
            del pred,eq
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
            if refs is not None:
                points=raw[2].get(f.index,(None,))[0]
                _,_,moving,_=engine.update(f,points,ref_chart[j,:,0],ref_label[j])
                v12=combine(moving,ref_chart[j])
            # Reference tensors are used below this line, after both model calls.
            y=target['state'][j,0].numpy()
            maps=target['maps'][j].numpy()
            assert bool(target['valid'][j,0])==r['valid']
            t=combine(y,maps[:,1:])+32*(maps[:,0]&int(r['valid']))
            for cell in r['cells']:
                k=cell['k']
                assert t[k]&3==cell['old']
                t[k]=(t[k]&252)|cell['new']
            if refs is None:
                cached=read(OLD/tag/f'{f.index}.json')
                assert np.array_equal(t,decode(cached['fixed'])) and cached['frame']==f.frame
                v12=decode(cached['masks']['moving'])
                r=dict(r,cells=cached['cells'])
            reg=zones(t)
            d=dict(fixed=png(t),masks={},scores={},heights={},conflicts={},cells=r['cells'],
                   frame=f.frame,index=f.index,fresh=r['fresh'],valid=r['valid'],tag=tag,
                   path=entry.get('path',entry['route']),split=split)
            for name in SOURCES:
                h=cf=None
                if name=='moving':mask=v12
                else:
                    chart,occ,ht,conf=packed[name]
                    mask=combine(occ[j],chart[j])
                    if ht is not None:
                        h,cf=ht[j],conf[j]
                        assert np.isfinite(h).all()
                        d['heights'][name]=png(np.rint(h*80).clip(0,255))
                        d['conflicts'][name]=png(cf.astype('u1'))
                c=counts(t,mask,r['cells'],h,cf)
                c.update(regions(t,mask,reg))
                assert sum(c[k+'_fp'] for k in ('focus','rim','far'))==c['fp']
                if refs is None and name=='frozen':
                    original=decode(cached['masks']['trial'])
                    c['rerun_diff']=int((original!=mask).sum())
                d['masks'][name]=png(mask)
                d['scores'][name]=c
            if stream:
                d['cams']=[base64.b64encode((Path(entry['folder'])/clip.files[f.index][view]).read_bytes()).decode()
                           for view in ('front','rear','left','right')]
            yield r,d
        if b>=end:
            break


def evaluate(net,m,ix,group,report,interrupt,device):
    sets=splits(m,ix)
    dest=WEB/f'g{group}'
    dest.mkdir(exist_ok=True)
    rows=[]
    net.eval()
    total=9598 if group==4 else 1350
    try:
        for split,entries in sets.items():
            if split in ('new','repeated') and group<4:break
            for e in entries:
                clip=[]
                for r,d in paired(net,device,e,split,interrupt=interrupt):
                    entry=export(dest,e,split,r,d)
                    rows.append(entry)
                    clip.append(entry)
                    if len(rows)%20==0:report('evaluate',dev_frames=len(rows),dev_total=total)
                save(dest/e['tag']/'frames.json',clip)
                print('review',group,e['tag'],len(rows),flush=True)
        assert len(rows)==total and len({(r['tag'],r['index']) for r in rows})==total
        parts=aggregate(rows)
        prev=read(OLD/'metrics.json')
        for split in set(r['split'] for r in rows):
            q=parts[split]
            assert all(q['moving'][k]==v for k,v in prev[split]['moving'].items())
            for name in ('trial','uniform','guard'):
                assert q[name]['road_tp']==q['frozen']['road_tp']
                assert q[name]['road_union']==q['frozen']['road_union']
            print('RERUN',split,q['frozen']['rerun_diff'],flush=True)
        assert parts['quick']['trial']['n']==900
        if group==4:assert sum(r['valid'] for r in rows)==9555
        save(dest/'index.json',rows)
        save(dest/'metrics.json',parts)
        return parts
    finally:net.train()
