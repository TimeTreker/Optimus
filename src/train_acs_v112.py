"""Train only a new sparse height classifier on the four V1.11 groups."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time,sys
import numpy as np
import torch
from torch.nn import functional as F
import cv2
from acs_v112 import LowHead,geometry,delivered,detect,XY
from labels_acs_v112 import ROOT,WEB,DEST,REF,Stream,datasets,label_frame,cloud,read,save,current_scan
from train_acs_native_points import native

CACHE=ROOT/'features'


def perturbed(xyz,keys,feat,road,free,rng):
    # Training-only return augmentation. Draw untargeted rectangles anywhere
    # on a measured, nearly flat road patch. No dev clip/region is consulted.
    sel=keys[road[keys]&free[keys]&(abs(feat[:,0])<.06)&(feat[:,11]>0)]
    if len(sel)<3:return
    center=XY[rng.choice(sel)]
    sign=rng.random()<.68
    amount=rng.uniform(.20,.68) if sign else rng.uniform(.02,.13)
    patch=(abs(xyz[:,:2]-center)<rng.uniform(.35,1.15,size=2)).all(1)
    if patch.sum()<2 or np.ptp(xyz[patch,2])>.12:return
    new=xyz.copy()
    new[patch,2]+=amount+rng.normal(0,.009,size=int(patch.sum()))
    i=np.floor((xyz[patch,:2]+20)/.4).astype(int)
    cells=np.unique(i[:,0]*100+i[:,1])
    k,x,_=geometry(new)
    mask=np.isin(k,cells)&road[k]&free[k]
    if not mask.any():return
    return x[mask],np.full(int(mask.sum()),int(sign),'u1')


def extract(e,short=False):
    tag=e['tag']
    path=CACHE/(tag+'.npz')
    if not short and path.exists():
        with np.load(path) as d:return dict(zip(d['names'].tolist(),map(int,d['c'])))
    clip=Stream(e,0,hold=-1,drop=False)
    labels=clip.supervision
    audit=read(DEST/(tag+'.json'))
    assert audit['sha']==e['sha']
    rng=np.random.default_rng(int(e['sha'][:8],16))
    a,b,w=[],[],[]
    count=Counter()
    def append(x,y,aug):
        if not len(x):return
        a.append(x)
        b.append(y)
        w.append(np.full(len(x),int(aug),'u1'))
    for i,f in enumerate(clip.steps[:40] if short else clip.steps):
        count['frames']+=1
        row=audit['rows'][i]
        assert row['frame']==f.frame and row['fresh']==(current_scan(f) is not None)
        if not row['valid'] or not row['fresh']:continue
        count['fresh']+=1
        raw=cloud(labels.files[i])
        xyz=delivered(f,native(raw)[1])
        keys,x,_=geometry(xyz)
        _,road,state=label_frame(labels,i,raw)
        # The sparse edits are applied only to the training target. Unresolved
        # road positives do not receive binary supervision from this branch.
        for cell in row['cells']:
            k=cell['k']
            assert state[k]==cell['old']
            state[k]=cell['new'] if cell.get('raised') or cell.get('flat') else 0
        positive=road[keys]&(state[keys]==2)
        free=state==1
        negative=road[keys]&free[keys]
        # Keep all difficult negatives, plus an unbiased sample of easy terrain.
        mask=positive|(negative&((x[:,0]>.08)|(rng.random(len(keys))<.045)))
        append(x[mask],positive[mask].astype('u1'),False)
        count.update(real=int(positive.sum()),neg=int((negative&mask).sum()))
        aug=perturbed(xyz,keys,x,road,free,rng)
        if aug is not None:
            features,y=aug
            append(features,y,True)
            count.update(augpos=int(y.sum()),augneg=len(y)-int(y.sum()))
    if not short:
        with path.with_suffix('.part').open('wb') as fp:
            np.savez(fp,x=np.concatenate(a) if a else np.empty((0,12),'f4'),
                     y=np.concatenate(b) if b else np.empty(0,'u1'),aug=np.concatenate(w) if w else np.empty(0,'u1'),
                     names=list(count),c=list(count.values()))
        path.with_suffix('.part').replace(path)
    else:
        net=LowHead()
        xx=torch.from_numpy(np.concatenate(a))
        z=net(xx)
        loss=F.binary_cross_entropy_with_logits(z,torch.from_numpy(np.concatenate(b)).float())
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())
    return dict(count)


def main(mode):
    torch.manual_seed(112113)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    groups,dev=datasets()
    if mode=='test':
        pts=np.array([[x,y,-.06*x+.01*y] for x in np.arange(-9.,-2.,.18) for y in np.arange(-3.,3.,.18)])
        patch=(abs(pts[:,0]+5.)<.45)&(abs(pts[:,1])<.45)
        assert not geometry(pts)[2].any()
        pts[patch,2]+=.26
        assert geometry(pts)[2].any()
        counts=extract(groups[0][0],True)
        assert counts['frames']==40 and counts['augpos']>0
        print('PASS 40-frame backward, rear slope and 26 cm patch',counts)
        save(ROOT/'test112.json',counts)
        return
    assert (ROOT/'test112.json').exists()
    if mode=='features':
        assert read(WEB/'labels.json')['train']['valid']==39765
        progress=[]
        with ProcessPoolExecutor(max_workers=16) as pool:
            for j,g in enumerate(groups):
                c=Counter()
                for v in pool.map(extract,g):
                    c.update(v)
                    save(WEB/'prepare.json',dict(group=j+1,frames=10000*j+c['frames']))
                assert c['frames']==10000
                progress.append(dict(c))
                print('group',j+1,c)
        save(WEB/'features.json',progress)
        return
    device='cuda' if mode=='train' else 'cpu'
    net=LowHead().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.002)
    features=read(WEB/'features.json')
    rows=[]
    checkpoint=ROOT/'groups'
    assert not (checkpoint/'group-001.pt').exists()
    start=time.monotonic()
    for j,g in enumerate(groups,1):
        parts=[]
        for e in g:
            with np.load(CACHE/(e['tag']+'.npz')) as d:parts.append((d['x'],d['y'],d['aug']))
        x,y,s=[torch.as_tensor(np.concatenate(arrs),device=device,dtype=torch.float32) for arrs in zip(*parts)]
        assert int(y.sum())==features[j-1]['real']+features[j-1]['augpos']
        # Higher weight for real high returns. Keep far more unaugmented negatives.
        weight=(1+4*y)*(1+3*y*(1-s))
        losses=[]
        for ep in range(3):
            accum=torch.zeros((),device=device)
            for ix in torch.randperm(len(y),device=device).split(1024):
                logits=net(x[ix])
                loss=F.binary_cross_entropy_with_logits(logits,y[ix],weight=weight[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                accum+=loss.detach()*len(ix)
            losses.append(float(accum/len(y)))
        row=dict(group=j,frames=j*10000,items=len(y),loss=losses,seconds=time.monotonic()-start,device=device,
                 steps=int(opt.state[next(net.parameters())]['step']))
        rows.append(row)
        print('trained',row)
        path=checkpoint/f'group-{j:03d}.pt'
        torch.save(dict(model=net.state_dict(),progress=row),path.with_suffix('.part'))
        path.with_suffix('.part').replace(path)
        save(WEB/'training.json',rows)


if __name__=='__main__':main(sys.argv[1])
