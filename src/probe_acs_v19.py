"""Post-hoc BEV readouts on locked perception weights. No training or replay mutations."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,time,traceback,os
import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from acs_v12_labels import Stream,CELLS
from acs_v16 import attach
from acs_staged import ROOT,WEB,amp,read,save
from acs_v12_review import png
from acs_v18 import load_model as load18
from acs_v19 import load_model as load19

DEST=Path('/results')
WORK=Path('/data')
TASKS=('road','boundary','divider','center','free','occupied')
BLOCKS=((0,4),(4,6),(6,8))
LAYERS=('position','sensor','fused','spatial')
WIDTH=(128,128,64)
TAG='dev-212'


def raster(y):
    points=[]
    vectors=[]
    for line in y:
        for a,b in zip(line[:-1],line[1:]):
            v=b-a
            length=np.linalg.norm(v)
            if length<1.e-4:continue
            n=max(1,int(np.ceil(length/.1)))
            points.append(a+(np.arange(n+1)/n)[:,None]*v)
            vectors.append(np.tile(v/length,(n+1,1)))
    result=torch.zeros((len(CELLS),3))
    if points:
        d,i=cKDTree(np.concatenate(points)).query(CELLS,distance_upper_bound=.5)
        ok=np.flatnonzero(d<=.5)
        result[ok,0]=1.
        result[ok,1:]=torch.from_numpy(np.concatenate(vectors)[i[ok]]).float()
    return result


def targets(labels,j):
    chart=labels['maps'][j].float()
    surface=labels['state'][j,0]
    lanes=raster(labels['centers'][j,labels['mask'][j]].numpy())
    truth=torch.cat([chart[:,1:4],lanes[:,:1],(surface[:,None]==torch.tensor([1,2])).float(),lanes[:,1:]],-1)
    core=chart[:,0].bool()&labels['valid'][j,0]
    # No negatives inferred in gaps in the LiDAR returns.
    return truth,(core,core&(surface>0),core&lanes[:,0].bool())


class Probe:
    def __init__(self):
        self.stats={}
        self.pixels=torch.zeros(len(CELLS),8)
        self.samples=torch.zeros_like(self.pixels)
        self.params={}

    def measure(self,z,t,masks):
        for b,((i,j),mask) in enumerate(zip(BLOCKS,masks)):
            self.pixels[:,i:j]+=t[:,i:j]*mask[:,None]
            self.samples[:,i:j]+=mask[:,None]
            if not mask.any():continue
            for name,x in zip(LAYERS[1:],z):
                p=x[mask]
                design=torch.cat((p,torch.ones(len(p),1)),1)
                mat=design.T@torch.cat((design,t[mask,i:j]),dim=1)
                k=name,b
                self.stats[k]=self.stats.get(k,0.)+mat.double()

    def fit(self):
        fallback=self.pixels.sum(0)/self.samples.sum(0).clamp_min(1.)
        # Empirical location-only prediction, smoothed with ten frames of the global mean.
        self.avg=(self.pixels+10*fallback)/(self.samples+10)
        for key,a in self.stats.items():
            d=len(a)
            scale=torch.diag(a[:,:d]).clamp_min(1.)*.0005
            scale[-1]=0.
            self.params[key]=torch.linalg.solve(a[:,:d]+torch.diag(scale),a[:,d:]).float()
        assert len(self.params)==9
        for k in LAYERS[1:]:
            self.params[k]=torch.cat([self.params[k,b] for b in range(3)],dim=1)
            assert self.params[k].isfinite().all()

    def read(self,z):
        rows={'position':self.avg}
        for k,m in zip(LAYERS[1:],z):
            p=self.params[k]
            rows[k]=torch.addmm(p[-1],m,p[:-1])
        return rows


def raw_output(out,j):
    # This is the real perception output. Only the trained probes have a dense lane field.
    chart=out['chart'][j].float().sigmoid().cpu()
    state=out['surface'][j].argmax(1).cpu()
    return torch.cat([chart,chart.new_zeros(len(chart),1),(state[:,None]==torch.tensor([1,2])).float()],1)


def add_histogram(table,pred,t,masks):
    for name,row in pred.items():
        for i in range(6):
            m=masks[int(i>=4)]
            score=(row[m,i].clamp(0.,1.)*200).floor().long()
            bucket=score+201*t[m,i].long()
            table[name][i]+=torch.bincount(bucket,minlength=402).reshape(2,201)


def choose(counts):
    out={}
    for name,hh in counts.items():
        neg,pos=hh.unbind(1)
        tp=pos.flip(1).cumsum(1).flip(1)
        fp=neg.flip(1).cumsum(1).flip(1)
        iou=tp/(pos.sum(1,keepdim=True)+fp).clamp_min(1)
        out[name]=iou.argmax(1).float()/200
    return out


def metrics(pred,truth,masks,cutoffs):
    metrics={}
    masks6=torch.stack([masks[0]]*4+[masks[1]]*2,-1)
    for k,scores in pred.items():
        bits=scores[:,:6]>=cutoffs[k]
        y=truth[:,:6].bool()
        both=((bits&y)&masks6).sum(0)
        union=((bits|y)&masks6).sum(0)
        n,ang=0,0.
        if k!='native':
            a=scores[masks[2],6:]
            b=truth[masks[2],6:]
            n=len(a)
            ang=float(torch.acos((torch.nn.functional.normalize(a,dim=-1)*b).sum(1).clamp(-1,1)).rad2deg().sum())
        else:
            both[3]=union[3]=0
        metrics[k]=both.tolist()+union.tolist()+[ang,n]
    return metrics


def make_picture(scores,masks,cut):
    bits=(scores[:,:6]>=cut).byte()
    codes=(bits*(2**torch.arange(6))).sum(1)+64*masks[0].long()+128*masks[1].long()
    return png(codes.numpy())


def summarize(rows):
    res={}
    for k in (*LAYERS,'native'):
        v=np.asarray([r['counts'][k] for r in rows],dtype='f8').sum(0)
        res[k]={task:float(v[i]/v[6+i]) if v[6+i] else None for i,task in enumerate(TASKS)}
        res[k]['angle']=float(v[12]/v[13]) if v[13] else None
    return res


@torch.inference_mode()
def run(which,quick=False,device='cpu',observer=None):
    assert which in ('18','19')
    torch.set_num_threads(int(os.environ.get('PROBE_THREADS','10')))
    cv2.setNumThreads(1)
    stamp=time.monotonic()
    ref=ROOT if which=='19' else Path('/v18')
    ck=ref/'groups/group-004.pt'
    path=WORK/(('smoke' if quick else 'frozen')+('' if device=='cpu' else which))
    path.mkdir(exist_ok=True)
    web=path if quick else (DEST if device=='cpu' else DEST/('readout'+which))
    web.mkdir(exist_ok=True)
    manifest=read(ROOT/'manifest.json')
    ix=read(WEB/'groups-10k.json')
    assert manifest['locked']==6
    catalog={x['tag']:x for x in manifest['train']+manifest['dev']}
    train=[]
    held=[]
    for group in ix['groups'][:4]:
        tags=sorted(group['tags'],key=lambda t:hashlib.sha256(t.encode()).digest())
        train.extend(tags[8:])
        held.extend(tags[:8])
    dev=ix['quick']
    assert len(train)==131 and len(held)==32 and len(set(train+held+dev))==167
    assert all(catalog[t]['name']!='dev' for t in train+held)
    if quick:train,held,dev=train[:1],held[:1],dev[:1]
    save(path/'split.json',dict(train=train,threshold=held,dev=dev))
    net,step,n=(load18 if which=='18' else load19)(ck,True,device)
    assert n==40000 and step==2033
    net.eval().requires_grad_(False)
    cache={}
    def sensor(module,inputs):
        cache['sensor']=inputs[0].detach()
    def spatial(module,inputs):
        cache['spatial']=inputs[0].detach()
    net.fusion.register_forward_pre_hook(sensor)
    net.surface.register_forward_pre_hook(spatial)
    probe=Probe()
    hist={k:torch.zeros(6,2,201,dtype=torch.long) for k in LAYERS}
    rows=[]
    phases=Counter()
    total=0
    def progress(phase,tag):
        save(web/'progress.json',dict(model=which,phase=phase,tag=tag,frames=total,counts=dict(phases),seconds=time.monotonic()-stamp))
    progress('fit',train[0])
    for phase,tags in (('fit',train),('calibrate',held),('evaluate',dev)):
        for tag in tags:
            entry=catalog[tag]
            clip=Stream(entry,0)
            state=None
            for a,b,(raw,_,_,_,labels) in clip.batches(n=10,learn=False):
                if (ROOT/'yield-request').exists():raise SystemExit(75)
                attach(entry,raw)
                cache.clear()
                with amp(device):
                    out=net(raw,state,auxiliary=True)
                state=out['state']
                if phase=='evaluate' and observer is not None:observer.collect(net,out,raw,labels,tag)
                source=[matrix.float().cpu() for matrix in (cache['sensor'],out['feature'],cache['spatial'])]
                for j,f in enumerate(raw[0]):
                    total+=1
                    if phase!='evaluate' and j<3:continue
                    z=[matrix[j] for matrix in source]
                    assert tuple(x.shape[1] for x in z)==WIDTH
                    t,m=targets(labels,j)
                    if m[0].any():phases[phase]+=1
                    if phase=='fit':probe.measure(z,t,m)
                    elif phase=='calibrate':add_histogram(hist,probe.read(z),t,m)
                    else:
                        pred=probe.read(z)
                        pred['native']=raw_output(out,j)
                        rows.append(dict(tag=tag,frame=f.frame,index=f.index,valid=bool(m[0].any()),
                                         counts=metrics(pred,t,m,cutoffs)))
                        folder=web/tag
                        folder.mkdir(exist_ok=True)
                        pic={k:make_picture(v,m,cutoffs[k]) for k,v in pred.items()}
                        pic['truth']=make_picture(t,m,.5)
                        save(folder/f'{f.index}.json',pic)
                del out
                progress(phase,tag)
                if phase!='evaluate' or quick:break
            del clip
        if phase=='fit':probe.fit()
        if phase=='calibrate':
            cutoffs=choose(hist)
            cutoffs['native']=torch.ones(6)*.5
            torch.save(dict(params={k:probe.params[k] for k in LAYERS[1:]},avg=probe.avg,thresholds=cutoffs),path/'readout.pt')
        print(phase,phases,total,round(time.monotonic()-stamp,1),flush=True)
    if not quick:
        assert len(rows)==904 and phases['evaluate']==900
        official=read(ref/'web'/('floor-4.json' if which=='18' else 'group-004-frames.json'))
        assert all((r['frame'],r['index'],r['tag'])==(q['frame'],q['index'],q['tag']) for r,q in zip(rows,official,strict=True))
        bad={x['frame'] for x in read(WEB/'audit.json')['cases']}
        for r,q in zip(rows,official):
            r.update(half=q['stats'].get('half',0),matches=q['stats'].get('matches',0),lanes=q['stats'].get('lanes',0))
        selected=[r for r in rows if r['tag']==TAG and r['frame'] in bad]
        assert len(selected)==34
        save(web/'frames.json',rows)
        save(web/'complete.json',dict(model=which,device=device,step=step,checksum=hashlib.sha256(ck.read_bytes()).hexdigest(),counts=dict(phases),
            thresholds={k:v.tolist() for k,v in cutoffs.items()},overall=summarize(rows),loss34=summarize(selected),
            clips={k:summarize([r for r in rows if r['tag']==k]) for k in dev},seconds=time.monotonic()-stamp))
    progress('done','')
    print('PASS',which,quick,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1],quick=True)
        run(sys.argv[1])
    except Exception:
        (WORK/'error.log').write_text(traceback.format_exc())
        raise
