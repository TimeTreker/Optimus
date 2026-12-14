"""Fit only scene heads and sensor fusion. All metrics use the exact training clips."""
import argparse
import time
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from prepare_fusion5k import (ROOT, VIEW, RIG, KINDS, LABELS, N, PIXEL, SOURCE, arr, base_scene,
                              read, weights, atomic_json, ImageSegmentationHead, digest)
from train_temporal_scene import scene_losses, SceneScores, decode
from traffic_vectors import MAX_OFFSET_M, SIZE, vector_record
from town15_element_targets import SHAPES, GEOMETRIES
from semantic_vectors import STYLES
from bev_policy import plane
from train_town15_image_segmentation import metrics as pixel_metrics
from rare_image_semantics import blend_rare_logits, refine_pixels, restrict_signals

MONITOR=np.arange(6,N,20)
ALL=np.arange(N)
CENTERS=torch.stack(plane(SIZE),-1).reshape(-1,2).numpy()
TRAIN_SHAPES={k:SHAPES[k] for k in KINDS}

def save(p,x):
    tmp=p.with_suffix('.tmp')
    torch.save(x,tmp)
    tmp.replace(p)

def wait_ready(n):
    while not (ROOT/'encoded.json').exists():
        if n<N and (ROOT/'encoding.json').exists() and read(ROOT/'encoding.json')['frames']>=n:return
        time.sleep(3)
    assert read(ROOT/'encoded.json')['frames']==N

def segmentation(path=PIXEL,legacy=False):
    state=weights(path)
    if not legacy:
        state.pop('rare_refinement',None)
        state['semantic_readout']='decoder'
    model=ImageSegmentationHead.from_checkpoint(state)
    model.decoder.crosswalk.requires_grad_(False)
    return model

def metric_vector(val):
    if 'miou' in val:
        return [val['miou'],val['per_class']['交通灯']['iou'],val['per_class']['道路标线']['iou']]
    return [val['vectors']['macro_f1'],val['graph']['successor_f1'],val['graph']['lane_recall'],
            val['painted_stop']['positive_recall'],val['adjacency']['f1'],val['space']['classes']['free']['iou'],
            val['occupied']['iou'],val['future_1s']['iou'],val['virtual_divider']['f1']]

def quality(val):
    vals=[x or 0 for x in metric_vector(val)]
    return float(np.dot(vals,[.4,.3,.3] if len(vals)==3 else [.36,.30,.07,.10,.05,.04,.04,.02,.02]))

def chunks(ids,size):
    for i in range(0,len(ids),size):
        yield ids[i:i+size]

def amp(device):
    return torch.autocast(device,dtype=torch.bfloat16)

class Frames:
    def __init__(self,device,pixel=False):
        self.device=device
        self.rows=read(ROOT/'samples.json')
        self.previous=np.asarray([s['previous'] for s in self.rows])
        self.arrays={k:arr(k) for k in (('rgb','seg_tex','seg_late','mask') if pixel else
                     ('rgb','dino','lidar',*LABELS))}
        assert len(self.rows)==N
    def take(self,name,ids):
        return torch.from_numpy(self.arrays[name][ids]).to(self.device)
    def image(self,idx):
        rgb=torch.from_numpy(self.arrays['rgb'][idx,0]).to(self.device).float()/255.
        return (rgb.contiguous(memory_format=torch.channels_last), self.take('seg_tex',idx).float(),
                self.take('seg_late',idx).float(),self.take('mask',idx).long())
    def batch(self,ids):
        return {k:self.take(k,ids) for k in LABELS}
    def fusion(self,model,ids,batch):
        # Share the graph of a timestamp when it occurs in more than one pair in this batch.
        pair=np.stack((self.previous[ids],ids),axis=1)
        times,back=np.unique(pair.ravel(),return_inverse=True)
        back=torch.from_numpy(back.reshape(pair.shape)).to(self.device)
        e=model.encoder
        rgb=self.take('rgb',times).flatten(0,1).contiguous(memory_format=torch.channels_last).float()/255.
        dino=self.take('dino',times).flatten(0,1).float()
        lidar=self.take('lidar',times).float()
        hints=e.camera_parameters(RIG).expand(len(times),-1,-1)
        with amp(self.device):
            top,detail,_=e.camera_lift(rgb,dino,lidar,4,True,hints)
            spatial=e.fuse(torch.cat((top,lidar),1))
            shared,fine=e.align_bev_history(spatial[back].float(),detail[back].float(),batch['motion'],
                                             use_odometry_prior=model.prior)
            return model.decode(shared,fine,batch['returns'].float())
    def references(self,idx):
        a=self.arrays
        n=int(a['lane_count'][idx])
        layout=torch.from_numpy(a['lane_geometry'][idx,:n].astype('float32'))
        flags=torch.from_numpy(a['lane_links'][idx,:,:n,:n].copy())
        graph={side:layout[:,i] for i,side in enumerate(('center','left','right'))}
        graph.update(known=flags[0],edges=flags[1],junction=torch.zeros(n,dtype=torch.bool))
        objects=[]
        for k,kind in enumerate(KINDS):
            for j,cell in enumerate(a['cells'][idx,k]):
                if cell<0: break
                coords=CENTERS[cell]+a['points'][idx,k,j,:SHAPES[kind]].astype('float32')*MAX_OFFSET_M
                obj=vector_record(kind,coords.tolist(),shape_type=GEOMETRIES[kind])
                style=a['styles'][idx,k,j]
                if style>=0 and kind!='stop_line':obj['style']=STYLES[style]
                objects.append(obj)
        return objects,graph

def add_matrix(conf,scores,mask):
    pred=scores.argmax(1)
    keys=torch.where(mask==255,289,mask*17+pred)
    conf+=torch.bincount(keys.flatten(),minlength=290)[:289]

def pixel_result(matrix,images):
    cm=matrix.reshape(17,17).cpu().numpy()
    m=pixel_metrics(cm,(0,0,0,0))
    m.pop('crosswalk')
    m.update(images=images)
    for i,row in enumerate(m['per_class'].values()):
        row.update(precision=float(cm[i,i]/max(1,row['predicted_pixels'])),
                   recall=float(cm[i,i]/max(1,row['target_pixels'])))
    return m

@torch.no_grad()
def evaluate_pixels(model,data,ids,size,legacy=None):
    model.eval()
    matrix=torch.zeros(289,device=data.device,dtype=torch.long)
    old=torch.zeros_like(matrix)
    for j,idx in enumerate(chunks(ids,size)):
        wait_ready(int(idx.max())+1)
        rgb,tex,late,mask=data.image(idx)
        with amp(data.device):
            logits,_=model.decode_features(rgb,tex,late)
            if legacy is not None:
                rs=refine_pixels(legacy.rare_pixels,rgb,legacy.signal_refiner)
                raw=blend_rare_logits(logits,restrict_signals(rs,rgb,legacy.signal_support_mode),legacy.rare_thresholds)
                add_matrix(old,raw,mask)
        add_matrix(matrix,logits,mask)
        if len(ids)==N and j%50==0: print('pixel evaluation',j*size,flush=True)
    ret=pixel_result(matrix,len(ids))
    if legacy is not None:return ret,pixel_result(old,len(ids))
    return ret

@torch.no_grad()
def evaluate_bev(model,data,cuts,ids,size):
    model.eval()
    scores=SceneScores(KINDS,cuts)
    for j,idx in enumerate(chunks(ids,size)):
        wait_ready(int(idx.max())+1)
        batch=data.batch(idx)
        out=data.fusion(model,idx,batch)
        scores.update(out,batch)
        elements,graphs=decode(model,out,cuts)
        batch.update(paint_cells=batch['cells'][:,1],paint_points=batch['points'][:,1,:,:2])
        scores.paint(elements,batch,cuts)
        refs,targets=zip(*(data.references(i) for i in idx))
        scores.vectors.update(elements,refs)
        for pred,truth in zip(graphs,targets):
            scores.graph.update(pred,truth)
        if len(ids)==N and j%40==0:print('BEV evaluation',j*size,flush=True)
    val=scores.summary()
    for name in ('intersection_successor_recall','junction_lane_recall'):
        val['graph'].pop(name,None)
    return val

def enable_fusion(model):
    e=model.encoder
    e.image.requires_grad_(False)
    e.camera_lift.requires_grad_(True)
    e.fuse.requires_grad_(True)
    e.history_match.requires_grad_(True)
    assert all(not w.requires_grad for w in e.image.parameters())
    assert all(w.requires_grad for w in e.camera_lift.parameters())

def groups(model,pixel):
    if pixel:return [dict(params=[p for p in model.decoder.parameters() if p.requires_grad],lr=6e-5)]
    e=model.encoder
    groups=[]
    for lr,modules in [(2.0e-5,(e.camera_lift,e.fuse)),(1.0e-5,(e.history_match,)),
                       (4e-5,(model.traffic.graph,model.traffic.vector)),(7e-5,(model.traffic.fusion,model.traffic.raster)),
                       (4e-5,(model.space,model.space_residual,model.fine,model.occupancy,model.forecast,model.virtual_divider))]:
        groups.append(dict(lr=lr,params=[p for m in modules for p in m.parameters() if p.requires_grad]))
    assert {id(p) for g in groups for p in g['params']}=={id(p) for p in model.parameters() if p.requires_grad}
    return groups

def pixel_step(model,data,ids):
    rgb,tex,late,y=data.image(ids)
    with amp(data.device): scores,_=model.decode_features(rgb,tex,late)
    scores=scores.float()
    w=scores.new_ones(17)
    w[[5,6,7,14]]=scores.new_tensor([1.8,5.,2.,2.2])
    ce=F.cross_entropy(scores,y,weight=w,ignore_index=255)
    p=scores.softmax(1)[:,[6,14]]*(y[:,None]!=255)
    target=(y[:,None]==y.new_tensor([6,14])[None,:,None,None])
    dice=1-(2*(p*target).sum((0,2,3))+1)/((p+target).sum((0,2,3))+1)
    return dict(semantic=ce,dice=.22*dice.mean())

def bev_step(model,data,ids):
    batch=data.batch(ids)
    out=data.fusion(model,ids,batch)
    terms=scene_losses(out,batch,KINDS,TRAIN_SHAPES,vector_head=model.traffic.vector)
    terms['graph']*=1.8
    return terms

def tracked(model,pixel):
    if pixel:return {'decoder':model.decoder.scene.weight}
    e=model.encoder
    m=e.camera_lift
    return dict(cross_camera=m.view_attention.in_proj_weight, camera_to_bev=m.attention.in_proj_weight,
                detail=m.high_res_detail.attention.in_proj_weight, lidar_query=m.lidar_query.weight,
                calibration=m.calibration_hint.encode[0].weight, spatial=e.fuse[0][0].weight,
                history=e.history_match.query.weight, vector=model.traffic.fusion[-1].weight,
                graph=model.traffic.graph.existence.weight)

def training_batches(epoch,size,pixel):
    rng=np.random.default_rng(510005+epoch)
    if pixel:yield from chunks(rng.permutation(N),size)
    else:
        # Small groups preserve history feature reuse, several different clips per gradient step.
        blocks=[block for clip in chunks(ALL,100) for block in chunks(clip,min(size,10))]
        rng.shuffle(blocks)
        yield from chunks(np.concatenate(blocks),size)

def checkpoint(model,epoch,pixel,cuts):
    state=weights(PIXEL if pixel else SOURCE)
    if pixel:
        state.pop('rare_refinement',None)
        state.update(semantic_readout='decoder',scene_epoch=epoch,scene_fit_routes=sorted({x['route'] for x in read(ROOT/'samples.json')}))
        state.pop('scene_validation_routes',None)
    else:
        state.update(epoch=epoch, thresholds=cuts,readout_gain=model.traffic.readout_gain,
                     split=dict(training=N,validation=0,mode='training-only'))
    state.update(model=model.state_dict(),fusion5k=dict(epoch=epoch,samples=N,manifest=digest(ROOT/'samples.json')))
    return state

def run(args):
    pixel=args.stage=='pixels'
    test=args.stage=='check'
    device=args.device
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(314156)
    torch.backends.mha.set_fastpath_enabled(False)
    slug='pixels' if pixel else 'fit'
    size=args.batch or ((24 if pixel else 20) if device=='cuda' else (12 if pixel else 10))
    wait_ready(size+8)
    data=Frames(device,pixel)
    if pixel:
        model=segmentation()
        cuts=None
    else:
        model,cuts=base_scene()
        enable_fusion(model)
    model.to(device,memory_format=torch.channels_last)
    if not pixel: model.encoder.image.eval()
    before={k:v.detach().clone() for k,v in tracked(model,pixel).items()}
    optimizer=torch.optim.AdamW(groups(model,pixel),weight_decay=1e-4)
    evaluate=lambda idx:(evaluate_pixels(model,data,idx,size) if pixel else evaluate_bev(model,data,cuts,idx,size))
    loss_fn=pixel_step if pixel else bev_step
    if test:
        ids=np.arange(3,3+size)
        model.eval()
        with torch.no_grad():
            batch=data.batch(ids[:2])
            out=data.fusion(model,ids[:2],batch)
            pairs=np.stack((data.previous[ids[:2]],ids[:2]),axis=1)
            model.encoder.image.cpu_bf16=device=='cpu'
            with amp(device):
                raw=model(data.take('rgb',pairs),data.take('lidar',pairs),batch['motion'],
                          batch['returns'].float(),calibration=model.encoder.camera_parameters(RIG))
            diff=(out['traffic']['topology'].float()-raw['traffic']['topology'].float()).abs().mean().item()
            print('raw/cache topology logit mean absolute difference',diff,flush=True)
            if diff>.25: raise ValueError('Frozen feature path mismatch')
        print('sample',metric_vector(evaluate(ids)),flush=True)
        start=time.monotonic()
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            value=sum(loss_fn(model,data,ids).values())
            value.backward()
            gradients={k:v.grad.abs().mean().item() for k,v in tracked(model,pixel).items()}
            assert all(math.isfinite(v) and v>0. for v in gradients.values()),gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optimizer.step()
            print(step,float(value.detach()),gradients,time.monotonic()-start,flush=True)
        atomic_json(ROOT/'check.json',dict(difference=diff,gradients=gradients))
        return
    folder=ROOT/slug
    folder.mkdir(exist_ok=True)
    if (folder/'report.json').exists():return
    resume=folder/'resume.pt'
    initial=folder/'initial.json'
    def progress(report):
        atomic_json(folder/'progress.json',report)
        atomic_json(VIEW/(slug+'.json'),report)
    if resume.exists():
        ck=weights(resume)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        report=ck['report']
        assert report['manifest']==digest(ROOT/'samples.json')
        torch.set_rng_state(ck['rng'])
        del ck
    else:
        if initial.exists():
            report=read(initial)
        else:
            report=dict(history=[],frames=N,manifest=digest(ROOT/'samples.json'),monitor=MONITOR.tolist(),
                        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        frozen_dino=True,stage=slug,epochs_limit=args.epochs)
            if pixel:
                legacy=segmentation(legacy=True).eval().to(device,memory_format=torch.channels_last)
                report['initial'],report['legacy']=evaluate_pixels(model,data,ALL,size,legacy)
                del legacy
            else:
                report['initial']=evaluate(ALL)
            report['initial_monitor']=evaluate(MONITOR)
            report['best_score']=quality(report['initial_monitor'])
            report['best_epoch']=0
            save(folder/'best.pt',checkpoint(model,0,pixel,cuts))
            atomic_json(initial,report)
            print('baseline',metric_vector(report['initial']),flush=True)
        progress(report)
    wait_ready(N)
    for epoch in range(len(report['history'])+1,args.epochs+1):
        if epoch-1-report['best_epoch']>=args.patience:break
        started=time.monotonic()
        model.train()
        if not pixel:
            model.encoder.image.eval()
            # Keep graph assignment deterministic on this deliberately small set.
            model.traffic.graph.decoder.eval()
        sums={}
        seen=np.zeros(N,dtype=np.uint8)
        for step,ids in enumerate(training_batches(epoch,size,pixel)):
            seen[ids]+=1
            factor=.12+.88*.5*(1.+math.cos(math.pi*(epoch-1+seen.sum()/N)/args.epochs))
            for group in optimizer.param_groups:
                group['lr']=group.setdefault('base_lr',group['lr'])*factor
            optimizer.zero_grad(set_to_none=True)
            terms=loss_fn(model,data,ids)
            loss=sum(terms.values())
            loss.backward()
            if step==0:
                grads={k:v.grad.abs().mean().item() for k,v in tracked(model,pixel).items()}
                assert all(math.isfinite(v) for v in grads.values())
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optimizer.step()
            for name,val in terms.items():sums[name]=sums.get(name,0.)+float(val.detach())*len(ids)
            if step%25==0:
                stat=dict(epoch=epoch,seen=int(seen.sum()),loss=float(loss.detach()),seconds=round(time.monotonic()-started,2))
                atomic_json(folder/'batch.json',stat)
                atomic_json(VIEW/(slug+'-batch.json'),stat)
                print(stat,flush=True)
        assert np.all(seen==1)
        val=evaluate(MONITOR)
        changes={k:(v.detach()-before[k]).abs().mean().item() for k,v in tracked(model,pixel).items()}
        assert all(np.isfinite(v) and v>0 for v in changes.values()),changes
        score=quality(val)
        report['history'].append(dict(epoch=epoch,loss={k:v/N for k,v in sums.items()},monitor=val,
                                      score=score,device=device,frames=N,change=changes,gradient=grads,
                                      seconds=round(time.monotonic()-started,2)))
        if score>report['best_score']:
            report.update(best_score=score,best_epoch=epoch)
            save(folder/'best.pt',checkpoint(model,epoch,pixel,cuts))
        save(resume,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),report=report,rng=torch.get_rng_state()))
        progress(report)
        print('epoch',epoch,'loss',sum(sums.values())/N,'train monitor',metric_vector(val),'best',report['best_epoch'],flush=True)
        if (folder/'yield-after-epoch').exists():
            print('pause requested; completed epoch saved',flush=True)
            return
    chosen=weights(folder/'best.pt')
    model.load_state_dict(chosen['model'])
    assert chosen['fusion5k']['epoch']==report['best_epoch']
    report.update(final=evaluate(ALL),complete=True)
    print('final',report['best_epoch'],metric_vector(report['final']),flush=True)
    atomic_json(folder/'report.json',report)
    progress(report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fit','pixels','check'])
    parser.add_argument('device',choices=['cpu','cuda'])
    parser.add_argument('--batch',type=int)
    parser.add_argument('--epochs',type=int,default=18)
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--patience',type=int,default=6)
    run(parser.parse_args())
