"""Make a portable viewer of matched predictions, including the pre-fix segmentation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from export_scene_samples import raster,image_uri,CameraOverlay,vectors
from export_town15_training_camera_viewer import lanes
from image_semantics import COLORS
from train_bev_vectors import metrics
from train_town15_full_fit import summarize_classes
from train_fusion5k import (ROOT,VIEW,N,PIXEL,SOURCE,RIG,KINDS,Frames,base_scene,segmentation,decode,
                            chunks,amp,weights,read,atomic_json,tracked,digest,MONITOR)

COLORS_MASK=(*COLORS,*([(218,223,226)]*(256-len(COLORS))))
BASE=[[243,246,247],[184,225,205],[249,163,77],[190,200,213]]

def select(data,masks):
    # One systematic frame and one annotation-rich example per sequence, no predictions used.
    ix=[]
    for i in range(0,N,100):
        labels=data.arrays['cells'][i:i+100,:,0]>=0
        visible=(masks[i:i+100]==6).sum((1,2))
        weight=labels[:,[0,1,2,6,7]].sum(1)+.6*np.minimum(1,visible/150)+.1*labels.sum(1)
        weight[:5]=-1
        weight[45:56]=-1
        ix.extend([i+int(weight.argmax()),i+50])
    assert len(set(ix))==100
    return np.array(ix)

def layer(items,graph,overlay,reference=False):
    if reference:
        graph={k:(t.numpy().round(3).tolist() if t.is_floating_point() else t.tolist())
               for k,t in graph.items()}
    return dict(camera=vectors(items,overlay),bev=vectors(items),
                lanes=lanes(graph,reference))

def write_page(payload):
    template=Path('fusion5k.html').read_text()
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    target=VIEW/'index.html'
    assert '/*DATA*/null' in template
    target.with_suffix('.partial').write_text(template.replace('/*DATA*/null',data))
    target.with_suffix('.partial').replace(target)

def stage_report(name):
    f=ROOT/name/'progress.json'
    if f.exists():return read(f)
    return None

@torch.inference_mode()
def threshold_probe(data,model,cuts):
    # Descriptive only. Do not write tuned thresholds back to the model or the replay.
    kinds=[k for k in KINDS if k!='stop_line']
    grid=sorted(set([.02,.05]+[x/20 for x in range(2,20)]+[float(cuts[k]) for k in kinds]))
    assert grid[0]>0
    pred,ref=[],[]
    for ids in chunks(MONITOR,20):
        out=data.fusion(model,ids,data.batch(ids))['traffic']['vectors']
        raw={k:out[k].float() for k in kinds}
        pred.extend(model.traffic.vector.decode(raw,dict.fromkeys(kinds,grid[0])))
        ref.extend(data.references(i)[0] for i in ids)
    fixed,_=metrics(pred,ref,cuts,kinds=kinds,match_m=.5)
    loose,_=metrics(pred,ref,cuts,kinds=kinds,match_m=1.)
    tuned,diagnostic_cuts=metrics(pred,ref,kinds=kinds,score_cuts=grid,match_m=.5)
    return dict(frames=len(MONITOR),fixed=summarize_classes(fixed),loose=summarize_classes(loose),
                tuned=summarize_classes(tuned),cuts=cuts,diagnostic_cuts=diagnostic_cuts)

@torch.inference_mode()
def verify(data,pix,index,preview):
    result={}
    for key,source in [('fit',SOURCE),('pixels',PIXEL)]:
        pixel=key=='pixels'
        path=ROOT/key/'best.pt'
        saved=weights(path)
        assert saved['fusion5k']['manifest']==digest(ROOT/'samples.json')
        assert saved['fusion5k']['epoch']>0
        if pixel:
            assert saved['semantic_readout']=='decoder' and 'rare_refinement' not in saved
            model=segmentation(path)
        else:
            model,cuts=base_scene(path)
        model.eval().to(memory_format=torch.channels_last)
        start=weights(source)['model']
        prefix='encoder.' if pixel else 'encoder.image.'
        frozen=[k for k in start if k.startswith(prefix)]
        assert frozen and all(torch.equal(saved['model'][k], start[k]) for k in frozen)
        names={id(p):name for name,p in model.named_parameters()}
        diffs={k:(p-start[names[id(p)]]).abs().mean().item() for k,p in tracked(model,pixel).items()}
        assert all(np.isfinite(v) and v>0 for v in diffs.values())
        checks=dict(frozen_identical_tensors=len(frozen),changed_mean_abs=diffs,sha256=digest(path))
        ids=index[[1,25,51,87]]
        if pixel:
            model.encoder.cpu_bf16=True
            rgb,tex,late,_=pix.image(ids)
            with amp('cpu'):
                cached,_=model.decode_features(rgb,tex,late)
                raw,_=model(rgb)
            agreement=(raw.argmax(1)==cached.argmax(1)).float().mean().item()
            assert agreement>.98, agreement
            checks.update(raw_vs_cached_pixel_agreement=agreement)
        else:
            model.encoder.image.cpu_bf16=True
            batch=data.batch(ids)
            pairs=np.stack((data.previous[ids],ids),axis=1)
            cached=data.fusion(model,ids,batch)
            with amp('cpu'):
                raw=model(data.take('rgb',pairs),data.take('lidar',pairs),batch['motion'],
                          batch['returns'].float(),calibration=model.encoder.camera_parameters(RIG))
            a,b=[o['traffic']['topology'].float() for o in (raw,cached)]
            difference=(a.sigmoid()-b.sigmoid()).abs().mean().item()
            assert difference<.025,difference
            checks.update(raw_vs_cached_topology_probability_mae=difference)
            checks['probe']=threshold_probe(data,model,cuts)
        checks.update(checked_ids=ids.tolist(),epoch=saved['fusion5k']['epoch'])
        result[key]=checks
        del saved,model,start
    atomic_json(ROOT/('preview-verification.json' if preview else 'verification.json'),result)
    return result

@torch.inference_mode()
def export(args):
    torch.set_num_threads(16)
    torch.backends.mha.set_fastpath_enabled(False)
    stat={stage:stage_report(stage) for stage in ('pixels','fit')}
    ready=(ROOT/'encoded.json').exists()
    for name in stat:
        if not args.preview:assert stat[name] and stat[name].get('complete')
    report=dict(info=read(ROOT/'info.json'),sensors=read(ROOT/'sensors.json'),stages=stat,
                kinds=KINDS,colors=COLORS,frames=[],preview=args.preview,
                snapshot={name:(r or {}).get('best_epoch') for name,r in stat.items()})
    if args.shell:
        write_page(report)
        return
    data=Frames('cpu')
    pix=Frames('cpu',True)
    index=select(data,pix.arrays['mask'])
    if not args.preview or args.audit:
        report['verification']=verify(data,pix,index,args.preview)
    if not args.preview and (ROOT/'continuity.json').exists():
        sequence=read(ROOT/'continuity.json')
        assert sequence['checkpoint_sha256']==report['verification']['fit']['sha256']
        assert sequence['epoch']==stat['fit']['best_epoch']
        for name,num in sequence['matches'].items():
            assert num==stat['fit']['final']['vectors']['classes'][name]['matched']
        report['sequence']=sequence
    if not ready:
        index=index[index<read(ROOT/'encoding.json')['frames']]
    for j in index:
        row=data.rows[j]
        folder=Path(row['folder'])
        overlay=CameraOverlay.from_recording(row,RIG,folder)
        items,graph=data.references(j)
        report['frames'].append(dict(idx=int(j),route=row['route'],frame=row['frame'],weather=row['weather'],
            sample='固定中间帧' if j%100==50 else '标注丰富帧', photo=image_uri((folder/row['files']['front']).read_bytes(),'jpeg'),
            truth=layer(items,graph,overlay,True),mask=raster(pix.arrays['mask'][j],COLORS_MASK,bird=False),
            space=raster(data.arrays['state'][j],BASE)))
    torch.set_num_threads(10)
    for stage in ('old','fixed','new'):
        if stage=='new' and not all((s or {}).get('best_epoch') for s in stat.values()):continue
        path=ROOT/'pixels/best.pt' if stage=='new' else PIXEL
        model=segmentation(path,legacy=stage=='old').to(memory_format=torch.channels_last).eval()
        if stage=='new':
            assert weights(path)['scene_epoch']==stat['pixels']['best_epoch']
            assert model.rare_pixels is None
        for n,ids in enumerate(chunks(index,8)):
            rgb,tex,late,_=pix.image(ids)
            with amp('cpu'):scores,_=model.decode_features(rgb,tex,late)
            for k,pred in enumerate(scores.argmax(1).numpy()):
                frame=report['frames'][n*8+k]
                frame['mask_'+stage]=raster(pred,COLORS,bird=False)
                truth=pix.arrays['mask'][ids[k]]
                errors={}
                for cls in (6,14):
                    positive=truth==cls
                    called=(pred==cls)&(truth!=255)
                    hits=int((positive&called).sum())
                    errors[cls]=[hits,int(positive.sum())-hits,int(called.sum())-hits]
                frame['counts_'+stage]=errors
        del model
    torch.set_num_threads(16)
    for stage in ('old','new'):
        if stage=='new' and not all((s or {}).get('best_epoch') for s in stat.values()):continue
        path=ROOT/'fit/best.pt' if stage=='new' else SOURCE
        model,cuts=base_scene(path)
        model.to(memory_format=torch.channels_last).eval()
        if stage=='new':assert weights(path)['epoch']==stat['fit']['best_epoch']
        for n,ids in enumerate(chunks(index,8)):
            batch=data.batch(ids)
            out=data.fusion(model,ids,batch)
            objects,graphs=decode(model,out,cuts)
            for k,j in enumerate(ids):
                row=data.rows[j]
                overlay=CameraOverlay.from_recording(row,RIG,Path(row['folder']))
                frame=report['frames'][n*8+k]
                record=layer(objects[k],graphs[k],overlay)
                record.update(space=raster(out['space'][k].argmax(0).numpy(),BASE),
                    occupancy=raster(out['occupancy'][k].argmax(0).numpy(),BASE),
                    forecast=raster((out['future_1s'][k]>0).long().numpy(),[BASE[0],BASE[2]]),
                    topology=raster((out['traffic']['topology'][k,0].sigmoid()>=.35).long().numpy(),[BASE[0],BASE[1]]),
                    virtual=raster((out['virtual_divider'][k]>0).long().numpy(),[BASE[0],[142,85,206]]))
                frame[stage]=record
        del model
        print(stage,len(index),flush=True)
    assert len(index)>0
    write_page(report)
    marker=dict(frames=len(index),preview=args.preview,stages={key:(v or {}).get('best_epoch') for key,v in stat.items()})
    atomic_json(VIEW/'version.json',marker)
    print(marker,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage')
    p.add_argument('device',choices=['cpu'])
    p.add_argument('--preview',action='store_true')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--shell',action='store_true')
    export(p.parse_args())
