"""Compare the old and refined Town15 masks on reserved junctions and the six frozen sites."""

import argparse
from base64 import b64encode
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator,PercentFormatter
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset

from audit_town15_element_collection import read_frozen_test
from bev_policy import CAMERAS
from export_town15_image_segmentation import typography
from image_semantics import ImageSegmentationHead
from rare_image_semantics import (RARE_CLASS_IDS, RARE_NAMES, SIGNAL_SUPPORT_MODES, RarePixelRefiner,
                                  blend_rare_logits, refine_pixels, restrict_signals, signal_support)
from town15_fit_cache import atomic_json
from town15_viewer_bundle import write_viewer
from train_town15_rare_pixels import Patches,image_tensor,statistics,unpack


DISPLAY_COLORS=np.array([[255,87,92],[39,252,146]],dtype=np.float32)


class ComparisonFrames(Dataset):
    def __init__(self,rows,root,*,annotated):
        self.rows,self.root,self.annotated=rows,root,annotated

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        row=self.rows[i]
        image=cv2.imread(row['rgb'],cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(row['rgb'])
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()
        if self.annotated:
            target=cv2.imread(str(self.root/row['mask']),cv2.IMREAD_GRAYSCALE)
            if target is None:
                raise FileNotFoundError(row['mask'])
        else:
            target=np.zeros(image.shape[:2],dtype=np.uint8)
        return rgb,target


def heldout_samples(source,lock):
    read_frozen_test(source,lock)
    records=[]
    for site in sorted(lock['sites']):
        folder=source/site
        samples=[json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        for quantile in (.25,.50,.75):
            row=samples[min(len(samples)-1,int(len(samples)*quantile))]
            for camera in CAMERAS:
                records.append({'rgb':str(folder/row['files'][camera]),'route':site,
                                'frame':row['frame'],'camera':camera,'panel':quantile==.5 and camera=='front'})
    return records


def reference_pixels(packed):
    return (packed&3)==2,(packed>>2)==2


def overlay(image, selections):
    display=image.copy()
    for color,selection in zip(DISPLAY_COLORS,selections,strict=True):
        display[selection]=(.37*image[selection]+.63*color).round().astype(np.uint8)
    return display


def show_class_mask(shape, selections):
    display=np.full((*shape,3),235,dtype=np.uint8)
    for color,selection in zip(DISPLAY_COLORS,selections,strict=True):
        display[selection]=color.astype(np.uint8)
    return display


@torch.inference_mode()
def calibrate_signals(refiners,source,args):
    dataset=ComparisonFrames(source,args.pack,annotated=True)
    loader=DataLoader(dataset,batch_size=args.batch_size,num_workers=4,persistent_workers=True)
    cuts=(.24,.35,.45,.50,.60,.70,.77,.84,.90,.92,.94,.96,.97,.98,.99,.995,.998,.999,.9995,.9998)
    boundaries=torch.tensor(cuts,device=args.device).logit()
    hist=torch.zeros((len(refiners),len(SIGNAL_SUPPORT_MODES),2,len(cuts)+1),dtype=torch.long,device=args.device)
    processed=0
    for image,packed in loader:
        rgb=image_tensor(image,args.device)
        labels=(packed.to(args.device)&3).flatten()
        masks=[None]+[signal_support(rgb,mode) for mode in SIGNAL_SUPPORT_MODES[1:]]
        with torch.autocast(args.device,dtype=torch.bfloat16):
            values=[refiner(rgb)[:,0].float() for refiner in refiners.values()]
        for index,logits in enumerate(values):
            bins=torch.bucketize(logits.contiguous(),boundaries,right=True)
            for shape,mask in enumerate(masks):
                selected=(bins if mask is None else bins.masked_fill(~mask,0)).flatten()
                hist[index,shape,0]+=torch.bincount(selected[labels==1],minlength=len(cuts)+1)
                hist[index,shape,1]+=torch.bincount(selected[labels==2],minlength=len(cuts)+1)
        processed+=len(image)
        if processed//500>(processed-len(image))//500:
            print(json.dumps({'calibrated_validation_views':processed,'total':len(dataset)}),flush=True)
    candidates={}
    for refiner,histograms in zip(refiners,hist.cpu().numpy(),strict=True):
        for mode,(negatives,positives) in zip(SIGNAL_SUPPORT_MODES,histograms,strict=True):
            rows=[]
            for index,cut in enumerate(cuts,1):
                fp,tp=negatives[index:].sum(),positives[index:].sum()
                rows.append({'cut':cut,**statistics((tp,fp,positives.sum()-tp,negatives.sum()-fp))})
            candidates[f'{refiner}/{mode}']=max(rows,key=lambda row:(row['f1'],row['precision']))
    chosen=max(candidates,key=lambda key:(candidates[key]['f1'],candidates[key]['precision']))
    print(json.dumps({'selected_signal':chosen,'calibration':candidates}),flush=True)
    return chosen,candidates


@torch.inference_mode()
def predict(base,refiner,signal_refiner,thresholds,signal_mode,source,args,keep,*,annotated):
    dataset=ComparisonFrames(source,args.pack,annotated=annotated)
    loader=DataLoader(dataset,batch_size=args.batch_size,num_workers=4,persistent_workers=True)
    tally=np.zeros((2,2,4),dtype=np.int64)
    position=0
    samples=[]
    for image,packed in loader:
        rgb=image_tensor(image,args.device)
        with torch.autocast(args.device,dtype=torch.bfloat16):
            logits,_=base(rgb)
            refined=refine_pixels(refiner,rgb,signal_refiner)
        corrected=blend_rare_logits(logits,restrict_signals(refined,rgb,signal_mode),thresholds)
        predictions=[value.argmax(1).cpu().numpy() for value in (logits,corrected)]
        raw=packed.numpy()
        for index in range(len(image)):
            picked=[[values[index]==class_id for class_id in RARE_CLASS_IDS] for values in predictions]
            if annotated:
                labels=(raw[index]&3,raw[index]>>2)
                for side in range(2):
                    for k in range(2):
                        mask=picked[side][k]
                        fg,bg=labels[k]==2,labels[k]==1
                        tally[side,k]+=(int(np.count_nonzero(mask&fg)),int(np.count_nonzero(mask&bg)),
                                       int(np.count_nonzero(~mask&fg)),int(np.count_nonzero(~mask&bg)))
            if position+index not in keep:
                continue
            row=source[position+index]
            rgb_image=image[index].numpy().transpose(1,2,0)
            record={**{key:row[key] for key in ('route','frame','camera')}, 'rgb':rgb_image,
                    'before':overlay(rgb_image,picked[0]),'after':overlay(rgb_image,picked[1]),
                    'before_mask':show_class_mask(rgb_image.shape[:2],picked[0]),
                    'after_mask':show_class_mask(rgb_image.shape[:2],picked[1])}
            if annotated:
                record['reference']=overlay(rgb_image,reference_pixels(raw[index]))
                light=np.argwhere((raw[index]&3)==2)
                if len(light)>=20:
                    y,x=np.median(light,axis=0)
                    record['zoom']=(max(0,int(x)-75),max(0,int(y)-49),min(480,int(x)+75),min(270,int(y)+49))
            samples.append(record)
        position+=len(image)
        if position//500>(position-len(image))//500:
            print(json.dumps({'evaluated_views':position,'total':len(source)}),flush=True)
    return {side:{name:statistics(tally[i,j]) for j,name in enumerate(RARE_NAMES)}
            for i,side in enumerate(('before','after'))},samples


@torch.inference_mode()
def measure_training(refiner,signal_refiner,thresholds,manifest,args):
    patches=Patches(args.pack/'training.bin',(manifest['usage']['training_patches'],*manifest['patch_shape']))
    loader=DataLoader(patches,batch_size=96,num_workers=4)
    totals=torch.zeros((2,4),dtype=torch.long,device=args.device)
    cut=torch.as_tensor(thresholds,device=args.device).logit().view(1,2,1,1)
    processed=0
    for image,packed in loader:
        labels=unpack(packed.to(args.device,non_blocking=True))
        with torch.autocast(args.device,dtype=torch.bfloat16):
            scores=refine_pixels(refiner,image_tensor(image,args.device),signal_refiner)
        predicted=scores.float()>=cut
        fg,bg=labels==2,labels==1
        dims=(0,2,3)
        totals+=torch.stack(((predicted&fg).sum(dims),(predicted&bg).sum(dims),
                             (~predicted&fg).sum(dims),(~predicted&bg).sum(dims)),dim=1)
        processed+=len(image)
        if processed//10000>(processed-len(image))//10000:
            print(json.dumps({'assessed_training_patches':processed,'total':len(patches)}),flush=True)
    return {name:statistics(values) for name,values in zip(RARE_NAMES,totals.cpu().tolist(),strict=True)}


def validation_samples(rows,plan):
    locations={(row['route'],row['frame']):np.asarray(row['pose']['xyz_m'])[:2] for row in plan['validation']}
    sorted_signal=sorted(range(len(rows)),key=lambda i:rows[i]['positive'][0],reverse=True)
    chosen=[]
    seen=set()
    for index in sorted_signal:
        row=rows[index]
        pose=locations[row['route'],row['frame']]
        if row['positive'][0]<20 or any(np.linalg.norm(pose-other)<23 for other in seen_poses(chosen,rows,locations)):
            continue
        chosen.append(index)
        seen.add(index)
        if len(chosen)==4:
            break
    sorted_lane=sorted(range(len(rows)),key=lambda i:rows[i]['positive'][1],reverse=True)
    for index in sorted_lane:
        row=rows[index]
        pose=locations[row['route'],row['frame']]
        if index in seen or row['camera']!='front' or any(np.linalg.norm(pose-other)<18 for other in seen_poses(chosen,rows,locations)):
            continue
        chosen.append(index)
        if len(chosen)>=8:
            break
    return chosen


def seen_poses(indices,rows,locations):
    return [locations[rows[i]['route'],rows[i]['frame']] for i in indices]


def curves(history,output,signal_training):
    has_specialist=bool(signal_training)
    fig=plt.figure(figsize=(12.4,10.6 if has_specialist else 7.7))
    grid=fig.add_gridspec(3 if has_specialist else 2,2,
                          top=.83 if has_specialist else .79,bottom=.08,left=.09,right=.966,wspace=.25,hspace=.68)
    axes=[fig.add_subplot(grid[row,column]) for row in range(2) for column in range(2)]
    frames=history['data']['training_frames']
    chosen=history['selected']['epoch']
    fig.text(.09,.946,'Town15 交通灯与道路标线训练',size=23,weight='bold')
    fig.text(.09,.890,f'{frames:,} 个独立训练帧 · {history["data"]["training_camera_views"]:,} 张相机图 · 第 {chosen} 轮入选',
             size=11.5,color='#50677b')
    x=[row['epoch'] for row in history['history']]
    graphics=[
        ('训练与验证损失','损失',False,[('训练',lambda r:r['training']['loss']),('验证',lambda r:r['validation']['loss'])]),
        ('两类已标注像素准确率','训练准确率',True,[(name,lambda r,k=name:r['training']['classes'][k]['accuracy']) for name in RARE_NAMES]),
        ('训练稀有类别重叠率','训练 IoU',True,[(name,lambda r,k=name:r['training']['classes'][k]['iou']) for name in RARE_NAMES]),
        ('独立路口的像素重叠率','验证 IoU',True,[(name,lambda r,k=name:r['validation']['classes'][k]['iou']) for name in RARE_NAMES]),
    ]
    for ax,(title,label,fraction,traces) in zip(axes,graphics,strict=True):
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4edf4')
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=26)
        ax.set_ylabel(label)
        ax.set_xlabel('训练轮次')
        ax.axvline(chosen,color='#849aaa',linestyle='--',linewidth=1.1)
        if label=='训练准确率':
            ax.axhline(.95,color='#849aaa',linestyle=':',linewidth=1.1)
        for index,(caption,sample) in enumerate(traces):
            values=[sample(row) for row in history['history']]
            color=('#1c786a','#a84f22')[index]
            ax.plot(x,values,color=color,marker=('o','s')[index],linestyle=('-','--')[index],linewidth=1.9,
                    markersize=4,label=caption)
            ax.scatter(chosen,values[chosen-1],s=56,color=color,edgecolor='white',zorder=5)
        if fraction:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(8,integer=True))
        ax.legend(loc='lower left',bbox_to_anchor=(0,1.008),ncol=2,frameon=False,borderaxespad=0.)
    if has_specialist:
        ax=fig.add_subplot(grid[2,:])
        ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4edf4')
        count=next(iter(signal_training.values()))['hard_negative_patches']
        ax.set_title(f'灯头补训损失 · {count:,} 个易误报图块',loc='left',fontsize=12,weight='bold',pad=12)
        ax.set_ylabel('损失')
        ax.set_xlabel('灯头补训轮次')
        for style,summary in zip(('#a84f22','#1c786a'),signal_training.values()):
            rounds=summary['history']
            ax.plot([row['signal_specialist_epoch'] for row in rounds],[row['training_loss'] for row in rounds],
                    color=style,marker='o',linewidth=1.9,markersize=4,label=f'从第 {summary["init_epoch"]} 轮开始')
        ax.legend(loc='upper right',frameon=False)
        ax.xaxis.set_major_locator(MaxNLocator(8,integer=True))
    fig.savefig(output,dpi=170)
    plt.close(fig)


def montage(entries,output):
    multiple='reference' in entries[0]
    panels=[('相机原图','rgb')]
    if multiple:
        panels.append(('离线核对标签','reference'))
    panels.extend((('修改前','before'),('重训后','after')))
    n=len(entries)
    fig,axes=plt.subplots(n,len(panels),figsize=(13.1,2.25*n+1.1),squeeze=False)
    fig.subplots_adjust(top=.88,bottom=.018,left=.092,right=.983,wspace=.035,hspace=.16)
    caption='独立验证路口 · 交通灯与标线' if multiple else 'Town15 六个冻结留出点 · 预测对照'
    fig.text(.092,.965,caption,size=23,weight='bold')
    fig.text(.092,.926,'红色表示交通灯灯头，绿色表示车道标线',size=11,color='#50677b')
    for i,row in enumerate(entries):
        box=axes[i,0].get_position()
        name=Path(row['route']).name
        if multiple:
            name=name.split('-')[-1][:8]
        fig.text(.012,box.y0+.57*box.height,name,size=9,weight='bold')
        fig.text(.012,box.y0+.30*box.height,str(row['frame']),size=8,color='#50677b')
        for j,(caption,key) in enumerate(panels):
            ax=axes[i,j]
            if multiple and 'zoom' in row:
                x1,y1,x2,y2=row['zoom']
                ax.imshow(row[key][y1:y2,x1:x2])
            else:
                ax.imshow(row[key])
            ax.axis('off')
            if i==0:
                ax.set_title(caption,loc='left',fontsize=11)
    fig.savefig(output,dpi=156)
    plt.close(fig)


def jpg(image):
    okay,encoded=cv2.imencode('.jpg',cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,86])
    if not okay:
        raise ValueError('RGB encoding failed')
    return 'data:image/jpeg;base64,'+b64encode(encoded).decode('ascii')


def interactive(heldout,validation,training,output,epoch,scores,chart,selection=None):
    data=[]
    for split,items in (('训练录像样例',training),('独立验证路口',validation),('冻结留出点',heldout)):
        for record in items:
            info={key:record[key] for key in ('route','frame','camera')}
            info['split']=split
            if 'zoom' in record:
                info['zoom']=record['zoom']
            for key in ('rgb','before','after','reference','before_mask','after_mask'):
                if key in record:
                    info[key]=jpg(record[key])
            data.append(info)
    write_viewer(output,{'epoch':epoch,'frames':data,'scores':scores,'curves':chart,'selection':selection})


def main(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    original=torch.load(args.base,map_location='cpu',weights_only=True)
    rare=torch.load(args.refiner,map_location='cpu',weights_only=True)
    labels=json.loads((args.pack/'manifest.json').read_text())
    report=json.loads(args.history.read_text())
    plan=json.loads(args.plan.read_text())
    lock=json.loads(args.lock.read_text())
    if (original['map_sha256']!=lock['map_sha256'] or rare['map_sha256']!=lock['map_sha256']
            or sorted(lock['sites'])!=sorted(labels['frozen_sites_verified'])
            or report['selected']['epoch']!=rare['epoch']):
        raise ValueError('Checkpoints, training labels, and original heldout sites disagree')
    base=ImageSegmentationHead.from_checkpoint(original).eval().to(args.device)
    base.encoder.cpu_bf16=args.device=='cpu'
    def build_refiner(weights):
        model=RarePixelRefiner().eval().to(args.device,memory_format=torch.channels_last)
        model.load_state_dict(weights)
        return model

    refiner=build_refiner(rare['weights'])
    refiners={'joint':refiner}
    root=args.refiner.parent.parent
    specialists={}
    signal_training={}
    branches={'hard_negative':root/'signal-fit'/'specialist.pt',
              'hard_negative_refit':root/'signal-refit'/'specialist.pt'}
    if args.specialist is not None:
        branches={'hard_negative':args.specialist}
    for name,path in branches.items():
        if not path.is_file():
            continue
        specialist=torch.load(path,map_location='cpu',weights_only=True)
        if specialist['map_sha256']!=lock['map_sha256']:
            raise ValueError('The traffic-light fine-tuning checkpoint belongs to another map')
        specialists[name]=specialist
        refiners[name]=build_refiner(specialist['weights'])
        specialist_report=path.with_name('report.json')
        if specialist_report.is_file():
            signal_training[name]=json.loads(specialist_report.read_text())
    args.output.mkdir(exist_ok=False)
    valid=labels['validation']
    if args.reuse_signal_calibration is None:
        chosen,calibration=calibrate_signals(refiners,valid,args)
    else:
        previous=json.loads(args.reuse_signal_calibration.read_text())
        if (previous['epoch']!=rare['epoch'] or previous['training_frames']!=rare['frames']
                or previous['validation_views']!=len(valid) or previous['frozen_sites']!=sorted(lock['sites'])):
            raise ValueError('The previous signal calibration must refer to the same evaluation')
        prior=previous['signal_calibration']
        chosen,calibration=prior['chosen'],prior['candidates']
    signal_branch,signal_mode=chosen.split('/')
    signal_refiner=refiners[signal_branch] if signal_branch!='joint' else None
    if signal_refiner is not None:
        rare['signal_weights']=specialists[signal_branch]['weights']
        rare['signal_init_epoch']=specialists[signal_branch]['init_epoch']
    rare['signal_support_mode']=signal_mode
    lane_cut=rare['thresholds'][1] if args.lane_cut is None else args.lane_cut
    rare['thresholds']=(calibration[chosen]['cut'],lane_cut)
    torch.save({**original,'rare_refinement':rare},args.output/'image-segmentation.pt')
    picked=validation_samples(valid,plan)
    scores,rows=predict(base,refiner,signal_refiner,rare['thresholds'],signal_mode,valid,args,set(picked),annotated=True)
    fit_scores=measure_training(refiner,signal_refiner,rare['thresholds'],labels,args)
    known=heldout_samples(args.heldout,lock)
    _,samples=predict(base,refiner,signal_refiner,rare['thresholds'],signal_mode,known,args,set(range(len(known))),annotated=False)
    training_file=args.pack/'training-examples.json'
    training=[]
    if training_file.is_file():
        fit_keys={(row['route'],row['frame']) for row in plan['fit']}
        training_source=json.loads(training_file.read_text())
        if any((row['route'],row['frame']) not in fit_keys for row in training_source):
            raise ValueError('Training viewer examples must come from the actual fitted routes')
        _,training=predict(base,refiner,signal_refiner,rare['thresholds'],signal_mode,training_source,args,
                           set(range(len(training_source))),annotated=True)
    selected=[sample for source,sample in zip(known,samples,strict=True) if source['panel']]
    typography()
    curves(report,args.curves,signal_training)
    montage(rows[:6],args.validation_masks)
    montage(selected,args.frozen_masks)
    interactive(samples,rows,training,args.viewer,rare['epoch'],scores,args.curves.name)
    atomic_json(args.output/'comparison.json',{'epoch':rare['epoch'],'training_frames':rare['frames'],
        'validation_views':len(valid),'validation_reference':'RGB-supported geometric archive labels',
        'scores':scores,'training_patch_scores_without_rgb_gate':fit_scores,
        'signal_calibration':{'chosen':chosen,'candidates':calibration},'signal_fine_tuning':signal_training,
        'thresholds':dict(zip(RARE_NAMES,rare['thresholds'],strict=True)),
        'frozen_sites':sorted(lock['sites']),'frozen_views_exhibited':len(samples),'training_views_exhibited':len(training)})
    print(json.dumps({'scores':scores,'frozen_views_exhibited':len(samples)},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','refiner','pack','history','plan','lock','heldout','output','curves','validation-masks','frozen-masks','viewer'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--threads',type=int,default=16)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--specialist',type=Path)
    parser.add_argument('--reuse-signal-calibration',type=Path)
    parser.add_argument('--lane-cut',type=float)
    main(parser.parse_args())
