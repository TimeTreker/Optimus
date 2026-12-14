"""Evaluate frozen Town15 sites and export the mask viewer and training curves."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from PIL import Image
import torch

from audit_town15_element_collection import read_frozen_test
from bev_policy import CAMERAS
from image_semantics import CLASS_NAMES, COLORS, ImageSegmentationHead
from town15_fit_cache import atomic_json
from train_town15_image_segmentation import Images, loader, metrics, records


def colorize(labels):
    palette = np.full((256, 3), 45, dtype=np.uint8)
    palette[:len(COLORS)] = COLORS
    return palette[labels]


def embedded(image):
    with BytesIO() as buffer:
        Image.fromarray(image).save(buffer, format='PNG', compress_level=3)
        return 'data:image/png;base64,' + b64encode(buffer.getvalue()).decode('ascii')


def choose_examples(rows):
    routes = {}
    for _, _, _, route, frame, _ in rows:
        routes.setdefault(route, set()).add(frame)
    choices = {}
    for route, frames in routes.items():
        frames = sorted(frames)
        choices[route] = {frames[len(frames)*quarter//4] for quarter in (1,2,3)}
    return {(name, frame) for name, frames in choices.items() for frame in frames}


@torch.inference_mode()
def evaluate(model, rows, args):
    classes = len(CLASS_NAMES)
    aggregate = np.zeros((classes,classes), dtype=np.int64)
    paint_total = np.zeros(4, dtype=np.int64)
    sites, examples = {}, []
    choices = choose_examples(rows)
    processed = 0
    for rgb, scene, walk in loader(Images(rows), args):
        image = rgb.to(args.device, non_blocking=True).float() / 255.
        with torch.autocast(args.device, dtype=torch.bfloat16):
            logits, paint = model(image)
        output = logits.argmax(1).cpu().numpy()
        predicted_walk = (paint >= 0.).cpu().numpy()
        for index, (target, predicted) in enumerate(zip(scene.numpy(), output, strict=True)):
            _, _, _, route, frame, camera = rows[processed + index]
            keep = target != 255
            matrix = np.bincount(target[keep].astype(np.int64)*classes+predicted[keep], minlength=classes**2).reshape(classes,classes)
            aggregate += matrix
            item = sites.setdefault(route, {'matrix': np.zeros_like(aggregate), 'images': 0})
            item['matrix'] += matrix
            item['images'] += 1
            truth = walk[index].numpy()
            fg, bg = truth==2, truth==1
            found = predicted_walk[index]
            paint_total += np.array([(found&fg).sum(), (found&bg).sum(), (~found&fg).sum(), bg.sum()])
            if (route,frame) in choices:
                examples.append({'route': route, 'frame': frame, 'camera': camera,
                                 'rgb': rgb[index].numpy().transpose(1,2,0),
                                 'reference': colorize(target), 'prediction': colorize(predicted),
                                 'crosswalk': found})
        processed += len(rgb)
    site_metrics = {route: {'images': item['images'], **metrics(item['matrix'], np.zeros(4))}
                    for route,item in sites.items()}
    return metrics(aggregate, paint_total), site_metrics, examples


@torch.inference_mode()
def original_examples(model, captures, lock, args):
    read_frozen_test(captures,lock)
    rows = []
    for route in sorted(lock['sites']):
        directory = captures/route
        original = [json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
        rows.extend((directory/row['files'][camera],None,None,route,row['frame'],camera)
                    for row in original for camera in CAMERAS)
    if len(rows) != 620*len(CAMERAS):
        raise ValueError('Expected the original 620 held-out camera packets')
    choices = choose_examples(rows)
    selected = [row for row in rows if (row[3],row[4]) in choices]
    examples, processed = [], 0
    for rgb in loader(Images(selected,targets=False),args):
        with torch.autocast(args.device,dtype=torch.bfloat16):
            scene,paint=model(rgb.to(args.device,non_blocking=True).float()/255.)
        predictions=scene.argmax(1).cpu().numpy()
        walks=(paint>=0).cpu().numpy()
        for index in range(len(rgb)):
            _,_,_,route,frame,camera=selected[processed+index]
            examples.append({'route':route,'frame':frame,'camera':camera,
                             'rgb':rgb[index].numpy().transpose(1,2,0),
                             'prediction':colorize(predictions[index]),'crosswalk':walks[index]})
        processed+=len(rgb)
    return examples


def typography():
    for font in ('/fonts/regular.ttc','/fonts/bold.ttc'):
        if Path(font).exists():
            font_manager.fontManager.addfont(font)
    font = Path('/fonts/regular.ttc')
    family = font_manager.FontProperties(fname=font).get_name() if font.exists() else 'DejaVu Sans'
    plt.rcParams.update({'font.family': family, 'font.size': 10, 'axes.unicode_minus': False,
                         'figure.facecolor': '#f4f7fa', 'axes.facecolor': '#fff',
                         'text.color': '#183245', 'axes.labelcolor': '#314658',
                         'xtick.color': '#4c6071', 'ytick.color': '#4c6071'})


def plot_curves(report, destination):
    fig, axes = plt.subplots(2,2,figsize=(11,6.9))
    fig.subplots_adjust(top=.79,bottom=.1,left=.09,right=.965,wspace=.24,hspace=.72)
    fig.text(.09,.935,'Town15 全图语义分割训练',fontsize=21,weight='bold')
    fit, val = (report['data'][stage] for stage in ('fit','validation'))
    fig.text(.09,.875,f"训练 {fit['images']:,} 张 · 内部验证 {val['images']:,} 张 · 选用第 {report['selected']['epoch']} 轮",
             fontsize=10.5,color='#4c6071')
    history = report['history']
    x = [row['epoch'] for row in history]
    selected = report['selected']['epoch']
    settings = [
        ('全图与横道联合损失','损失',False,[
            ('训练', '#187c74', lambda r:r['training']['loss']),
            ('内部验证','#b35627',lambda r:r['validation']['loss'])]),
        ('全图语义分割','内部验证',True,[
            ('平均 IoU','#2258a6',lambda r:r['validation']['miou']),
            ('像素准确率','#187c74',lambda r:r['validation']['pixel_accuracy'])]),
        ('全图语义分类损失','损失',False,[
            ('训练','#187c74',lambda r:r['training']['scene_loss']),
            ('内部验证','#b35627',lambda r:r['validation']['scene_loss'])]),
        ('横道辅助任务','内部验证',True,[
            ('横道区域 IoU','#2258a6',lambda r:r['validation']['crosswalk']['iou']),
            ('已知背景误报率','#b35627',lambda r:r['validation']['crosswalk']['background_fpr'])])
    ]
    for ax,(title,ylabel,is_ratio,series) in zip(axes.flat,settings,strict=True):
        ax.spines[['right','top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2eaf0')
        ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=25)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('轮次')
        ax.axvline(selected,linestyle='--',linewidth=1.05,color='#8c9fae')
        for i,(name,color,extract) in enumerate(series):
            y = [extract(row) for row in history]
            if any(value is not None for value in y):
                ax.plot(x,y,color=color,label=name,linewidth=1.8,marker='o' if i==0 else 's',
                        markersize=3.4,linestyle='-' if i==0 else '--')
                if y[selected-1] is not None:
                    ax.scatter(selected,y[selected-1],color=color,s=56,edgecolor='white',zorder=5)
        ax.set_xlim(.55,x[-1]+.45)
        ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        if is_ratio:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,borderaxespad=0.)
    fig.savefig(destination,dpi=165)
    plt.close(fig)


def plot_examples(examples, destination):
    front = {}
    for example in examples:
        if example['camera']=='front':
            front.setdefault(example['route'],[]).append(example)
    fig, axes = plt.subplots(6,3,figsize=(11.5,12.2))
    fig.subplots_adjust(top=.875,bottom=.032,left=.11,right=.98,wspace=.035,hspace=.14)
    fig.text(.11,.961,'Town15 六个留出点 · 前视语义掩码',size=20,weight='bold')
    with_reference = 'reference' in examples[0]
    description = '各点展示同一帧的 RGB、参考掩码与预测掩码' if with_reference else '原始留出录像 · 预测语义与横道区域'
    fig.text(.11,.912,description,size=11,color='#4c6071')
    for index,(route,entries) in enumerate(front.items()):
        entry = entries[len(entries)//2]
        position = axes[index,0].get_position()
        fig.text(.025,position.y0+position.height*.58,route,size=10,weight='bold')
        fig.text(.025,position.y0+position.height*.27,str(entry['frame']),size=9,color='#4c6071')
        panels = [('相机原图',entry['rgb'])]
        if with_reference:
            panels.extend((('参考掩码',entry['reference']),('预测语义',entry['prediction'])))
        else:
            panels.extend((('预测语义',entry['prediction']),('预测横道区域',crosswalk_overlay(entry))))
        for column,(label,image) in enumerate(panels):
            ax=axes[index,column]
            ax.imshow(image)
            ax.axis('off')
            if not index:
                ax.set_title(label,loc='left',pad=8,fontsize=11)
    fig.savefig(destination,dpi=154)
    plt.close(fig)


def crosswalk_overlay(item):
    rgb=item['rgb']
    return np.where(item['crosswalk'][...,None],.60*rgb+.40*np.array([0,215,149]),rgb).astype(np.uint8)


def viewer(examples, test, epoch, destination):
    records = []
    for item in examples:
        row={**{name:item[name] for name in ('route','frame','camera')}, 'rgb':embedded(item['rgb']),
             'prediction':embedded(item['prediction']), 'crosswalk':embedded(crosswalk_overlay(item))}
        if 'reference' in item:
            row['reference']=embedded(item['reference'])
        records.append(row)
    report = {'frames':records, 'epoch':epoch, 'miou':test['miou'] if test else None,
              'colors':COLORS, 'classes':CLASS_NAMES}
    template = Path(__file__).with_name('town15_image_segmentation_viewer.html').read_text()
    payload = json.dumps(report, ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    destination.write_text(template.replace('<!-- replay data -->',
                           f'<script id="replay-data" type="application/json">{payload}</script>'))


def export(args):
    torch.set_num_threads(5)
    selected = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model=ImageSegmentationHead.from_checkpoint(selected).eval()
    model.to(args.device)
    if args.device=='cpu':
        model.encoder.cpu_bf16=True
    development = set(selected['fit_routes']+selected['validation_routes'])
    if args.lock:
        lock=json.loads(args.lock.read_text())
        if set(lock['sites']) & development or lock['map_sha256']!=selected['map_sha256']:
            raise ValueError('Unexpected model or frozen RGB holdout')
        examples=original_examples(model,args.recordings,lock,args)
        result=None
        evidence={'epoch':selected['epoch'],'sites':sorted(lock['sites']),
                  'prediction_images':len(examples),'test_source':'original frozen RGB, three frames per site and four views'}
    else:
        rows, sample, manifest=records(args.recordings,args.labels,'test')
        if (len(sample['routes'])!=6 or len(manifest['routes'])!=6 or sample['frames']!=620
                or set(sample['routes']) & development or selected['map_sha256']!=manifest['map_sha256']):
            raise ValueError('Expected the 620 poses from the six frozen test sites')
        result, sites, examples=evaluate(model,rows,args)
        evidence={'epoch':selected['epoch'],'data':sample,'score':result,'sites':sites,
                  'test_source':'same frozen test poses, newly rendered paired RGB and labels',
                  'crosswalk_test_scope':'native non-road background false positives; no test IoU'}
    report=json.loads(args.history.read_text())
    assert report['selected']['epoch']==selected['epoch']
    atomic_json(args.output,evidence)
    typography()
    if args.curves:
        plot_curves(report,args.curves)
    plot_examples(examples,args.examples)
    viewer(examples,result,selected['epoch'],args.viewer)
    print(json.dumps({'epoch':selected['epoch'],'examples':len(examples),
                      'miou':result['miou'] if result else None}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('recordings','checkpoint','history','output','examples','viewer'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--curves',type=Path)
    references=parser.add_mutually_exclusive_group(required=True)
    references.add_argument('--labels',type=Path)
    references.add_argument('--lock',type=Path)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--workers',type=int,default=5)
    export(parser.parse_args())
