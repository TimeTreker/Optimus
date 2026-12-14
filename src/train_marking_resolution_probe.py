"""Fit identical pixel heads to frozen V8 features before and after pooling."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from export_road_context import RoadContext
from collect_semantic_sites import pose, trajectory
from image_marking_targets import KINDS, camera_lidar_depth, image_marking_targets, road_image_rendered
from learned_camera_lift import DETAIL_IMAGE_TOKENS, IMAGE_TOKENS, RAW_IMAGE_SIZE, high_resolution_features
from train_joint_bev import load_model


PROBE_GRID = DETAIL_IMAGE_TOKENS


@torch.no_grad()
def extract_features(model, rgb, device):
    variants = ([], [])
    for batch in rgb.split(12):
        images = batch.to(device).float() / 255
        semantic = model.encode_camera_images(images)
        texture = model.camera_lift.texture(images)
        fine = high_resolution_features(semantic, texture)
        pooled = torch.cat((F.adaptive_avg_pool2d(semantic, IMAGE_TOKENS),
                            F.adaptive_max_pool2d(texture, IMAGE_TOKENS)), dim=1)
        coarse = F.interpolate(pooled, size=PROBE_GRID, mode='bilinear', align_corners=False)
        variants[0].append(coarse.cpu())
        variants[1].append(fine.cpu())
    return tuple(torch.cat(groups) for groups in variants)


def pixel_head():
    return nn.Sequential(nn.Conv2d(28, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                         nn.Conv2d(32, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
                         nn.Conv2d(24, len(KINDS), 1))


def loss_fn(logits, target, valid):
    parts = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    positive = target.bool() & valid
    negative = ~target.bool() & valid
    return sum((parts * weight).sum((0, 2, 3)) / weight.sum((0, 2, 3)).clamp_min(1)
               for weight in (positive, negative)).mean()


def average_precision(probability, truth):
    order = np.argsort(-probability, kind='stable')
    matched = truth[order]
    return float((np.cumsum(matched)[matched] / (1+np.flatnonzero(matched))).sum() / max(1, matched.sum()))


def cut_for(probability, truth):
    cuts = np.linspace(.1,.9,33)
    return float(max(cuts, key=lambda cut: 2 * np.count_nonzero((probability >= cut) & truth)
                     / max(1, np.count_nonzero(probability >= cut) + truth.sum())))


def tolerant_overlap(estimated, target, visible, radius=5):
    offsets = np.arange(-radius,radius+1)
    disc = offsets[:,None]**2 + offsets[None,:]**2 <= radius**2
    predicted = estimated & visible
    known = target & visible
    supported, recalled = 0, 0
    for output, label in zip(predicted, known):
        supported += np.count_nonzero(output & ndimage.binary_dilation(label, structure=disc))
        recalled += np.count_nonzero(label & ndimage.binary_dilation(output, structure=disc))
    precision = supported / max(1, int(predicted.sum()))
    recall = recalled / max(1, int(known.sum()))
    return {'precision':precision,'recall':recall,'f1':2*precision*recall/max(precision+recall,1e-9)}


def diagnose(features, pixel_labels, pixel_valid, records, fitting, device, epochs):
    torch.manual_seed(73)
    generator = torch.Generator().manual_seed(73)
    model = pixel_head().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    label_tensor = F.adaptive_max_pool2d(torch.from_numpy(pixel_labels).float(), PROBE_GRID)
    valid_tensor = F.adaptive_avg_pool2d(torch.from_numpy(pixel_valid).float(), PROBE_GRID) >= .7
    valid_tensor |= label_tensor.bool()
    losses=[]
    for _ in range(epochs):
        totals=0.
        batches=fitting[torch.randperm(len(fitting),generator=generator)].split(24)
        for idx in batches:
            optimizer.zero_grad(set_to_none=True)
            prediction=model(features[idx].to(device))
            loss=loss_fn(prediction,label_tensor[idx].to(device),valid_tensor[idx].to(device))
            loss.backward()
            optimizer.step()
            totals+=float(loss.detach())
        losses.append(totals/len(batches))
    with torch.inference_mode():
        model.eval()
        prob=torch.cat([model(batch.to(device)).sigmoid().cpu() for batch in features.split(24)])
        raw_pixels=F.interpolate(prob,size=pixel_labels.shape[-2:],mode='bilinear',align_corners=False).numpy()
    val=np.array([entry['split']=='validation' for entry in records])
    scores = {}
    for category, kind in enumerate(KINDS):
        fit_valid = valid_tensor[fitting,category]
        cut = cut_for(prob[fitting,category][fit_valid].numpy(),label_tensor[fitting,category][fit_valid].numpy().astype(bool))
        one_valid = valid_tensor[val,category]
        scores[kind] = {
            'threshold_from_training':cut,
            'grid_ap':average_precision(prob[val,category][one_valid].numpy(),
                                        label_tensor[val,category][one_valid].numpy().astype(bool)),
            'within_5px':tolerant_overlap(raw_pixels[val,category]>=cut,pixel_labels[val,category],
                                         pixel_valid[val,category])}
        for site in sorted({entry['site'] for entry in records if entry['split']=='validation'}):
            select=np.array([entry['site']==site for entry in records])
            if pixel_labels[select,category].any():
                scores[kind].setdefault('by_site',{})[site]=tolerant_overlap(
                    raw_pixels[select,category]>=cut,pixel_labels[select,category],pixel_valid[select,category])
    return {'training_loss':losses,'validation':scores}


def montage(path, rgb, labels, records):
    chosen=[]
    for split in ('train','validation'):
        for kind in range(len(KINDS)):
            seeds=[i for i,row in enumerate(records) if row['split']==split and labels[i,kind].any()
                   and row['camera']=='front']
            if seeds:
                chosen.extend(seeds[j] for j in np.unique(np.linspace(0,len(seeds)-1,4).astype(int)))
    chosen=list(dict.fromkeys(chosen))
    if not chosen:
        return
    sheet=Image.new('RGB',(760,242*((len(chosen)+1)//2)),(35,38,43))
    drawing=ImageDraw.Draw(sheet)
    for k,i in enumerate(chosen):
        frame=rgb[i].transpose(1,2,0).copy()
        frame[labels[i,0]]=[255,90,85]
        frame[labels[i,1]]=[36,227,240]
        x, y = k%2*380,k//2*242
        sheet.paste(Image.fromarray(frame).resize((380,214)),(x,y))
        row=records[i]
        drawing.text((x+8,y+220),f"{row['site']} {row['camera']} frame {row['frame']}",fill='white')
    sheet.save(path)


def captured_views(path, map_sha256):
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest['map_sha256']!=map_sha256 or manifest['carla_version']!='1.0':
        raise ValueError('Marked images and Town15 reference disagree')
    for row in manifest['frames']:
        for camera, files in row['files'].items():
            with Image.open(path/files['rgb']) as sensor:
                image=np.asarray(sensor.convert('RGB')).copy()
            depth=np.load(path/files['depth'],allow_pickle=False)
            if not np.isfinite(depth).all():
                raise ValueError('Invalid CARLA depth capture')
            yield row, camera, manifest['calibration'][camera], image, depth, 'rgbd'


def recorded_views(root, map_sha256, stride):
    for split in ('train','validation'):
        for directory in sorted((root/split).glob(f'{split}-*')):
            if directory.name in ('train-08','train-15'):
                continue
            m=json.loads((directory/'manifest.json').read_text())
            if m['map_sha256']!=map_sha256 or m['label_pose_source']!='same-frame simulator ego transform':
                raise ValueError(f'Recording identity disagrees with the scripted collection: {directory}')
            sequence=trajectory(m['site'])
            rows=(directory/'samples.jsonl').read_text().splitlines()
            for line in rows[::stride]:
                row=json.loads(line)
                origin=np.asarray(row['label_pose']['xyz_m'])
                distance=np.linalg.norm(sequence[:,:2]-origin[:2],axis=1)
                angle=np.abs(np.arctan2(np.sin(np.deg2rad(sequence[:,3])-row['label_pose']['yaw_rad']),
                                        np.cos(np.deg2rad(sequence[:,3])-row['label_pose']['yaw_rad'])))
                chosen=int(np.argmin(distance+2*angle))
                if distance[chosen]>.08 or angle[chosen]>.035:
                    continue
                placement=pose(sequence[chosen])
                row.update(site=m['site']['id'],split=split,ego_xyz_m=origin,
                           ego_rpy_deg=[placement.rotation.roll,placement.rotation.pitch,
                                        np.rad2deg(row['label_pose']['yaw_rad'])])
                cloud=np.load(directory/row['files']['lidar'],allow_pickle=False)
                for camera in ('front','rear'):
                    with Image.open(directory/row['files'][camera]) as sensor:
                        image=np.asarray(sensor.convert('RGB')).copy()
                    calibration=m['calibration'][camera]
                    depth=camera_lidar_depth(cloud,m['calibration']['lidar'],calibration,image.shape[:2])
                    yield row, camera, calibration, image, depth, 'recorded_rgb_lidar'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--capture',type=Path)
    sources.add_argument('--recordings',type=Path)
    parser.add_argument('--recording-stride',type=int,default=6)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--map',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--epochs',type=int,default=28)
    args=parser.parse_args()
    if args.output.exists() or min(args.epochs,args.recording_stride)<1:
        parser.error('Choose a new output and positive epoch count')
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    context=RoadContext(args.map.read_text())
    objects=[item for item in context.objects if item['kind'] in KINDS and item['world'] is not None]
    rgb, masks, valid, records = [], [], [], []
    counts={split:{kind:Counter() for kind in KINDS} for split in ('train','validation')}
    skipped=Counter()
    inputs=(captured_views(args.capture,context.map_sha256) if args.capture else
            recorded_views(args.recordings,context.map_sha256,args.recording_stride))
    for row, camera, calibration, image, depth, source in inputs:
        if row['split'] not in counts:
            raise ValueError('The image diagnostic accepts training and validation captures only')
        if depth.shape!=RAW_IMAGE_SIZE[::-1] or image.shape[:2]!=depth.shape:
            raise ValueError('Invalid synchronized 480 by 270 RGB and depth capture')
        if not road_image_rendered(image,depth):
            skipped[row['site']]+=1
            continue
        label, kept, confidence, rejected = image_marking_targets(row,calibration,image,depth,objects)
        record={k:row[k] for k in ('site','split','frame')}
        records.append({**record,'camera':camera,'source':source,'accepted':confidence,'rejected':rejected})
        for i,kind in enumerate(KINDS):
            counts[row['split']][kind].update(images=1, positive_views=int(label[i].any()),
                                              positive_pixels=int(label[i].sum()))
        rgb.append(image.transpose(2,0,1))
        masks.append(label)
        valid.append(kept)
    rgb, masks, valid = map(np.stack,(rgb,masks,valid))
    for split in counts:
        if any(value['positive_views']<3 for value in counts[split].values()):
            raise RuntimeError(f'Too few visibly supported examples in {split}: {counts[split]}')
    args.output.mkdir(parents=True)
    montage(args.output/'label-audit.png',rgb,masks,records)
    print(json.dumps({'label_counts':counts,'render_rejections':skipped}),flush=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=load_model(checkpoint).to(device).eval().requires_grad_(False)
    model.image.cpu_bf16=device.type=='cpu'
    coarse,fine=extract_features(model,torch.from_numpy(rgb),device)
    del model
    if device.type=='cuda':
        torch.cuda.empty_cache()
    fit=torch.tensor([i for i,r in enumerate(records) if r['split']=='train'])
    results={}
    variants={'after_pooling':coarse,'before_pooling':fine}
    for name,feature in list(variants.items()):
        dino=feature.clone()
        dino[:,12:]=0
        variants[f'{name}_dino_only']=dino
    for name,feature in variants.items():
        results[name]=diagnose(feature,masks,valid,records,fit,device,args.epochs)
        print(name,{kind:{'ap':round(x['grid_ap'],3),'f1':round(x['within_5px']['f1'],3)}
                    for kind,x in results[name]['validation'].items()},flush=True)
    result={'schema':'town15-marking-resolution-probe/v1','checkpoint':str(args.checkpoint),'label_counts':counts,
            'render_rejections':skipped,
            'samples':records,'device':str(device),'epochs':args.epochs,'probe_grid':PROBE_GRID,
            'coarse_grid':IMAGE_TOKENS,'pixel_tolerance':5,'results':results}
    with (args.output/'report.json').open('x') as output:
        json.dump(result,output,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
