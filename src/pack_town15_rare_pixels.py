"""Create RGB-supported signal and lane targets from a verified Town15 archive plan."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from bev_policy import CAMERAS
from export_road_context import RoadContext
from prepare_town15_segmentation_targets import lane_quads
from project_road_camera import clip_near, mount_matrix, transform
from town15_fit_cache import atomic_json


SIZE = (480,270)
PATCH = (128,112)
SMALL = np.ones((3,3),np.uint8)
CORNERS = np.indices((2,2,2)).reshape(3,-1).T*2.-1.
STATE = {}


def initialize(state):
    global STATE
    STATE = state
    cv2.setNumThreads(1)


def polygons_at(world, camera, focal, far):
    camera_points = world @ camera[:3,:3].T + camera[:3,3]
    depth = camera_points[...,0]
    minimum,maximum = depth.min(1),depth.max(1)
    near = (maximum>=.5)&(minimum<=far)
    direct = camera_points[near&(minimum>=.5)]
    scale = np.array([focal,-focal])
    center=np.asarray(SIZE)*.5
    px=direct[...,1:]*scale/direct[...,:1]+center
    visible=(px.max(1)>=0).all(1)&(px.min(1)<SIZE).all(1)
    polys=[polygon for polygon in np.rint(px[visible]).astype(np.int32)]
    for poly in camera_points[near&(minimum<.5)]:
        for clipped in clip_near(poly,True):
            pixels=clipped[:,1:]*scale/clipped[:,:1]+center
            if (pixels.max(0)>=0).all() and (pixels.min(0)<SIZE).all():
                polys.append(np.rint(pixels).astype(np.int32))
    return polys


def lane_mask(rgb, camera, focal, edges, obscured, view):
    projected = polygons_at(edges,camera,focal,49.)
    band=np.zeros(rgb.shape[:2],dtype=np.uint8)
    for polygon in projected:
        cv2.fillConvexPoly(band,polygon,1)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    local=cv2.GaussianBlur(gray,(9,9),0)
    saturated=rgb.max(-1).astype(np.float32)-rgb.min(-1)
    r,g,b=(rgb[...,i].astype(np.float32) for i in range(3))
    white_or_yellow=(saturated<61.)|((r>b+22)&(g>b+11)&(r>g-21))
    visible_paint=white_or_yellow&(gray>67.)&(gray-local>np.maximum(8.,local*.105))
    paint=(band>0)&visible_paint&~obscured
    # Very wide bright surfaces within tolerance bands are usually cars, curbs or glare.
    wide = cv2.distanceTransform((white_or_yellow&(gray>local+5.)).astype(np.uint8),cv2.DIST_L2,3) > 4.
    paint &= ~wide
    positive=paint.astype(np.uint8)
    connected,components,stats,_=cv2.connectedComponentsWithStats(positive,connectivity=8)
    if connected>1:
        keep=stats[:,cv2.CC_STAT_AREA]>=3
        keep[0]=False
        paint=keep[components]
    label=(cv2.dilate(band,SMALL,iterations=2)==0).astype(np.uint8)
    label[SIZE[1]//2:][visible_paint[SIZE[1]//2:]]=0
    label[paint]=2
    if view=='rear':
        label[218:]=0
    return label,band


def sensor_roi(center, extent, camera, focal):
    world=center[None]+CORNERS*extent
    local=world @ camera[:3,:3].T+camera[:3,3]
    if local[:,0].min()<1.5 or local[:,0].mean()>70.:
        return None
    xy = local[:,1:]*[focal,-focal]/local[:,:1]+np.asarray(SIZE)*.5
    a,b=xy.min(0),xy.max(0)
    if (b<0).any() or (a>=SIZE).any():
        return None
    return a,b


def light_mask(rgb, camera, focal, bases, centers, near):
    label=np.ones(rgb.shape[:2],dtype=np.uint8)
    candidates=[]
    for center in bases:
        hit=sensor_roi(center,np.array([2.1,2.1,4.]),camera,focal)
        if hit is not None:
            a,b=hit
            x1,y1=np.maximum(a.round().astype(int)-2,0)
            x2,y2=np.minimum(b.round().astype(int)+3,SIZE)
            label[y1:y2,x1:x2]=0
    for i in near:
        center,extent=centers[i]
        hit=sensor_roi(center,extent,camera,focal)
        if hit is None:
            continue
        a,b=hit
        width,height=b-a
        tolerance=max(2.,width*.65)
        x1,y1=np.maximum(np.floor(a-[tolerance,2.]).astype(int),0)
        x2,y2=np.minimum(np.ceil(b+[tolerance,2.]).astype(int)+1,SIZE)
        if x2<=x1 or y2<=y1:
            continue
        label[y1:y2,x1:x2]=0
        if (width<2.4 or height<5.5 or height>89. or a[0]<1 or a[1]<1 or b[0]>=SIZE[0]-1 or b[1]>=SIZE[1]-1):
            continue
        patch=rgb[y1:y2,x1:x2].astype(np.float32)
        r,g,blue=patch.transpose(2,0,1)
        red=(r>105.)&(r>g+28.)&(r>blue+27.)
        green=(g>97.)&(g>r+19.)&(g>blue+17.)
        amber=(r>137.)&(g>100.)&(r>blue+45.)&(g>blue+28.)&(r<g+112.)
        py,px=np.indices(red.shape)
        center_x=(a[0]+b[0])*.5-x1
        center_band=np.abs(px-center_x)<=max(2.5,width*.80)
        progress=(py+y1-a[1])/height
        lit=((red&(progress<.59))|(green&(progress>.40))|(amber&(progress>.22)&(progress<.77)))
        lit &= center_band & (progress>=-.15) & (progress<=1.10)
        if lit.sum()<1:
            continue
        y,x=np.where(lit)
        if np.ptp(x) > max(3.,width*.78) or np.ptp(y) > max(3.,height*.45):
            continue
        offset=float(np.clip(np.median(x)-center_x,-width*.55,width*.55))
        box=(np.abs(px-center_x-offset)<max(1.25,.49*width))&(py>=a[1]-y1)&(py<=b[1]-y1+1)
        intensity=patch.mean(-1)
        dark=(intensity<124.) & box & ~lit
        if dark.sum()<max(3,box.sum()*.24):
            continue
        component=(dark|lit)&box
        component=cv2.morphologyEx(component.astype(np.uint8),cv2.MORPH_CLOSE,SMALL)>0
        component=(component|lit)&box
        count,groups,stats,_=cv2.connectedComponentsWithStats(component.astype(np.uint8),connectivity=8)
        if count<=1:
            continue
        component=groups==(1+int(stats[1:,cv2.CC_STAT_AREA].argmax()))
        if component.sum()<max(4.,.28*box.sum()) or np.ptp(np.where(component)[0])<height*.52:
            continue
        section=label[y1:y2,x1:x2]
        section[component]=2
        candidates.append((x1,y1,x2,y2))
    return label,candidates


def patches(rgb, light, lane, rng):
    width,height=PATCH
    crops=[]
    points=[np.argwhere(mask==2) for mask in (light,lane)]
    centers=[]
    for rows in points:
        if len(rows):
            chosen=rows[int(rng.integers(len(rows)))]
            if not any(abs(chosen[0]-a)<height*.39 and abs(chosen[1]-b)<width*.39 for a,b in centers):
                centers.append(chosen)
    if not centers:
        centers.append((int(rng.integers(height//2,SIZE[1])),int(rng.integers(0,SIZE[0]))))
    for cy,cx in centers:
        x=int(np.clip(cx-width/2+rng.integers(-15,16),0,SIZE[0]-width))
        y=int(np.clip(cy-height/2+rng.integers(-12,13),0,SIZE[1]-height))
        sl=(slice(y,y+height),slice(x,x+width))
        classes=light[sl]+4*lane[sl]
        crops.append((np.dstack((rgb[sl],classes)),(int((light[sl]==2).sum()),int((lane[sl]==2).sum()))))
    return crops


def obstacles(row,specs):
    source=STATE['archive']/row['route']/'lidar'/f"{row['frame']:08d}.npy"
    if not source.is_file() or 'lidar' not in specs:
        return np.empty((0,3),dtype=np.float32)
    lidar=np.load(source,allow_pickle=False)[:,:3]
    mount=mount_matrix(specs['lidar'])
    local=lidar @ mount[:3,:3].T+mount[:3,3]
    near=local[(np.abs(local[:,0])<22)&(np.abs(local[:,1])<4.)&(np.abs(local[:,2])<.40)]
    if len(near)<24:
        return np.empty((0,3),dtype=np.float32)
    design=np.c_[near[:,:2],np.ones(len(near))]
    fit=np.linalg.lstsq(design,near[:,2],rcond=None)[0]
    z=local[:,:2] @ fit[:2]+fit[2]
    return local[(local[:,2]-z>.42)&(local[:,2]-z<4.8)]


def occlusion_mask(points,mount,focal):
    camera=points @ mount[:3,:3].T+mount[:3,3]
    camera=camera[(camera[:,0]>.75)&(camera[:,0]<46.)]
    pixels=camera[:,1:]*[focal,-focal]/camera[:,:1]+np.asarray(SIZE)*.5
    xy=np.rint(pixels).astype(int)
    xy=xy[((xy>=0)&(xy<SIZE)).all(1)]
    result=np.zeros(SIZE[::-1],dtype=np.uint8)
    result[xy[:,1],xy[:,0]]=1
    return cv2.dilate(result,SMALL,iterations=2)>0


def process(item):
    index,row,mode=item
    location=np.asarray(row['pose']['xyz_m'])
    pose=row['pose']
    ego=transform(location,yaw_deg=math.degrees(pose['yaw_rad']),pitch_deg=pose['pitch_deg'],roll_deg=pose['roll_deg'])
    specs=STATE['routes'][row['route']]['calibration']
    raised=obstacles(row,specs)
    edges=STATE['stripes'][STATE['tree'].query_ball_point(location[:2],52.)]
    edges=edges[np.abs(edges[:,:,2].mean(1)-location[2])<3.6]
    distance=np.linalg.norm(STATE['centers'][:,0,:2]-location[:2],axis=1)
    near=np.flatnonzero(distance<67.)
    bases=STATE['bases'][np.linalg.norm(STATE['bases'][:,:2]-location[:2],axis=1)<68.]
    result=[]
    rng=np.random.default_rng(70201+index)
    for view in CAMERAS:
        filename=STATE['archive']/row['route']/row['files'][view]
        bgr=cv2.imread(str(filename),cv2.IMREAD_COLOR)
        if bgr is None or tuple(bgr.shape[:2]) != SIZE[::-1]:
            raise ValueError(f'RGB archive frame is missing or incompatible: {row["route"]} {row["frame"]} {view}')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        cal=specs[view]
        mount=mount_matrix(cal)
        camera=np.linalg.inv(ego@mount)
        focal=SIZE[0]/(2.*math.tan(math.radians(float(cal['attributes']['fov']))/2.))
        obscured=occlusion_mask(raised,np.linalg.inv(mount),focal)
        lanes,_=lane_mask(rgb,camera,focal,edges,obscured,view)
        lights,targets=light_mask(rgb,camera,focal,bases,STATE['centers'],near)
        positive=(int((lights==2).sum()),int((lanes==2).sum()))
        data={'rgb':str(filename),'route':row['route'],'frame':row['frame'],'camera':view,
              'positive':positive}
        if mode=='fit':
            result.append((data,patches(rgb,lights,lanes,rng)))
        elif mode=='validation':
            masks=lights+4*lanes
            _,encoded=cv2.imencode('.png',masks,[cv2.IMWRITE_PNG_COMPRESSION,2])
            result.append((data,encoded.tobytes()))
        else:
            overlay=rgb.copy()
            overlay[lights==2]=[255,77,90]
            overlay[lanes==2]=[38,245,145]
            for x1,y1,x2,y2 in targets:
                cv2.rectangle(overlay,(x1,y1),(x2,y2),(255,190,68),1)
            if targets:
                x1,y1,x2,y2=max(targets,key=lambda t:(t[2]-t[0])*(t[3]-t[1]))
                pad=23
                region=np.s_[max(0,y1-pad):min(SIZE[1],y2+pad),max(0,x1-pad):min(SIZE[0],x2+pad)]
                result.append((data,rgb[region].copy(),overlay[region].copy()))
            elif positive[1]>60:
                result.append((data,rgb,overlay))
    return result


def review(out, examples):
    font=ImageFont.load_default()
    for name,key,limit in (('light-review',0,20),('lane-review',1,16)):
        if key==0:
            choices=[item for item in examples if item[0]['positive'][0] >= 5]
        else:
            choices=[item for item in examples if item[0]['positive'][0] == 0 and item[0]['positive'][1] >= 60]
        if len(choices)>limit:
            indices=np.linspace(0,len(choices)-1,limit,dtype=int)
            choices=[choices[index] for index in indices]
        columns=2
        if not choices:
            continue
        cell=(540,158)
        size=(cell[0]*columns,cell[1]*math.ceil(len(choices)/columns)+34)
        sheet=Image.new('RGB',size,'#f1f5f8')
        draw=ImageDraw.Draw(sheet)
        draw.text((12,12),'RGB left / derived target right. Red: signal housing. Green: visible lane paint.',fill='#26354a',font=font)
        for index,(info,rgb,overlay) in enumerate(choices):
            x,y=(index%columns)*cell[0],34+(index//columns)*cell[1]
            draw.text((x+10,y+3),f"{Path(info['route']).name} / {info['frame']} / {info['camera']} / {info['positive']}",fill='#26354a',font=font)
            show=[Image.fromarray(picture) for picture in (rgb,overlay)]
            for i,picture in enumerate(show):
                scale=min(2,255/picture.width,132/picture.height)
                picture=picture.resize((max(1,int(picture.width*scale)),max(1,int(picture.height*scale))),
                                       Image.Resampling.NEAREST)
                sheet.paste(picture,(x+i*264+10,y+21))
        sheet.save(out/f'{name}.jpg',quality=92)


def pack(args):
    plan=json.loads(args.plan.read_text())
    context=RoadContext(args.map.read_text())
    if context.map_sha256!=plan['map_sha256'] or len(plan['frozen_sites_verified'])!=6:
        raise ValueError('The archive split does not belong to the frozen Town15 release')
    _,stripes=lane_quads(context)
    state={'archive':args.archive,'routes':plan['routes'],'stripes':stripes,'tree':cKDTree(stripes.mean(1)[:,:2]),
           'centers':np.asarray([(light['xyz'],light['extent']) for light in plan['light_housings']]),
           'bases':np.asarray([item['world'] for item in context.signals if item['kind']=='traffic_light'])}
    args.output.mkdir(exist_ok=False)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('fork'),
                             initializer=initialize,initargs=(state,)) as executor:
        if args.pilot:
            fit=plan['fit']
            positions=np.asarray([row['pose']['xyz_m'] for row in fit])
            distance=cKDTree(state['centers'][:,0,:2]).query(positions[:,:2])[0]
            near=np.flatnonzero((distance>9.)&(distance<28.))
            selected=np.linspace(0,len(near)-1,min(len(near),args.pilot),dtype=int)
            validation=plan['validation']
            held_near=np.linspace(0,len(validation)-1,24,dtype=int)
            jobs=[(index,fit[near[index]],'review') for index in selected]
            jobs.extend((len(fit)+index,validation[index],'review') for index in held_near)
            all_examples=[item for group in executor.map(process,jobs,chunksize=3) for item in group]
            review(args.output,all_examples)
            print(json.dumps({'review_images':len(all_examples),'signal_positives':sum(item[0]['positive'][0]>0 for item in all_examples)}),flush=True)
            return
        seen_train=set()
        samples=[]
        usage=Counter()
        wheel=args.output/'training.bin'
        with wheel.open('wb') as pixels:
            for start_idx in range(0,len(plan['fit']),240):
                fit=plan['fit'][start_idx:start_idx+240]
                jobs=[(start_idx+i,row,'fit') for i,row in enumerate(fit)]
                for group in executor.map(process,jobs,chunksize=5):
                    if len(group)!=4:
                        raise ValueError('Each accepted CARLA frame must supply four views')
                    for info, packed in group:
                        token=(info['route'],info['frame'])
                        seen_train.add(token)
                        usage['training_camera_views']+=1
                        usage['traffic_light_positive_views']+=int(info['positive'][0]>0)
                        usage['lane_positive_views']+=int(info['positive'][1]>0)
                        for array,positive in packed:
                            pixels.write(array.tobytes())
                            samples.append(positive)
                print(json.dumps({'packed_training_frames':len(seen_train),'patches':len(samples),
                                  'seconds':round(time.monotonic()-start,1)}),flush=True)
        if len(seen_train)<10000 or usage['training_camera_views']!=4*len(seen_train):
            raise RuntimeError('Training data did not meet the requested distinct-frame floor')
        np.save(args.output/'training-positive.npy',np.asarray(samples,dtype=np.int32),allow_pickle=False)
        validation=[]
        loc=args.output/'validation'
        loc.mkdir()
        items=((len(seen_train)+i,row,'validation') for i,row in enumerate(plan['validation']))
        for group in executor.map(process,items,chunksize=4):
            for info,data in group:
                target=loc/f'{len(validation):06d}.png'
                target.write_bytes(data)
                validation.append({**info,'mask':str(target.relative_to(args.output))})
    usage.update({'training_frames':len(seen_train),'training_patches':len(samples),
                  'validation_frames':len(plan['validation']),'validation_views':len(validation),
                  'validation_traffic_light_positive_views':sum(info['positive'][0]>0 for info in validation),
                  'validation_lane_positive_views':sum(info['positive'][1]>0 for info in validation)})
    atomic_json(args.output/'manifest.json',{'map_sha256':plan['map_sha256'],
        'frozen_sites_verified':plan['frozen_sites_verified'],'patch_shape':[PATCH[1],PATCH[0],4],
        'usage':dict(usage),'validation':validation,'provenance':plan['counts'],
        'labels':'0 unknown, 1 negative, 2 RGB-supported; lane code in bits 2–3; signal code in bits 0–1'})
    print(json.dumps(dict(usage)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','map','plan','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=9)
    parser.add_argument('--pilot',type=int)
    pack(parser.parse_args())
