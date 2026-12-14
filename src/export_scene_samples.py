"""Fixed training and development views for the scene heads, with all images embedded."""
import base64
import io
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch

from bev_policy import plane
from export_town15_training_camera_viewer import CameraOverlay, vectors
from image_semantics import ImageSegmentationHead, COLORS
from town15_scene_targets import arguments, read
from traffic_vectors import SIZE, MAX_OFFSET_M, vector_record
from train_temporal_scene import build, decode, forward, SceneBatches, weights


def image_uri(raw,fmt='png'):
    return 'data:image/'+fmt+';base64,'+base64.b64encode(raw).decode()


def raster(values, colors, *, bird=True):
    pixels = np.array(colors,dtype=np.uint8)[values]
    buf=io.BytesIO()
    Image.fromarray(pixels[::-1] if bird else pixels).save(buf,format='PNG')
    return image_uri(buf.getvalue())


def sample(dataset, ids):
    # Select by label availability only, before reading any predictions.
    positions=dataset.labels['index'][ids]
    counts=dataset.cache.arrays['class_counts'][positions]
    categories=[dataset.labels['paint_cells'][ids,0]>=0]+[counts[:,dataset.kinds.index(k)]>0
                    for k in ('crosswalk','direction_arrow','traffic_control_signal')]
    indices=[]
    for selected in categories:
        valid=ids[selected]
        if len(valid):
            indices.extend(valid[[len(valid)//4,3*len(valid)//4]])
    return np.unique(indices)


@torch.inference_mode()
def export(args):
    torch.set_num_threads(5)
    dataset=SceneBatches(args)
    model,cuts=build(args)
    saved=weights(args.trained or args.output/'fit'/'best.pt')
    cuts=model.restore_scene(saved)
    model.eval()
    seg=ImageSegmentationHead.from_checkpoint(weights(args.segment)).eval()
    seg.encoder.cpu_bf16=True
    cache=dataset.cache
    rig=cache.manifest['sensor_rig']
    centers=torch.stack(plane(SIZE),-1).flatten(0,1).numpy()
    result=[]
    base=[[237,241,244],[113,199,171],[237,153,57],[177,183,194]]
    for split,indices in (('训练',dataset.fit),('验证',dataset.validation)):
        for ids,batch in dataset.batches(sample(dataset,indices)):
            output=forward(model,batch)
            predictions,graphs=decode(model,output,cuts)
            with cache.reference_path.open('rb') as stream:
                refs=cache.references(ids,stream)
            for b,idx in enumerate(ids):
                route=cache.manifest['routes'][cache.arrays['route'][idx]]['route']
                folder=args.recordings/route
                stamp=int(cache.arrays['frame'][idx])
                row=next(x for x in map(json.loads,(folder/'samples.jsonl').read_text().splitlines()) if x['frame']==stamp)
                front=folder/row['files']['front']
                with Image.open(front) as photo:
                    rgb=torch.tensor(np.asarray(photo).copy()).permute(2,0,1)[None].float()/255.
                segmentation=seg(rgb)[0].argmax(1)[0].numpy()
                reference=[r for r in refs[b] if r['kind']!='stop_line']
                for cell,points in zip(batch['paint_cells'][b].numpy(),batch['paint_points'][b].float().numpy()):
                    if cell>=0:
                        reference.append(vector_record('stop_line',(centers[cell]+points*MAX_OFFSET_M).tolist()))
                overlay=CameraOverlay.from_recording(row,rig,folder)
                pictures=[]
                for items in (reference,predictions[b]):
                    pictures.append(dict(camera=vectors(items,overlay),bev=vectors(items)))
                graph=graphs[b]
                surfaces=dict(
                    space=raster(output['space'][b].argmax(0).numpy(),base),
                    truth=raster(batch['state'][b].numpy(),base),
                    occupancy=raster(output['occupancy'][b].argmax(0).numpy(),base),
                    forecast=raster((output['future_1s'][b]>0).long().numpy(),[base[0],base[2]]),
                    virtual=raster((output['virtual_divider'][b]>0).long().numpy(),[base[0],[148,92,193]]),
                    topology=raster((output['traffic']['topology'][b,0].sigmoid()>=.35).long().numpy(),[base[0],base[1]]))
                result.append(dict(split=split,route=route,frame=stamp,photo=image_uri(front.read_bytes(),'jpeg'),
                    mask=raster(segmentation,COLORS,bird=False),vectors=pictures,graph=graph,surfaces=surfaces))
                print(split,route,stamp,flush=True)
    data=json.dumps(dict(epoch=saved['epoch'],frames=result,formal=bool(args.trained),
                         segment_epoch=int(weights(args.segment).get('scene_epoch',0))),
                    separators=(',',':'),allow_nan=False)
    html=Path('scene_samples.html').read_text().replace('/*PAYLOAD*/null',data)
    target=args.viewer/'index.html'
    target.with_suffix('.partial').write_text(html)
    target.with_suffix('.partial').replace(target)


if __name__=='__main__':
    parser=arguments()
    parser.add_argument('--viewer',type=Path,required=True)
    parser.add_argument('--trained',type=Path)
    parser.add_argument('--segment',type=Path,required=True)
    parser.set_defaults(device='cpu', extended=False)
    export(parser.parse_args())
