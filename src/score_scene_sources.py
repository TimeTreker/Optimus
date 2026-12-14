"""Compare a balanced readout with baseline and full updates on matched training timestamps."""
from pathlib import Path
import numpy as np
import torch
from town15_fit_cache import atomic_json
from town15_scene_targets import arguments, read
from town15_scene_cache import read_rows
from train_temporal_scene import build, weights, SceneBatches, validate, SceneScores, forward, decode
from export_road_context import RoadContext
from town15_element_targets import Town15ElementTargets
from lane_graph_targets import LaneGraphTargets


@torch.inference_mode()
def score(args):
    torch.set_num_threads(12)
    data=SceneBatches(args)
    model,cuts=build(args)
    original=model.state_dict()
    final=weights(args.candidate/'best.pt')
    print('candidate',args.candidate, 'epoch',final['epoch'],'gain',final['readout_gain'],flush=True)
    sources=read(args.output/'inventory.json')['routes']
    source_ids=[i for i,route in enumerate(sources) if route['masks']]
    context=RoadContext(args.map.read_text())
    coverage=read(args.coverage)
    elements=Town15ElementTargets(context,coverage=coverage)
    graph=LaneGraphTargets(context,points=data.cache.manifest['points'],coverage=coverage)
    chosen=np.flatnonzero(np.isin(data.extra['route'],source_ids)&data.extra['supported'])
    rng=np.random.default_rng(12711)
    old=np.sort(rng.choice(data.fit,args.count,replace=False))
    new=np.sort(rng.choice(chosen,args.count,replace=False))
    report=dict(expert_count=len(old),new_count=len(new),epoch=final['epoch'],gain=final['readout_gain'],
                sampling='uniform without replacement from each training source, seed 12711',metrics={})
    truth={}
    for index in new:
        source=sources[data.extra['route'][index]]
        rows,_=read_rows(Path(source['directory']),source['samples_sha256'],True)
        stamp=data.extra['frame'][index]
        row=next(r for r in rows if r['frame']==stamp)
        truth[index]=(elements.frame(row),graph(row['label_pose']))
    for which in ('old','balanced','full'):
        model,cuts=build(args)
        if which!='old':
            stage=final if which=='balanced' else weights(args.output/'fit'/'best.pt')
            if stage['epoch']!=final['epoch']:
                print('A newer best has arrived. Skipping full comparison.',flush=True)
                continue
            cuts=model.restore_scene(stage)
        model.eval()
        prev=validate(model,data,cuts,old)
        scores=SceneScores(data.kinds,cuts)
        for ids,batch in data.batches(new,extra=True):
            pred=forward(model,batch)
            scores.update(pred,batch)
            objects,lanes=decode(model,pred,cuts)
            scores.paint(objects,batch,cuts)
            scores.vectors.update(objects,[truth[index][0] for index in ids])
            for index,layout in zip(ids,lanes):
                scores.graph.update(layout,truth[index][1])
        current=scores.summary()
        report['metrics'][which]=dict(expert_train=prev,additional_train=current)
        for key,values in report['metrics'][which].items():
            print(which,key,round(values['vectors']['macro_f1'],4),round(values['graph']['successor_f1'],4),
                  round(values['space']['classes']['free']['iou'],4),round(values['occupied']['iou'],4),flush=True)
        atomic_json(args.candidate/'training-sample.json',report)


if __name__=='__main__':
    parser=arguments()
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--count',type=int,default=2048)
    parser.set_defaults(extended=True,device='cpu')
    score(parser.parse_args())
