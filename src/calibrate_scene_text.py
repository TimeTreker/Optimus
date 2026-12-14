"""Estimate a road-text score cutoff on expert training frames only."""
import numpy as np
import torch
from town15_fit_cache import atomic_json
from town15_scene_targets import arguments
from train_bev_vectors import metrics
from train_temporal_scene import build, weights, digest, SceneBatches

KIND='stop_slow_marking'
CUTS=(.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.925,.95,.975,.99,.995,.999)


@torch.inference_mode()
def observe(model, data, indices):
    model.eval()
    predicted,truth=[],[]
    with data.cache.reference_path.open('rb') as stream:
        for ids,batch in data.batches(indices):
            shared,detail=model.encoder.align_bev_history(batch['bev'],batch['detail'],batch['motion'],
                                                          use_odometry_prior=model.prior)
            joint=torch.cat((shared,torch.nn.functional.avg_pool2d(detail,2)),1)
            scores=model.traffic.vector(detail,shared+model.traffic.fusion(joint))[KIND]
            predicted.extend(model.traffic.vector.decode({KIND:scores},{KIND:min(CUTS)}))
            truth.extend([[v for v in row if v['kind']==KIND] for row in data.cache.references(ids,stream)])
    return predicted,truth


def score_table(predicted,truth):
    return {cut:metrics(predicted,truth,{KIND:cut},kinds=(KIND,),match_m=.5)[0][KIND] for cut in CUTS}


def estimate(model, data, default):
    eligible = data.fit
    indices = np.sort(np.random.default_rng(7104).choice(eligible,min(8192,len(eligible)),replace=False))
    if len(np.intersect1d(indices,data.validation)):
        raise ValueError('Unclean calibration split')
    development = score_table(*observe(model,data,indices))
    best = max(CUTS,key=lambda t:(development[t]['f1'],-abs(t-default)))
    if development[best]['targets'] < 25 or development[best]['f1'] < development[default]['f1']+.005:
        best=default
    return best,development


def audit(args):
    torch.set_num_threads(10)
    data=SceneBatches(args)
    model,cuts=build(args)
    path=args.output/'warmup'/'best.pt'
    model.load_state_dict(weights(path)['model'])
    base=cuts[KIND]
    selected,calibration=estimate(model,data,base)
    print('selected',selected,calibration[base],calibration[selected],flush=True)
    validation=observe(model,data,data.validation)
    summary={str(cut):metrics(*validation,{KIND:cut},kinds=(KIND,),match_m=.5)[0][KIND] for cut in (base,selected)}
    print('validation',summary,flush=True)
    atomic_json(args.output/'warmup'/'text-audit.json',dict(checkpoint=digest(path),baseline=base,
           selected=selected,source='8192 randomly sampled expert training timestamps',training=calibration,
           validation=summary))


if __name__=='__main__':
    parser=arguments()
    parser.set_defaults(extended=False,device='cpu')
    audit(parser.parse_args())
