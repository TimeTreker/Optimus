"""Choose task weight interpolation on the development split, never on the six locked sites."""
from copy import deepcopy
import numpy as np
import torch
from town15_fit_cache import atomic_json
from town15_scene_targets import arguments,read
from train_temporal_scene import build,weights,selection,regression,SceneBatches,validate


def mix(model,start,finish,cuts,gain):
    # Newly trained pixel/occupancy/topology decoders keep their fitted weights.
    # A residual scale allows a shared traffic trunk to retain legacy geometric readouts.
    proposal = dict(finish['model'])
    for key,tensor in proposal.items():
        if key.startswith(('encoder.history_match.','traffic.vector.','traffic.graph.')) and tensor.is_floating_point():
            proposal[key] = torch.lerp(start[key], tensor, gain)
    model.load_state_dict(proposal)
    model.traffic.readout_gain = gain
    return {key:((1.-gain)*value+gain*finish['thresholds'][key]) for key,value in cuts.items()}


def main(args):
    torch.set_num_threads(args.threads)
    data = SceneBatches(args)
    model,cuts=build(args)
    base=deepcopy(model.state_dict())
    fit=args.output/'fit'
    checkpoint=weights(fit/'best.pt')
    reference=read(fit/'progress.json')['initial']
    report=dict(epoch=checkpoint['epoch'],candidates=[],reference=reference)
    folder=args.output/('balance-'+str(checkpoint['epoch']))
    folder.mkdir(exist_ok=True)
    prior=None
    for gain in (1.,.5,.25,.125,.0625,0.):
        chosen=mix(model,base,checkpoint,cuts,gain)
        result=validate(model,data,chosen,data.validation)
        drift=regression(result,reference)
        retained=max(drift.values())<=.01
        paint=result['painted_stop']['positive_recall']
        balance=selection(result)
        row=dict(gain=gain,summary=result,retained=retained,drop=drift,score=balance,thresholds=chosen)
        report['candidates'].append(row)
        rank=(retained,paint>=reference['painted_stop']['positive_recall'],balance+.05*paint)
        print('gain',gain,'retains',retained,'score',round(balance,4),'paint',paint,
              'vector',round(result['vectors']['macro_f1'],4),'graph',round(result['graph']['successor_f1'],4),flush=True)
        if prior is None or rank>prior:
            prior=rank
            report['selected']=len(report['candidates'])-1
            state=dict(checkpoint,model=model.state_dict(),readout_gain=gain,thresholds=chosen)
            torch.save(state,folder/'best.tmp')
            (folder/'best.tmp').replace(folder/'best.pt')
        atomic_json(folder/'progress.json',report)
    atomic_json(folder/'report.json',report)


if __name__=='__main__':
    parser=arguments()
    parser.add_argument('--threads',type=int,default=12)
    parser.set_defaults(extended=True,device='cpu')
    main(parser.parse_args())
