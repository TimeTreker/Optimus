"""Paired causal readout ablations on the fixed development junction only."""
from collections import Counter
import json
from pathlib import Path
import torch
from metis_inference import load_checkpoint
from metis_joint_data import Sensors, Clip, splits
from train_metis_joint import graph_stats
from evaluate_metis_detail import get_truth, short_report, source, RUN, OUT
from town15_fit_cache import atomic_json


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    tag = 'dev-308'
    spec = json.loads((RUN/'experiment.json').read_text())
    net,step = load_checkpoint(RUN/'paired.pt')
    assert spec['end']==step and net.detail_fusion is not None
    rec = next(r for r in source() if r['tag']==tag)
    entry = next(e for e in splits()[1] if e['tag']==tag)
    clip = Clip(entry,Sensors(),inputs_only=True)
    begin = rec['start']
    end = begin+rec['count']
    seq = [(i,clip.batch(i,min(end,i+8),'cpu')) for i in range(begin-4,end,8)]
    branch = net.detail_fusion
    result = {}
    reference = None
    for mode in ('normal','noHigh','unitGates','noBranch'):
        hook = None
        net.detail_fusion = branch
        if mode=='noBranch':
            net.detail_fusion = None
        elif mode in ('noHigh','unitGates'):
            target = branch.high if mode=='noHigh' else branch.gate
            hook = target.register_forward_hook(lambda layer,args,out:torch.zeros_like(out))
        memory = None
        sums = Counter()
        logits = []
        for start,batch in seq:
            out = net(batch,memory)
            memory = out['memory']
            lanes = out['fused']['traffic']['lanes']
            first = max(begin-start,0)
            logits.append(lanes['center'][first:])
            for i in range(first,len(lanes['center'])):
                j = start+i
                truth = get_truth(entry,clip.rows[j]['frame'],j)
                sums.update(graph_stats(net.scene.traffic.graph.decode(lanes,i),truth))
        if hook is not None:
            hook.remove()
        current = torch.cat(logits)
        if mode=='normal':
            reference = current
        delta = (current-reference).norm(dim=-1)
        item = dict(short_report(sums),meanShift=float(delta.mean()),maxShift=float(delta.max()))
        assert item['frames']==24 and torch.isfinite(delta).all()
        result[mode] = item
        print(mode,item,flush=True)
    audit = dict(arm=spec['arm'],step=step,tag=tag,results=result)
    atomic_json(OUT/'ablation.json',audit)
    atomic_json(Path('/publish/progress.json'),audit)


if __name__=='__main__':
    run()
