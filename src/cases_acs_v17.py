"""Read-only CPU rerun of two short selected cases. Preserve complete causal history."""
import cv2
from collections import Counter
import torch
from acs_v16 import load_model,attach,ROOT,WEB,read
from acs_v16_display import pack,context
from acs_v17_review import heading,angles
from acs_staged_review import camera_files
from acs_staged import amp,save
from acs_v12_labels import Stream


@torch.inference_mode()
def export(tag,first,end):
    torch.set_num_threads(12)
    cv2.setNumThreads(1)
    e=next(e for e in read(ROOT/'manifest.json')['dev'] if e['tag']==tag)
    outdir=WEB/'cases'
    outdir.mkdir(exist_ok=True)
    nets=[load_model(ROOT/f'groups/group-{g:03d}.pt',True) for g in (3,4)]
    assert [n for _,_,n in nets]==[30000,40000]
    scores=[{r['index']:r for r in read(WEB/f'group-{g:03d}-frames.json') if r['tag']==tag}
            for g in (3,4)]
    states=[None,None]
    results=[[],[]]
    diff=Counter()
    clip=Stream(e,0)
    for a,b,batch in clip.batches(n=10,learn=False):
        raw,_,_,_,labels=batch
        attach(e,raw)
        for j,(net,_,_) in enumerate(nets):
            with amp('cpu'):
                out=net(raw,states[j],auxiliary=True)
            states[j]=out['state']
            if b<=first:
                continue
            fixed=net.lanes.geometry(out['tile'],labels['slot'])['xy'].numpy()
            rows=pack(net,out,labels,raw,clip,False)
            for k,(r,f) in enumerate(zip(rows,raw[0])):
                if not first<=f.index<end:
                    continue
                gt=scores[j][f.index]
                assert gt['frame']==f.frame
                r['official']=gt['stats'].get('half')
                for key in ('half','matches','proposals'):
                    diff[key]+=int(gt['stats'].get(key)!=r['stats'].get(key))
                if labels['valid'][k,0]:
                    mask=labels['mask'][k].numpy()
                    c=Counter()
                    angles(c,fixed[k,mask],labels['centers'][k].numpy()[mask])
                    r['angle']=heading(c)['fixed']['mae']
                if j:
                    camera_files(clip,f)
                    r.update(speed=f.ego[0]*12,truth=labels['centers'][k,labels['mask'][k]].numpy().round(3).tolist(),
                             prior=context(f))
                results[j].append(r)
            del out
        print(tag,b,flush=True)
        if b>=end:
            break
    assert len(results[0])==len(results[1])==end-first
    changes=[(x['frame'],x['stats'].get('half'),y['stats'].get('half'),x['official'],y['official'])
             for x,y in zip(*results) if x['stats'].get('half')!=y['stats'].get('half')]
    print('COMPARISON',tag,diff,changes)
    save(outdir/(tag+'.json'),dict(tag=tag,step=nets[1][1],group=4,trained=40000,
         base=results[0],rows=results[1],differences=dict(diff)))


if __name__=='__main__':
    import sys
    tag=sys.argv[1]
    export(tag,*{'dev-691':(0,20),'dev-212':(12,90)}[tag])
