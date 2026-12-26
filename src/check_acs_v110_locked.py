"""V1.9 main network with only the trained V1.10 evidence branch attached.
No training, no calibration, no fusion with labels or stored reference masks.
"""
import sys
import torch
from acs_v19 import load_model as original
from acs_v110 import install
from acs_v110_review import Review,PREV,attach,amp,Stream,save,WEB,read
from train_acs_v110 import plans,SNAP,EXIT,atomic,digest


def locked(group,device):
    path=SNAP/f'group-{group:03d}.pt'
    parent=PREV/f'groups/group-{group:03d}.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net,steps,trained=original(parent,True,device)
    s=ck['progress']
    assert s['trained']==trained==10000*group and s['steps']==steps
    assert s['scheme']=='V1.10' and ck['group']==group
    net=install(net,device)
    net.evidence.load_state_dict({k[9:]:t for k,t in ck['model'].items() if k.startswith('evidence.')},strict=True)
    net.ablate=True
    return net.eval(),dict(progress=s,group=group,manifest=ck['manifest'],base_sha=digest(parent.read_bytes()),
                           branch_sha=digest(path.read_bytes()),variant='V1.9 base + V1.10 evidence')


@torch.inference_mode()
def run(quick):
    group=1 if quick else 4
    name='smoke_locked' if quick else 'locked4'
    torch.set_num_threads(5 if quick else 1)
    m,ix,_,_=plans()
    assert not (WEB/name/'complete.json').exists() or quick
    if not quick:
        assert read(WEB/'live.json')['phase']=='done'
    device='cpu' if quick else 'cuda'
    net,meta=locked(group,device)
    assert meta['manifest']==ix['manifest']
    ref=read(WEB/f'ref{group}/complete.json')['results']['overall']
    review=Review(name,group)
    entries={e['tag']:e for e in m['dev']}
    for tag in ix['quick']:
        entry=entries[tag]
        state=None
        for _,_,(raw,_,_,_,labels) in Stream(entry,0).batches(n=10,learn=False):
            if EXIT.exists():raise SystemExit(75)
            attach(entry,raw)
            with amp(device):out=net(raw,state,auxiliary=True)
            state=out['state']
            review.add(out,raw,labels,tag)
            del out
            if quick:
                assert len(review.rows)==10
                print('PASS paired weights, ten input frames')
                return
            save(WEB/'locked-progress.json',dict(frames=len(review.rows)))
    from acs_v110_review import summarize
    assert summarize(review.variants['plain'])==ref
    assert len(review.rows)==904
    assert all(row['counts'].get('roadtp')==base['counts'].get('roadtp')
               for row,base in zip(review.rows,review.ref))
    if EXIT.exists():raise SystemExit(75)
    atomic(SNAP/'locked-004.pt',dict(meta,model=net.state_dict()))
    out=review.finish()
    print('LOCKED',out['overall']['road'],out['overall']['all'])


if __name__=='__main__':
    run('--quick' in sys.argv)
