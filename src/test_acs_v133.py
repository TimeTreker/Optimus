"""Real-data contracts on disposable CPU weights."""
from test_acs_v132 import TRIAL,PUBLIC,dataset,chronology,label_hashes,read,save,digest,SEED,attach_packet,PROOF,CONFIG
from targets_acs_v133 import Training,loss_for,EXTRA
from metis_memory_v133 import setup,independent,optimizer,separate
from train_acs_native import restore,serialize,amp
from stream_acs_v133 import audit
from prepare_acs_v133 import DEST
import time,cv2,torch

def main():
    torch.set_num_threads(10)
    cv2.setNumThreads(1)
    PUBLIC.mkdir(exist_ok=True,parents=True)
    m,db,ix=dataset()
    labels=read(TRIAL.parent/'v132/hashes.json')
    assert len(labels)==1798 and all(labels[k]==v for k,v in read(PROOF)['labels'].items())
    updates=[len(chronology(g,db,ix)) for g in ix['groups']]
    entry=db['scale-1063']
    clip=Training(entry,1)
    start=next(i for i in range(len(clip.steps)-4) if clip.rows[i]['valid'] and
        all(any(f.live[:4]) and f.live[4] for f in clip.steps[i:i+2]))
    print('sample',start,flush=True)
    raw,_,_,_,y=clip.training_window(start,start+4)
    attach_packet(entry,raw)
    assert all(not e.depth for f in raw[0] for w in independent(f).writes for e in w.items)
    assert y['voxel'].max()==2 and y['forecast'].max()==2 and y['topology'].max()>0
    print('targets',y['elements'].sum(),flush=True)
    net=setup('cpu')
    opt=optimizer(net,'cpu')
    with amp('cpu'):
        out=net(raw)
        total,terms,counts=loss_for(entry,raw,out,y)
    assert torch.isfinite(total) and all(k in terms for k in EXTRA)
    total.backward()
    info=audit(net)
    assert min(info['blocks'])>0 and all(info['grads'][k]>0 for k in
                  ('local','fusion','evidence','writer','visual','occ','free','road','point','memory','axis','aux'))
    assert all(p.grad is None for p in net.net.planner.parameters())
    torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
    opt.step()
    net.eval()
    with torch.inference_mode():
        r=net(raw)
        # Neither loss-only depth nor as-yet unpublished observations are inputs.
        altered=net((*raw[:3],None))
        assert torch.equal(r['occ'],altered['occ'])
        left=net((raw[0][:2],*raw[1:]))
        state=restore(serialize(left['state']),'cpu')
        assert torch.equal(state.value,left['state'].value)
        right=net((raw[0][2:],*raw[1:]),state)
        for k in ('occ','free','road','dynamic','future','direction','voxel'):
            same=torch.cat([left[k],right[k]])
            torch.testing.assert_close(r[k],same,atol=.0003,rtol=.0003)
        torch.testing.assert_close(r['dynamic']+r['static']+r['unresolved'],r['occ'].sigmoid())
        print('causal split PASS',flush=True)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert labels==label_hashes(ix)
    save(TRIAL/'hashes.json',labels)
    save(PUBLIC/'preflight.json',dict(frames=ix['frames'],groups=len(updates),updates=updates,
         manifest=ix['manifest'],seed=digest(SEED.read_bytes()),params=params,controls=[4,45],
         cfg=CONFIG,extra=EXTRA,trial_counts=counts,grads=info['grads'],time=time.time()))
    print('PASS',params,float(total.detach()),counts,flush=True)

if __name__=='__main__':main()
