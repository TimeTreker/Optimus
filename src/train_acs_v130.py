"""Single traversal of the original interleaved schedule, all paired heads."""
from pathlib import Path
from time import time
import sys,torch,numpy as np
from train_acs_v16_full import SNAP,LAST,atomic,EXIT
from prepare_acs_v130 import plans,CACHE,cache,WEB,ROOT,read,save,digest
from acs_v130 import Independent,LR,VERSIONS,K,NAMES

def identity():
    ix=read(CACHE/'index.json')
    for n,s in ix['version'].items():assert digest(Path(n).read_bytes())==s
    return {n:digest(Path(n).read_bytes()) for n in ('acs_v130.py','train_acs_v130.py',str(CACHE/'index.json'),str(ROOT/'holdout/lock.json'))}


def load(tag,info,device):
    assert info['group']>0 and info['tag']==tag
    block=cache(info)
    ids=block['offsets']
    late=np.repeat(block['late'],np.diff(ids))
    return ids,[torch.from_numpy(a).to(device) for a in [block['x'].astype('f4'),block['y'],late]]


def update(net,opt,batches):
    opt.zero_grad(set_to_none=True)
    terms=[net.objective(*batch) for batch in batches if len(batch[0])]
    if not terms:return None
    u=torch.stack(terms).mean(0)
    u.sum().backward()
    with torch.no_grad():
        norms=torch.stack([w.grad.square().flatten(1).sum(1) for w in net.params]).sum(0).sqrt()
        assert norms.isfinite().all() and u.isfinite().all()
        for w in net.params:w.grad.div_(norms.clamp_min(1.)[:,None,None])
    opt.step()
    return u.detach().cpu().numpy()


def train(device):
    torch.set_num_threads(5)
    if device=='cuda':torch.set_float32_matmul_precision('high')
    ix=read(CACHE/'index.json')
    _,_,groups,plan=plans()
    assert ix['counts']['frames']==40000 and read(WEB/'paired-test.json')['passed']
    version=identity()
    net=Independent().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01,fused=device=='cuda')
    SNAP.mkdir(exist_ok=True)
    start=time()
    progress=dict(phase='train',device=device,trained=0,steps=0,groups=[],slot=0,
        variants=NAMES,params=sum(p.numel() for p in net.parameters())//K,counts=ix['counts'],
        sums=[0.]*K,updates=0,elapsed=0.,curve=[])
    if LAST.exists():
        ck=torch.load(LAST,map_location=device,weights_only=True)
        assert ck['identity']==version
        net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
        progress=ck['progress']
        progress.update(device=device,phase='train')
        for group in opt.param_groups:
            group['fused']=device=='cuda'
            for p in group['params']:
                if p in opt.state:opt.state[p]['step']=opt.state[p]['step'].to(device if device=='cuda' else 'cpu')
    elapsed=progress['elapsed']
    def report(save_weights=False):
        progress.update(elapsed=elapsed+time()-start,updated=time())
        if save_weights:atomic(LAST,dict(identity=version,progress=progress,net=net.state_dict(),opt=opt.state_dict()))
        save(WEB/'live.json',progress)
    report()
    for group in range(len(progress['groups']),4):
        bank={}
        for pair in plan[group]:
            for _,e,ep,a,b in pair:
                if a:continue
                tag=e['tag'];info=ix['items'][tag]
                assert info['epoch']==ep and info['group']==group+1 and e['sha']==info['sha']
                bank[tag]=load(tag,info,device)
        for pair in plan[group][progress['slot']:]:
            if EXIT.exists():report(True);raise SystemExit(75)
            batches=[]
            for _,e,_,a,b in pair:
                ix0,items=bank[e['tag']]
                batches.append([z[ix0[a]:ix0[b]] for z in items])
                progress['trained']+=b-a
            loss=update(net,opt,batches)
            if loss is not None:
                progress['sums']=(np.array(progress['sums'])+loss).tolist()
                progress['updates']+=1
                progress['steps']+=1
                if progress['steps']%8==0:progress['curve'].append([progress['steps'],*loss.tolist()])
            progress['slot']+=1
            if progress['slot']%32==0:report(progress['slot']%128==0)
        assert progress['trained']==(group+1)*10000
        row=dict(group=group+1,frames=progress['trained'],updates=progress['updates'],
            losses=[v/progress['updates'] for v in progress['sums']])
        progress['groups'].append(row)
        progress.update(slot=0,updates=0,sums=[0.]*K)
        atomic(SNAP/f'group-{group+1:03d}.pt',dict(identity=version,net=net.state_dict(),row=row))
        report(True)
        print('GROUP',row,flush=True)
    progress.update(phase='trained',peak_mib=torch.cuda.max_memory_allocated()//2**20 if device=='cuda' else 0)
    report(True)


if __name__=='__main__':train(sys.argv[1])
