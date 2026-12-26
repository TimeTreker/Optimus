"""V1.10: data parity, point causality, masks, finite gradients and save/reload."""
from types import SimpleNamespace
import torch
from acs_v110 import Perception,pillars,losses,setup,optimizer,weights,RATES,install
from acs_v110_review import PREV,read,save,WEB,ROOT
from acs_v110_evidence import current_scan
from acs_v19 import load_model
from acs_v17 import schedule
from acs_shards import grouped_order,validate
from acs_v16 import inputs
from acs_staged import protocol,amp
from acs_road_metrics import check


def verify():
    torch.set_num_threads(4)
    check()
    torch.manual_seed(42)
    m,_=protocol()
    inputs()
    ix=validate(m,read(WEB/'groups-10k.json'))
    jobs,groups=grouped_order(m,ix,1)
    baseline=read(PREV/'web/checks.json')
    assert baseline==read(WEB/'schedule.json')
    assert m['locked']==6 and ix==read(PREV/'web/groups-10k.json')
    assert len(read(WEB/'training-distribution.json'))==4
    for i,g in enumerate(groups[:4]):
        seq=schedule(jobs[:g['clips']],ix['seed']+g['id'])
        jobs=jobs[g['clips']:]
        assert sum(b-a for pair in seq for _,e,epoch,a,b in pair)==10000
        assert len(seq)==baseline['groups'][i]['pairs']
        assert [x[1]['tag'] for x in seq[-1]]==baseline['groups'][i]['final']
    assert weights()['link']==read(PREV/'web/live.json')['loss_weights']['link']
    assert 'plan' not in weights() and 'vehicle' not in weights()
    f=SimpleNamespace(index=1,cap=900,deadline=1050,pose=(.4,0.,0.),writes=[])
    e=SimpleNamespace(source=4,index=1,cap=900,pose=(0.,0.,0.))
    point=torch.tensor([[.01,.01,.30,.1,.0,.0,.02],[.01,.01,.45,.3,.0,.0,.02]])
    points={1:(torch.linspace(-1,1,256).reshape(2,128),point,torch.tensor([0,0]))}
    x=torch.zeros(1,20000,128)
    assert current_scan(f) is None
    assert not pillars([f],points,x)[0].any()
    f.writes=[SimpleNamespace(items=[e],cutoff=950,published=1051)]
    assert current_scan(f) is None
    f.writes[0].published=1000
    geom,emb=pillars([f],points,x)
    t=50*100+50
    assert geom[0,t,0]==1 and abs(geom[0,t,4]-.45)<1.e-5
    assert geom[0,:,0].sum()==1
    out=dict(surface=torch.randn(1,20000,4),feature=x,chart=torch.randn(1,20000,3),
        points=points,confidence=torch.zeros(1,20000),observed=x[...,0]>0,history=x[...,0]>0)
    head=Perception()
    with amp('cpu'):pred=head(out,[f])
    points[2]=(torch.randn(2,128),point*20,torch.tensor([9,9]))
    with amp('cpu'):future=head(out,[f])
    assert torch.equal(pred['surface'],future['surface'])
    assert torch.equal(pred['chart'][...,[0,2]],out['chart'][...,[0,2]])
    far=pred['occ'].abs()>1.e-5
    assert torch.equal(pred['surface'].argmax(-1)[far]==2,pred['occ'][far]>0)
    labels=dict(state=torch.randint(4,(1,1,20000)),maps=torch.randint(2,(1,20000,4)),
                valid=torch.ones(1,1,dtype=torch.bool))
    available=torch.ones(1,dtype=torch.bool)
    loss=sum(losses(pred,labels,available).values())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert head.pillar[1].weight.grad.norm()>0 and head.gate.weight.grad.norm()>0
    labels['state'].zero_()
    assert torch.isfinite(sum(losses(pred,labels,available).values()))
    ref,_,_=load_model(PREV/'groups/group-003.pt',True,'cpu')
    ref=install(ref,'cpu')
    opt=optimizer(ref,'cpu')
    assert {g['name']:g['lr'] for g in opt.param_groups}==RATES
    assert len({id(p) for g in opt.param_groups for p in g['params']})==sum(p.requires_grad for p in ref.parameters())
    from train_acs_v110 import plans
    save(WEB/'checks.json',dict(baseline,rates=RATES))
    plans()
    print('PASS schedule, locked sites, point time and odometry, no future, native gradient, road invariance, optimizer')


if __name__=='__main__':verify()
