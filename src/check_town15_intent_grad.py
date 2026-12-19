"""Same-weight PID P5 test, no optimizer or parameter update. Requires frozen epoch one."""
import torch
import cv2
from pathlib import Path
from acs_native_data import ROOT, read
from acs_native_stream import Clip
from acs_native import loss_terms, objective
from audit_town15_intent import paired
from train_acs_native import setup, amp


def main():
    cv2.setNumThreads(1)
    net, teacher=setup('cpu')
    torch.set_num_threads(12)
    saved=torch.load('/frozen/epoch-001.pt',map_location='cpu',weights_only=True)
    assert saved['stats']['epoch']==1
    net.load_state_dict(saved['model'])
    net.train()
    net.visual.set_grad_checkpointing(False)
    net.writer.checkpoint_writes=False
    e=next(e for e in read(ROOT/'manifest.json')['train'] if e['name']=='scale')
    clip=Clip(e,2,hold=1,drop=True)
    raw,labels,y,ok=clip.window(20,26,True)
    states=[]
    for goals in paired(e):
        torch.manual_seed(102)
        net.zero_grad(set_to_none=True)
        for f in raw[0]:
            f.goal=tuple(goals[f.index])
        with amp('cpu'):
            out=net(raw)
            terms,counts=loss_terms(net,out,y,ok,labels,teacher,clip.hold,False)
            value=objective(terms)
        assert 'plan' not in terms and counts.get('plan',0)==0
        value.backward()
        assert all(p.grad is None for p in net.planner.parameters())
        grad=torch.cat([p.grad.detach().flatten() for p in net.parameters() if p.grad is not None])
        states.append((out['feature'].detach(),out['xy'].detach(),value.item(),grad))
        print(e['tag'],counts,value.item(),grad.norm().item())
        del out,value,terms
    a,b=states
    print('BEV max delta',float((a[0]-b[0]).abs().max()),'xy delta',float((a[1]-b[1]).abs().max()),
          'loss delta',abs(a[2]-b[2]),'gradient max delta',float((a[3]-b[3]).abs().max()))
    assert torch.equal(a[0],b[0]) and not torch.equal(a[1],b[1])
    assert a[2]==b[2] and torch.equal(a[3],b[3])


if __name__=='__main__':
    main()
