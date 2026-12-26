"""Intervention tests. No labels or training state are needed by the predictor."""
from copy import copy
import torch
import cv2
from test_acs_v132 import dataset,attach_packet
from metis_memory_v133 import setup
from acs_v12_labels import Stream


@torch.inference_mode()
def main():
    torch.set_num_threads(7)
    cv2.setNumThreads(1)
    net=setup('cpu').eval()
    e=dataset()[1]['scale-1063']
    clip=Stream(e,0,drop=False,hold=-1,supervise=False)
    raw,*_=clip.window(0,4,False)
    attach_packet(e,raw)
    frames,images,laser,depth=raw
    assert len(laser)>=2 and len(images)>4
    out=net(raw)
    prior=[]
    for f in frames:
        g=copy(f)
        g.local_prior=None
        prior.append(g)
    assert any(f.local_prior is not None for f in frames)
    no_sd=net((prior,images,laser,{}))
    assert torch.equal(no_sd['state'].value,out['state'].value)
    assert torch.equal(no_sd['state'].stamp,out['state'].stamp)
    assert torch.equal(no_sd['direction'],out['direction'])
    print('PASS SD and pose packet cannot write local evidence or change the independent road axis')
    def blank(t):
        return torch.zeros_like(t[0]),t[1]
    missing={i:blank(t) for i,t in laser.items()}
    ablated=net((frames,images,missing,{}))
    assert out['geometry'] and all(torch.equal(t,ablated['geometry'][key]) for key,t in out['geometry'].items())
    assert not torch.equal(out['state'].value,ablated['state'].value)
    print('PASS LiDAR affects memory but cannot change camera-side geometry predictions')
    cutoff=2
    late_images={k:torch.zeros_like(x) if k[0]>=cutoff else x for k,x in images.items()}
    late_scans={k:blank(x) if k>=cutoff else x for k,x in laser.items()}
    changed=net((frames,late_images,late_scans,None))
    for key in ('road','occ','free','static','dynamic','future','elements','links','direction','voxel'):
        assert torch.equal(out[key][:cutoff],changed[key][:cutoff]),key
    assert not torch.equal(out['occ'][cutoff:],changed['occ'][cutoff:])
    print('PASS changing subsequent observations cannot change earlier outputs')


if __name__=='__main__':main()
