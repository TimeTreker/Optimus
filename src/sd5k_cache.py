"""Cache independent sensor probabilities, never map labels or a rendered route."""
from memory5k_inputs import *
SD=Path('/sd')

@torch.inference_mode()
def main():
    torch.set_num_threads(16)
    torch.backends.mha.set_fastpath_enabled(False)
    meta=read(WORK/'observations.json')
    assert meta['manifest']==digest(ROOT/'samples.json') and meta['checkpoint']==digest(CKPT)
    data=Frames('cpu')
    scene,_=base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    start=time.monotonic()
    for idx in chunks(ALL,20):
        batch={k:data.take(k,idx) for k in ('motion','returns')}
        out=data.fusion(scene,idx,batch)
        free=out['space'].float().softmax(1)
        road=out['traffic']['topology'][:,:1].float().sigmoid()
        if idx[0]==0:
            print('free, road',free.shape,road.shape,flush=True)
            a=np.lib.format.open_memmap(SD/'evidence.npy',mode='w+',dtype='f2',shape=(N,5,*free.shape[2:]))
        road=torch.nn.functional.interpolate(road,size=free.shape[2:],mode='bilinear',align_corners=False)
        a[idx]=torch.cat([free,road],1).numpy()
        if (idx[-1]+1)%500==0:print(idx[-1]+1,round(time.monotonic()-start,1),flush=True)
    a.flush()
    atomic_json(SD/'cache.json',dict(meta=meta,sha=digest(SD/'evidence.npy')))
if __name__=='__main__':main()
