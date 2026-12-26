"""Independent 10-frame BPTT graphs on CUDA streams, same weights and reduction."""
from concurrent.futures import ThreadPoolExecutor
import time
import gc
import torch
from train_acs_v12 import (base,config,setup,Stream,train_terms,WEB,ROOT,
                           save,read,encode_images)


def compare(retain=False):
    torch.cuda.set_per_process_memory_fraction(.86)
    manifest,_=config()
    net,teacher,surface=setup('cuda')
    net.load_state_dict(torch.load(ROOT/'start.pt',map_location='cpu',weights_only=True)['model'])
    net.writer.fast=True
    params=list(net.parameters())
    jobs=[]
    for name in ('scale-0','expert-312','scale-1063'):
        clip=Stream(next(e for e in manifest['train'] if e['tag']==name),1,hold=-1,drop=False)
        for offset in (10,20):
            jobs.append((clip,clip.window(offset,offset+10,True)))
    streams=[torch.cuda.Stream() for _ in range(3)]
    torch.cuda.synchronize()

    def worker(k,index):
        if (ROOT/'yield-request').exists():
            raise SystemExit(75)
        stream=streams[k]
        clip,(raw,aux,y,ok,l)=jobs[index]
        with torch.cuda.stream(stream):
            with torch.no_grad(),base.amp('cuda'):
                dense=encode_images(teacher,aux[0],'cuda')
            with base.amp('cuda'):
                out=net(raw,auxiliary=True)
                _,cnt,cost=train_terms(net,out,raw,aux,y,ok,clip.e['name']=='expert',clip.hold,teacher,surface,l,dense)
            gradients=torch.autograd.grad(cost,params,allow_unused=True)
            g=torch.cat([torch.zeros_like(p).flatten() if v is None else v.flatten()
                         for p,v in zip(params,gradients)])
            loss=float(cost.detach())
            stamps=out['stamp'].cpu()
            stream.synchronize()
            return g,loss,cnt,stamps

    def run(pool,n):
        # Every worker starts at a fresh independent boundary for this benchmark.
        # Same six windows in every arm. Activation recompute keeps memory bounded.
        net.visual.set_grad_checkpointing(n>1)
        net.writer.checkpoint_writes=n>1 and not retain
        torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        values=[]
        total=None
        for start in range(0,6,n):
            futures=[pool.submit(worker,k,(start+k)*2%6+(start+k)//3) for k in range(n)]
            for f in futures:
                g,loss,cnt,stamp=f.result()
                values.append((loss,cnt,stamp))
                total=g.clone() if total is None else total.add_(g)
            torch.cuda.synchronize()
        return dict(seconds=time.perf_counter()-begin,workers=n,peak_mib=torch.cuda.max_memory_allocated()//2**20,
                    frames=60),total,values

    results=[]
    with ThreadPoolExecutor(3) as pool:
        net.visual.set_grad_checkpointing(False)
        net.writer.checkpoint_writes=False
        pool.submit(worker,0,0).result()
        for n in (1,2,3,1):
            try:
                info,g,items=run(pool,n)
                if not results:
                    ref,first=g.clone(),items
                info.update(cosine=float(torch.nn.functional.cosine_similarity(g,ref,dim=0)),
                            same=all(b==e and torch.equal(c,f) for (a,b,c),(d,e,f) in zip(first,items)),
                            delta=max(abs(a-d) for (a,b,c),(d,e,f) in zip(first,items)))
                info['fps']=60/info['seconds']
                print(info)
                results.append(info)
                del g
            except (torch.cuda.OutOfMemoryError,RuntimeError) as exc:
                print('worker trial',n,str(exc)[:350])
                results.append(dict(workers=n,error=str(exc)[:350]))
                if n==1:
                    raise
                # Join all workers after a failed trial before changing modes.
                pool.shutdown(wait=True)
                pool=ThreadPoolExecutor(3)
            gc.collect()
            torch.cuda.empty_cache()
            save(WEB/('workers-keep.json' if retain else 'workers.json'),results)


if __name__=='__main__':
    import sys
    compare('--keep' in sys.argv)
