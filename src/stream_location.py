"""Raw camera/LiDAR to navigation interface smoke test. Never start a planner."""
import sys,threading
import numpy as np
import torch
from align5k import src,OUT,WORK,CKPT,SD,OSM,atomic_json
import build_memory5k as b
from evaluate_memory5k import amp,base_scene,RIG
from sd_temporal_bev import RoadAwareTemporalBEV
from location_service import server,translated
from aligned_temporal_bev import packet,locate

@torch.inference_mode()
def test():
    src.init();b.start_worker()
    torch.set_num_threads(8);torch.backends.mha.set_fastpath_enabled(False)
    scene,cuts=base_scene(CKPT)
    scene.to(memory_format=torch.channels_last).eval()
    scene.encoder.image.cpu_bf16=True
    net=RoadAwareTemporalBEV.from_files(scene,CKPT,WORK/'feedback.pt',SD/'roads.pt')
    use_keys='--keyframes' in sys.argv
    use_vectors='--vectors' in sys.argv or use_keys
    protect='--protect-links' in sys.argv
    stream=net.new_stream(occlusion_aware=True,vector_memory=use_vectors,keyframes=use_keys,protect_links=protect)
    app=server('127.0.0.1',0,OSM)
    thread=threading.Thread(target=app.serve_forever,daemon=True);thread.start()
    endpoint='http://127.0.0.1:'+str(app.server_port)
    log=[]
    poses={c:src.poses(c) for c in (0,16)}
    for i in [*range(8),*range(68,80),*range(1634,1649)]:
        pose=poses[i//100][i%100]
        step=b.steps[i] if i not in (68,1634) else np.zeros(4,'f4')
        ids=np.array([i]);data=b.data
        inds=np.stack((data.previous[ids],ids),axis=1)
        gnss=translated(*pose[:2],(3.,4.))
        with amp('cpu'):
            out=net.step(stream,step,data.take('rgb',inds),data.take('lidar',inds),
                     data.take('motion',ids),data.take('returns',ids).float(),calibration=scene.encoder.camera_parameters(RIG),
                     roads=src.nav.local(*gnss,pose[2]))
        topology=out['navigation_topology']
        if use_vectors:assert all('sigma_m' in l for l in stream.topology['lanes'])
        if use_keys:assert all('keys' in l and '_slot' not in l for l in stream.topology['lanes'])
        if protect:assert len(stream.before['successors'])==len(stream.topology['successors'])
        assert out['navigation_hint']['source'] in ('navigation_only','expired')
        assert 'navigation_hint' not in topology
        assert 'roads' not in topology and all(x['source'] in ('sensor','history') for x in topology['lanes'])
        msg=packet(out,'t15-stream',i,i*.1,gnss,pose[2],step)
        reply=locate(endpoint,msg,timeout=1.)
        assert reply['decision']!='fallback' and reply['navigation_fix']['frame']==i
        assert all(edge['age']>=0 for edge in topology['successors'])
        log.append([i,len(topology['lanes']),len(topology['successors']),reply['decision'],len(out['observation_map'].lanes)])
    app.shutdown();thread.join();app.server_close()
    assert locate(endpoint,msg,timeout=.1)['decision']=='fallback'
    print(log,flush=True)
    assert any(row[1] and row[2] for row in log)
    atomic_json(OUT/('stream_links.json' if protect else 'stream.json'),dict(frames=log,unavailable_fallback=True))
if __name__=='__main__':test()
