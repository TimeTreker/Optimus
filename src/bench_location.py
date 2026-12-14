"""In-container one-core benchmark of /locate including loopback and compact input."""
import json,base64,time,threading,os,subprocess,sys
import http.client
from pathlib import Path
import numpy as np
from check_location import init,src,load_clip,b,TopologyMemory,pack_topology,translated,OUT,OSM,atomic_json
from location_service import LocationService,server,match_graph
from nav_service import Mission

def bench():
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    subprocess.run([sys.executable,'-c',
        'import sys,location_service as l; s=l.server("127.0.0.1",0,"/maps/Town15-navigation.osm"); assert "torch" not in sys.modules; s.server_close()'],check=True)
    init()
    instance=server('127.0.0.1',0,OSM)
    thread=threading.Thread(target=instance.serve_forever,daemon=True)
    thread.start()
    def post(msg,expected=200):
        data=json.dumps(msg,separators=(',',':')).encode()
        t=time.perf_counter_ns()
        client=http.client.HTTPConnection('127.0.0.1',instance.server_port,timeout=3.)
        client.request('POST','/locate',data,{'Content-Type':'application/json'})
        r=client.getresponse()
        body=json.loads(r.read());client.close()
        assert r.status==expected,(r.status,body)
        return body,(time.perf_counter_ns()-t)*1.e-6,len(data)
    times=[];roundtrip=[];sizes=[];changes=0
    node=LocationService(src.nav)
    for c in range(0,50,5):
        raw=load_clip(c);poses=src.poses(c)
        memory=TopologyMemory(b.meta['cuts'])
        for j,(obs,graph) in enumerate(raw):
            i=c*100+j
            evidence=src.evidence[i].astype('f4')
            step=b.steps[i].tolist()
            prior=memory.read(step,[],evidence,graph)
            memory.update(prior,[],graph)
            topology=pack_topology(memory.topology,evidence)
            lat,lon=translated(*poses[j][:2],(3.,4.))
            msg=dict(mission_id=str(c),frame=i,sim_time_s=j*.1,latitude=lat,longitude=lon,
                     compass_rad=poses[j][2],step=step,memory_topology=topology)
            t=time.perf_counter_ns()
            resp=node.observe(**msg)
            times.append((time.perf_counter_ns()-t)*1.e-6)
            changes+=int(resp['decision']=='move')
            data=dict(topology)
            grid=data.pop('surface')
            data['surface_u8']=base64.b64encode(np.rint(grid*255).clip(0,255).astype('u1').tobytes()).decode()
            packet=dict(msg,memory_topology=data)
            h,elapsed,size=post(packet)
            roundtrip.append(elapsed);sizes.append(size)
            assert h['navigation_fix']['frame']==i and np.isfinite(h['correction_east_north_m']).all()
    assert changes>0 and len(times)==1000
    post(packet,400)
    # Make sure a navigation fix is a valid drop-in input; no route or control is run.
    class Echo:
        def update(self,lat,lon):return dict(echo=[lat,lon])
    mission=Mission(dict(anchors=[dict(latitude=lat,longitude=lon)]*2))
    mission.id=str(c);mission.navigator=Echo()
    fix=h['navigation_fix']
    assert mission.observe(fix)['echo']==[fix['latitude'],fix['longitude']]
    for opts in [dict(sd_available=False),dict(gnss_accuracy_m=.25),dict(memory_topology=None)]:
        f,_,_=post(dict(packet,mission_id='new'+next(iter(opts)),**opts))
        assert f['decision']=='off' and f['raw_gnss']==[f['navigation_fix']['latitude'],f['navigation_fix']['longitude']]
    instance.shutdown();thread.join();instance.server_close()
    def distribution(a):
        return {str(p):round(float(np.percentile(a,p)),4) for p in (50,95,99,100)}
    result=dict(samples=len(times),single_cpu=cpu,core_ms=distribution(times),http_ms=distribution(roundtrip),
                request_bytes=distribution(sizes),corrected=changes,torch_in_server=False)
    atomic_json(OUT/'benchmark.json',result)
    print(result,flush=True)
