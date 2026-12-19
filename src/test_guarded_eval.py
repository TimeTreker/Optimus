"""Small real recording test for complete registration, geometry and forecast-free recurrence."""
import base64
import gzip
import json
import numpy as np
from pathlib import Path
import torch
from tempfile import TemporaryDirectory
from unittest.mock import patch

import score_metis_query as score
from guarded_probes import reproject
from metis_joint_data import CAMERAS,RIG


@torch.inference_mode()
def smoke():
    torch.set_num_threads(3)
    net,step=score.load_checkpoint(Path('/joint/latest.pt'))
    assert net.scene.encoder.camera_lift.keep_view_context
    e=next(e for e in score.splits()[1] if e['tag']=='dev-308')
    sensor=score.Sensors()
    clip=score.Clip(e,sensor,inputs_only=True)
    x=clip.batch(0,8,'cpu')
    nominal=[RIG[k]['mount']['yaw_deg'] for k in CAMERAS]
    reference=reproject(x,np.tile(nominal,(len(x['rgb']),1)))
    for k in ('wide','native'):
        assert torch.equal(reference[k],x[k]), (k,(reference[k]!=x[k]).sum().item())
    shifted=reproject(x,np.tile(np.array(nominal)+[1,-1,1,-1],(len(x['rgb']),1)))
    assert not torch.equal(shifted['wide'],x['wide'])
    assert not torch.equal(shifted['native'],x['native'])
    assert torch.equal(shifted['lidar'],x['lidar'])
    out=net(x)
    alt=net(reference)
    for key in ('direct','fused'):
        a=out[key]['traffic']['lanes']
        b=alt[key]['traffic']['lanes']
        assert torch.equal(a['center'],b['center'])
    g=score.without_map_read(net,x,out)
    assert torch.equal(g['edges'],b['edges']) and torch.equal(g['presence'],b['presence'])
    clip.size=16
    with TemporaryDirectory() as tmp,patch.multiple(score,create=True,net=net,sensor=sensor,
            PUB=Path(tmp),signature='test',label='guarded'),patch.object(score,'Clip',return_value=clip):
        d=Path(tmp)/'guarded'
        d.mkdir()
        result=score.process_clip(e)
        with gzip.open(d/(e['tag']+'.json.gz'),'rt') as f:
            rows=json.load(f)['rows']
        assert len(rows)==16
        for row in rows:
            assert len(base64.b64decode(row['writing']))==4096
            assert row['without_read']['ids']==row['fused']['ids']
            assert row['fused']['ids']==row['clean']['ids'] or row['index']>=7
            assert len(row['final_yaw']['aligned'])==4
            assert row['feature']['slam']['bias']==0
            assert len(base64.b64decode(row['feature']['slam']['layer']))==3072
            if row['index']<4:
                assert row['relocated']==row['slam']
            if row['index']==0:
                assert row['slam']==row['fused']
        print('pose',[(k,sum(r['feature'][k]['used'] for r in rows)) for k in ('slam','slip','relocated')])
        print('passed',step,{k:(c['frames'],c['true_edges']) for k,c in result['counts'].items()})


if __name__=='__main__':
    smoke()
