"""Small CPU replay check. Nothing from this test is published to the development site."""
import gzip
import base64
import numpy as np
import json
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

import torch
import score_metis_query as score
from score_camera_calibration import ROOT, combine, legacy_capture, new_diagnostics, simulated


@torch.inference_mode()
def smoke():
    torch.set_num_threads(3)
    sensor=score.Sensors()
    e=next(e for e in score.splits()[1] if e['tag']=='dev-308')
    clip=score.Clip(e,sensor,inputs_only=True)
    clip.size=16
    for name,root in [('camera',Path('/isolated')),('context',ROOT)]:
        model,step=score.load_checkpoint(root/'latest.pt')
        assert model.scene.encoder.camera_lift.keep_view_context==(name=='context')
        x=clip.batch(0,8,'cpu')
        full=model(x)
        no_read=score.without_map_read(model,x,full)
        assert full['camera']['mass'][0].count_nonzero()==0
        assert full['camera']['mass'][1:].sum()>0
        model.camera_map.read_enabled=False
        alt=model(x)
        model.camera_map.read_enabled=True
        assert torch.equal(full['memory'],alt['memory'])
        for k in ('center','edges','presence'):
            assert torch.equal(full['direct']['traffic']['lanes'][k],alt['direct']['traffic']['lanes'][k])
            torch.testing.assert_close(no_read[k],alt['fused']['traffic']['lanes'][k],rtol=0,atol=0)
        with TemporaryDirectory() as tmp,patch.multiple(score,create=True,net=model,sensor=sensor,
                PUB=Path(tmp),signature='test',label=name),patch.object(score,'Clip',return_value=clip):
            d=Path(tmp)/name
            d.mkdir()
            result=score.process_clip(e)
            with gzip.open(d/(e['tag']+'.json.gz'),'rt') as f:
                rows=json.load(f)['rows']
            assert len(rows)==16 and 'without_read' in rows[-1]
            for row in rows:
                slots=np.frombuffer(base64.b64decode(row['trace']),np.uint8).reshape(4,32,32,11)
                assert (slots[:,:,:,9]<255).any()
                mass=np.frombuffer(base64.b64decode(row['mass']),np.uint8).reshape(4,32,32)
                assert (np.abs(slots[:,:,:,:9].astype(int).sum(-1)-mass)<=5).all()
                assert (mass[slots[:,:,:,9]==255]==0).all()
            assert combine([result])[name]['yaw']['n']==64
            assert not any(rows[0]['active'][0]) and all(rows[-1]['active'][0])
            print('checked',name,step,len(rows),combine([result])[name]['yaw'],flush=True)


if __name__=='__main__':
    smoke()
