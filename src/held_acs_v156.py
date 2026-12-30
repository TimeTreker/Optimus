"""Export comparison plots for independent recordings, never for input to the model."""
from pathlib import Path
import shutil
import numpy as np
from data_acs_v156 import OUT,WEB,fresh,MODELS,read,N
from route_acs_v153 import atomic
from evaluate_acs_v156 import score


def run():
    table={}
    regular=[]
    earlier=[]
    for c in fresh('hold'):
        tag=c.e['tag']
        folder=Path(c.e['folder'])
        rows=read(folder/'record.json')['rows']
        p=WEB/'held'/tag
        p.mkdir(parents=True,exist_ok=True)
        frames=[]
        with np.load(OUT/'offline'/('new-'+tag+'.npz')) as z:
            if c.stats['kind']=='ordinary':
                regular.append(dict(z))
                tag0=tag.removeprefix('new-')
                prev=OUT/'offline'/('long-'+tag0+'.npz')
                if prev.is_file():
                    with np.load(prev) as subset:
                        earlier.append(dict(subset))
            for i,r in enumerate(rows[:N]):
                assert z['frames'][i]==r['frame'] and z['valid'][i].all()
                image=folder/r['files']['front']
                assert image.resolve().is_relative_to(folder)
                dst=p/(str(i)+'.jpg')
                if not dst.exists():
                    shutil.copyfile(image,dst)
                frames.append(dict(at=r['sim_time_s']-rows[0]['sim_time_s'],frame=r['frame'],
                    speed=float(z['speed'][i]),paths={k:z[k][i].round(5).tolist() for k in ['y',*MODELS]}))
        table[tag]=dict(frames=frames,kind=c.stats['kind'],variant=c.stats['variant'],speed=c.stats['requested_mps'])
    ev=read(WEB/'eval.json')
    if ev['complete'] and regular and earlier:
        assert sum(len(p['y']) for p in regular+earlier)==ev['groups']['ordinary']['v156']['n']
        ev['groups']['ordinary_new']=score(regular)
        ev['groups']['ordinary_long']=score(earlier)
        atomic(WEB/'eval.json',ev)
    print('views',len(table))
    atomic(WEB/'held.json',table)


if __name__=='__main__':
    run()
