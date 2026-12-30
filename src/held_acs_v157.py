"""Publish only observed images and separate held-out forecasts."""
import shutil
from pathlib import Path
import numpy as np
from data_acs_v157 import traffic,OUT,WEB,read
from route_acs_v153 import atomic


def run():
    held={}
    for c in traffic('hold'):
        rows=read(Path(c.e['folder'])/'record.json')['rows']
        tag=c.e['tag']
        dest=WEB/'held'/tag
        dest.mkdir(parents=True,exist_ok=True)
        frames=[]
        with np.load(OUT/'offline'/('traffic-'+tag+'.npz')) as pack:
            for i,r in enumerate(rows):
                if not pack['valid'][i].all():continue
                assert pack['frames'][i]==r['frame']
                src=Path(c.e['folder'])/r['files']['front']
                assert src.resolve().is_relative_to(c.e['folder'])
                dst=dest/(str(len(frames))+'.jpg')
                if not dst.exists():shutil.copyfile(src,dst)
                phase={'wait':'初始等待','follow':'跟车','brake':'前车制动后','resume':'前车再起步','clear':'无前车'}[r['phase']]
                frames.append(dict(frame=r['frame'],at=r['sim_time_s']-rows[0]['sim_time_s'],phase=phase,
                              blocked={k:bool((pack[k][i:i+1,1,0]<.35)[0] or not (pack[k][i,:,0]>.65).any())
                                       for k in ('v155','v156','v157')},
                              speed=float(pack['speed'][i]),paths={k:pack[k][i].round(5).tolist() for k in ('y','v155','v156','v157')}))
        held[tag]=dict(variant=c.stats['variant'],frames=frames)
    atomic(WEB/'held.json',held)
    print('held',len(held),sum(len(r['frames']) for r in held.values()))


if __name__=='__main__':
    run()
