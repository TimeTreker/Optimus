"""Read-only evidence for the branch swap. All published lines shown in car coordinates."""
from collections import Counter
from pathlib import Path
import json
import time
import torch
from acs_staged import amp, ROOT, WEB, read
from acs_v16 import load_model
from acs_v12_review import tracks, map_score

folder=Path('/audit')


def points(v):
    return v.round(3).tolist()


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    nets={k:load_model(ROOT/'groups'/f'group-{k:03}.pt',True)[0] for k in (3,4,5)}
    cpu={}
    official={k:{(row['tag'],row['frame']):row['stats'] for row in
              read(WEB/f'group-{k:03}-frames.json')} for k in nets}
    for tag in ['dev-691','dev-26','dev-119','dev-212','dev-119-150','dev-212-150']:
        rows=[]
        for k in nets:
            p=folder/f'{tag}-g{k}.pt'
            for _ in range(300):
                if p.is_file():
                    break
                time.sleep(1)
            b=torch.load(p,weights_only=True,map_location='cpu')
            y=b['labels']
            name=tag.removesuffix('-150')
            if not rows:
                for j,f in enumerate(b['frames']):
                    rows.append(dict(frame=f,tag=name,truth=points(y['centers'][j,y['mask'][j]].numpy()),
                                     edges=torch.nonzero(y['links'][j,1]).tolist(),arms={}))
            assert b['frames']==[r['frame'] for r in rows]
            for h in nets:
                if k==5 and h!=5:
                    continue
                with amp('cpu'):
                    tile,score=nets[h].lanes(b['hidden'])
                out=dict(tile=tile,score=score)
                counts=Counter()
                for j,r in enumerate(rows):
                    line,links,_=tracks(nets[h],out,j)
                    stats=Counter()
                    map_score(stats,line,links,y,j)
                    counts.update(stats)
                    r['arms'][str(k)+str(h)]=dict(lanes=points(line),links=links,s=dict(stats))
                    if k==h:
                        r['arms'][str(k)+str(h)]['gpu']=official[k][(name,r['frame'])]
                if k==h:
                    assert dict(counts)==b['summary']
            del b
        cpu[tag]=rows
        print(tag,[(arm,sum(r['arms'][arm]['s']['half'] for r in rows)) for arm in rows[0]['arms']])
        temp=folder/'examples.part'
        temp.write_text(json.dumps(cpu,allow_nan=False,separators=(',',':')))
        temp.replace(folder/'examples.json')


if __name__=='__main__':
    run()
