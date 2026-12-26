"""Camera and optional display labels only, added after predictions are frozen."""
from acs_v16 import attach,ROOT,WEB,read
from acs_staged import save
from acs_v16_display import context
from acs_v12_labels import Stream

e=next(x for x in read(ROOT/'manifest.json')['dev'] if x['tag']=='dev-212')
clip=Stream(e,0)
attach(e,(clip.steps,))
rows={}
for row in read(WEB/'audit.json')['cases']:
    j=row['index']
    f=clip.steps[j]
    assert f.frame==row['frame']
    y=clip.supervision.batch(j,j+1)
    rows[str(f.frame)]=dict(speed=f.ego[0]*12,truth=y['centers'][0,y['mask'][0]].numpy().round(3).tolist(),
                            prior=context(f))
save(WEB/'audit-display.json',rows)
print('Metadata',len(rows))
