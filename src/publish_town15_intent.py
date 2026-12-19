"""Export full matched offline results, frames and review images without model access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import cv2
import numpy as np
from acs_native_data import ROOT, read, digest, save, load, targets, times_of
from town15_intent import PROTOCOL

OUT = ROOT/'nav-v1'
WEB = ROOT/'web/nav-v1'


def scores(errors):
    return [dict(ade=float(x.mean()), fde=float(x[:,-1].mean()),
                 horizons=x.mean(0).tolist(), p90=float(np.percentile(x.mean(1),90)))
            for x in errors.transpose(1,0,2)]


def export(e,sha,pool):
    name = e['tag']
    path = OUT/(name+'.npz')
    deadline = time.monotonic()+1200
    while not path.exists():
        if time.monotonic()>deadline:
            raise TimeoutError(name)
        time.sleep(2)
    folder = WEB/name
    folder.mkdir(exist_ok=True)
    rows,_ = load(e)
    with np.load(path,allow_pickle=False) as z:
        assert z['sha']==sha and z['route']==e['sha'] and z['protocol']==PROTOCOL
        assert [r['frame'] for r in rows]==z['frame'].tolist()
        y,ok = targets(rows,times_of(rows))
        assert np.array_equal(y,z['target']) and np.array_equal(ok,z['mask'])
        p,g,v,old,new,grids = [z[k] for k in ('pred','active','speed','old','new','grids')]
    valid = ok.all(1)&g
    errors = np.linalg.norm(p.astype('f8')-y[:,None],axis=-1)
    ade = errors.mean(2)
    diff = ade[:,0]-ade[:,1]
    def frame(i):
        r = rows[i]
        paths = [Path(e['folder'])/r['files'][k] for k in ('front','rear','left','right')]
        images = [cv2.imread(str(path)) for path in paths]
        board = np.vstack((np.hstack(images[:2]),np.hstack(images[2:])))
        assert board.shape==(540,960,3)
        for img,suf,params in [(board,'jpg',[cv2.IMWRITE_JPEG_QUALITY,88]),
                               (np.hstack(grids[i]),'png',[cv2.IMWRITE_PNG_COMPRESSION,2])]:
            tmp = folder/f'{i}.writing.{suf}'
            if not cv2.imwrite(str(tmp),img,params):
                raise IOError(str(tmp))
            tmp.replace(folder/f'{i}.{suf}')
        return dict(frame=r['frame'],speed=round(float(v[i]),3),xy=p[i].astype('f8').round(5).tolist(),
                    ref=y[i].astype('f8').round(5).tolist(),mask=ok[i].tolist(),active=bool(g[i]),
                    goals=(np.array([old[i,:3],new[i,:3]],dtype='f8')*40).round(3).tolist(),
                    ade=ade[i].round(6).tolist() if valid[i] else None)
    save(folder/'frames.json',list(pool.map(frame,range(len(rows)))))
    winners = np.where(valid,diff,-np.inf)
    losses = np.where(valid,diff,np.inf)
    return dict(tag=name,n=len(rows),complete=int(valid.sum()),available=int(g.sum()),
                best=int(np.argmax(winners)),worst=int(np.argmin(losses)),
                gain=float(winners.max()),loss=float(losses.min()),
                scores=scores(errors[valid])), errors[valid]


def main():
    cv2.setNumThreads(1)
    manifest = read(ROOT/'manifest.json')
    sha = digest((OUT/'epoch-001.pt').read_bytes())
    with ThreadPoolExecutor(5) as pool:
        clips,matched = [],[]
        for e in manifest['dev']:
            c,x = export(e,sha,pool)
            clips.append(c)
            matched.append(x)
            print(c['tag'],len(clips),c['complete'],round(c['scores'][1]['ade'],4),flush=True)
    results = np.concatenate(matched)
    n = sum(c['n'] for c in clips)
    available = sum(c['available'] for c in clips)
    full = len(results)
    s = scores(results)
    ref = read(OUT/'original-epoch-001.json')['dev']
    assert (n,available,full)==(9598,ref['available'],8265) and len(clips)==43
    assert abs(s[0]['ade']-ref['ade'])<.001 and abs(s[0]['fde']-ref['fde'])<.001
    assert abs(s[2]['ade']-ref['linear'])<1e-5
    delta = results.mean(2)[:,0]-results.mean(2)[:,1]
    report = dict(protocol=PROTOCOL,epoch=1,sha=sha,manifest=digest((ROOT/'manifest.json').read_bytes()),
                  n=n,available=available,complete=full,excluded=n-full,
                  clips=clips,scores=s,original=ref,better=int((delta>0).sum()),worse=int((delta<0).sum()),
                  beat_cv=int((results.mean(2)[:,1]<results.mean(2)[:,2]).sum()),
                  better_clips=sum(c['scores'][1]['ade']<c['scores'][0]['ade'] for c in clips))
    print({k:v for k,v in report.items() if k!='clips'})
    save(WEB/'summary.json',report)


if __name__=='__main__':
    main()
