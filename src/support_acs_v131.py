"""Read the original acquisition schedule to count label support, without running a model."""
from collections import Counter
import json

from acs_v12_local import LocalClip, ROOT, read
from acs_v110_evidence import current_scan


def support():
    plan = read(ROOT/'extended/plan.json')
    entries = {e['tag']:e for e in read(ROOT/'manifest.json')['train']}
    counts = {k: Counter() for k in ('first4','additional')}
    for group in plan['groups']:
        table = counts['first4' if group['id']<=4 else 'additional']
        for tag in group['tags']:
            entry = entries[tag]
            assert tag not in plan['reserved']
            record = read(ROOT/'labels'/(tag+'.json'))
            assert record['sha']==entry['sha']
            # The training scheduler uses epoch 1 and simulated event drops.
            # Stored label timestamps alone refer to the evaluation clock.
            clip = LocalClip(entry,1)
            table['clips'] += 1
            n,late = 0,0
            for f,r in zip(clip.steps,record['rows'],strict=True):
                table['frames'] += 1
                assert r['frame']==f.frame and r['i']==f.index
                if not r['valid']:
                    continue
                table['valid'] += 1
                fresh = current_scan(f) is not None
                raised = [z for z in r['cells'] if z.get('raised')]
                n+=len(raised)
                late+=len(raised)*int(not fresh)
                # No inference of model availability from these label counts.
                for k in ('all','fresh' if fresh else 'late'):
                    table[k+'_n'] += 1
                    table[k+'_positive_frames'] += int(bool(raised))
                    table[k+'_raised'] += len(raised)
                    table[k+'_low'] += sum(z['h']<.4 for z in raised)
            table['positive_clips'] += int(n>0)
            table['late_positive_clips'] += int(late>0)
    counts['total'] = counts['first4']+counts['additional']
    assert counts['total']['frames']==440756 and counts['total']['clips']==1798
    return counts


if __name__=='__main__':
    print(json.dumps(support()))
