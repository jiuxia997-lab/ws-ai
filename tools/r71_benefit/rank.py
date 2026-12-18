"""Descriptive within-mechanism comparisons; abstain on missing horizons."""
from collections import Counter
from statistics import mean
from pathlib import Path
import sys
import json


def metrics(rows, label):
    pos = [r for r in rows if label(r)==1]
    neg = [r for r in rows if label(r)==-1]
    pairs = [(y,n) for y in pos for n in neg if y['kind']==n['kind'] and y['seed']!=n['seed']]
    result = dict(pos=len(pos),neg=len(neg),contrasts=len(pairs),by_kind=dict(Counter(y['kind'] for y,n in pairs)))
    if pairs:
        for score in ('base','risk'):
            gaps = [y[score]-n[score] for y,n in pairs]
            result[score] = dict(rank=mean((g>0)+.5*(g==0) for g in gaps),gap_pp=100*mean(gaps))
    return result


def sign(z):
    return (z>0)-(z<0)


def scarce(r):
    # Positive contrast means less scarce, not necessarily the better choice.
    names = {'stage':['stage'],'discard':['hand'],'reorder':['hand','stock'],'clock':['stock']}
    return 1 if all(r[k+'_before']>1 for k in names[r['kind']]) else -1


def describe(rows):
    out = {}
    for name,fn in [('primary',lambda r:1 if r['uid'] is not None else -1),
                    ('different',lambda r:1 if r['reason']=='acquired' else -1),
                    ('deploy',lambda r:None if r['deployed'] is None else 2*r['deployed']-1),
                    ('scarcity',scarce),('win',lambda r:r['win']),
                    ('hand_now',lambda r:sign(r['parent']['hand']))]:
        out[name]=metrics(rows,fn)
    for field in ['stock','hand','damage','attacks','stage']:
        out[field]=metrics(rows,lambda r: None if r['short'] is None else
                           sign(r['short'][field])*(-1 if field=='damage' else 1))
    return out


if __name__=='__main__':
    root = Path(sys.argv[1])
    rows = json.loads((root/'labels.json').read_bytes())
    summaries = {k:describe([r for r in rows if k=='all' or r['kind']==k])
                 for k in ['all','stage','discard','reorder','clock']}
    with (root/'ranking.json').open('x') as f:
        json.dump(summaries,f,indent=1)
    for k,z in summaries['all'].items():
        print(k,z['pos'],z['neg'],z['contrasts'],*[round(z[s]['rank'],4) for s in ('base','risk') if s in z],
              round(z['risk']['gap_pp'],4) if 'risk' in z else 'insufficient')
