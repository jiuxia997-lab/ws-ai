"""Independent units are windows, never individual roll-forwards."""
from common80 import *
from math import comb
from statistics import mean
import numpy as np

def agreement(pairs):
    counts=Counter((int(a>0),int(b>0)) for a,b in pairs if a*b)
    n=sum(counts.values())
    if not n:return dict(n=0,passed=False)
    both=counts[1,1]
    yes=both+counts[1,0]
    val=both+counts[0,1]
    hit=both+counts[0,0]
    fisher=sum(comb(yes,i)*comb(n-yes,val-i) for i in range(both,min(yes,val)+1))/comb(n,val)
    prob=sum(comb(n,i) for i in range(hit,n+1))/2**n
    return dict(n=n,hits=hit,both_use=both,both_pass=counts[0,0],use_pass=counts[1,0],pass_use=counts[0,1],
                sign=prob,fisher=fisher,passed=n>=20 and 3*hit>=2*n and prob<.05 and fisher<.05)

def stats(rr):
    pairs=[];windows=[]
    for seed in sorted({r['window'] for r in rr}):
        g=sorted([r for r in rr if r['window']==seed],key=lambda r:r['n'])
        assert [r['n'] for r in g]==list(range(16))
        d=[r['wins'][1]-r['wins'][0] for r in g]
        pairs.append((sum(d[:8]),sum(d[8:])))
        windows.append([seed,*pairs[-1]])
    effects=np.array([sum(z)/16 for z in pairs])
    short=[r['short'] for r in rr if r['short'] is not None]
    return dict(n=len(rr),stop=sum(r['wins'][0] for r in rr),use=sum(r['wins'][1] for r in rr),
                gains=sum(r['wins']==[0,1] for r in rr),losses=sum(r['wins']==[1,0] for r in rr),
                delta=effects.mean(),ci=np.quantile(np.random.default_rng(805601).choice(effects,(10000,len(effects))).mean(1),[.025,.975]).tolist(),
                stable=agreement(pairs),windows=windows,short=len(short),
                net={k:mean(r[k] for r in short) for k in short[0]} if short else {},
                acquisition=sum(bool(r['gained']) for r in rr),deployed=sum(r['deployed']>0 for r in rr),
                optional_pay=sum(r['extra'] for r in rr),asks=sum(r['asks'] for r in rr),
                chosen=sum(len(r['picked']) for r in rr),stock=sum(r['stock'] for r in rr))

if __name__=='__main__':
    a=read(x/sys.argv[2])
    complete={s for s,n in Counter(r['window'] for r in a['results']).items() if n==16}
    rr=[r for r in a['results'] if r['window'] in complete]
    by={'all':stats(rr)}
    for kind in sorted({r['kind'] for r in rr}):
        by[kind]=stats([r for r in rr if r['kind']==kind])
    name='summary_full.json' if sys.argv[2]=='receipts_full.json' else 'summary.json'
    with (x/name).open('x') as f:json.dump(by,f,indent=2)
    print(by['all']['stable'])
