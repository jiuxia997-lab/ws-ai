"""Count distinct turn-level opportunities and loss of menu access, not value."""
from parent import *
from collections import Counter
from itertools import groupby
from impact import raw

def summarize(r):
    seat=r['job']['seat']
    c=Counter()
    for turn,frame in groupby(r['rows'],key=lambda w:w['turn']):
        frame=list(frame)
        main=[w for w in frame if w['source']=='model' and w['t']=='main_action']
        if not main:continue
        c['turns']+=1
        for typ in ['play_event','use_act']:
            offers=[w for w in main if any(a[0]==typ for a in w['menu'])]
            if not offers:continue
            c[typ]+=1
            if any(w['selected'][0]==typ for w in main):
                c[typ+'_used']+=1
                continue
            w=offers[-1]
            c[typ+'_last_'+w['selected'][0]]+=1
            if w['selected'][0]!='play_char':continue
            nxt=next((n for n in main if n['seq']>w['seq']),None)
            if nxt is None:continue
            c[typ+'_lost_after_play']+=1
            moves=[m for q in frame if w['seq']<=q['seq']<nxt['seq'] for m in q['moves']]
            if any(m[1]=='stock' and (1 if m[0]<=50 else 2)==seat for m in moves):
                c[typ+'_stock_exit']+=1
    return c

if __name__=='__main__':
    check()
    out={k:Counter() for k in 'PA'}
    for h,t in zip(map(json.loads,(root/'parent.jsonl').read_bytes().splitlines()),
                   map(json.loads,(src/'pairs.jsonl').read_bytes().splitlines()),strict=True):
        c=h['cond'];assert c==t['cond']
        if c['learner_deck']!='tuizi':continue
        seed=c['seed']
        for k,r in [('P',raw(root/'eval'/f'R79P{seed}.json.gz',h)),
                    ('A',raw(src/'eval'/f'R78A{seed}.json.gz',t['arms']['A']))]:
            out[k].update(summarize(r))
    print(out)
    with (root/'planning.json').open('x') as f:json.dump(out,f,indent=2)
