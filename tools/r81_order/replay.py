"""Replay the last real shuffle, varying only still-unknown deck positions."""
import sys, random, inspect, traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r80_value'))
from common80 import *
import pair80, receipts, state
from concurrent.futures import ProcessPoolExecutor

old=p/'r80'
base=read(old/'plan.json')
original_shuffle=state.Zone.shuffle

def ids(z):
    return [c.uid for c in z.cards]

class Witness:
    def __init__(self,j,plan=None,seed=None):
        self.j=j
        self.plan=plan
        self.rng=random.Random(seed)
        self.ref=original(j)
        self.log=[]
        self.gs=None
        self.inverse={}
        self.witness={}
        self.done=False

    def shuffle(self,z,rng):
        original_shuffle(z,rng)
        if self.done or z.name!='deck':return
        i=len(self.log)
        rec=dict(side=z.owner,moves=len(self.gs.moves) if self.gs else 0,order=ids(z))
        self.log.append(rec)
        if self.plan is None:return
        assert rec==self.plan['log'][i]
        spec=self.plan['sides'][z.owner]
        if spec['index']!=i:return
        free=set(spec['free'])
        cards=[c for c in z.cards if c.uid in free]
        assert len(cards)==len(free)
        shuffled=cards.copy()
        self.rng.shuffle(shuffled)
        mapping={a.uid:b for a,b in zip(cards,shuffled)}
        self.inverse.update({b.uid:a.uid for a,b in zip(cards,shuffled)})
        z.cards[:]=[mapping.get(c.uid,c) for c in z.cards]

    def snapshot(self,gs,capture=None):
        self.gs=gs
        if self.done or not self.inverse:return gate.snapshot(gs,capture)
        data={} if capture is None else capture
        actual=gate.snapshot(gs,data)
        layout,*tail=data['layout']
        normalized=[]
        for name,cards0 in layout:
            if name=='deck':
                cards0=[[self.inverse.get(uid,uid),pos,face] for uid,pos,face in cards0]
            else:
                assert not any(c[0] in self.inverse for c in cards0)
            normalized.append([name,cards0])
        self.hashes[actual]=gate.digest([normalized,*tail])
        return actual

    def validate(self,eng,rows):
        i=self.j['seq']
        assert len(rows)==i+1 and not self.done
        hist=self.ref['rows']
        requests=[]
        for n,w in enumerate(rows):
            b=hist[n]
            for key in ('before','after') if n<i else ('before',):
                assert self.hashes.get(w[key],w[key])==b[key],(n,key)
            keys=('seat','t','phase','turn','state','candidates','ids','mask','menu','categories','before_rng','after_rng','index')
            if n<i:keys+=('answer','receipt','moves','modes','attacks','source')
            assert all(w.get(k)==b.get(k) for k in keys),(n,'prefix')
            requests.append(w['request'])
        digest=gate.digest(requests)
        self.done=True
        now=[ids(player.deck) for player in eng.gs.players]
        if self.plan is None:
            sides=[]
            for side,deck in enumerate(now):
                index=max(k for k,r in enumerate(self.log) if r['side']==side)
                last=self.log[index]
                moves=eng.gs.moves[last['moves']:]
                locked={uid for uid,src,dst in moves}
                # Even a choice/reorder with no move can expose a UID.
                offset=len(self.ref['setup'])
                for w in rows:
                    offset+=len(w.get('moves',[]))
                    if offset>=last['moves']:
                        locked.update(w['request'].get('uids') or [])
                eligible=set(last['order']) & set(deck) - locked
                free=[u for u in deck if u in eligible]
                assert [u for u in last['order'] if u in eligible]==free
                sides.append(dict(index=index,deck=deck,free=free,locked=[u for u in deck if u not in eligible]))
            self.witness=dict(log=self.log,sides=sides,requests=digest)
        else:
            assert digest==self.plan['requests'] and self.log==self.plan['log']
            for deck,spec in zip(now,self.plan['sides']):
                assert sorted(deck)==sorted(spec['deck'])
                assert [self.inverse.get(u,u) for u in deck]==spec['deck']
                assert all(a==b for a,b in zip(deck,spec['deck']) if a in spec['locked'])
            self.witness=dict(decks=now,requests=digest,original=hist[i]['before'],actual=rows[i]['before'])

    def play(self,mode,seed):
        j=self.j
        pick=dict(seq=j['seq'],stop=j['pass_idx'],use=j['idx'],continuation=seed)
        self.hashes={}
        state.Zone.shuffle=lambda z,rng:self.shuffle(z,rng)
        try:
            return diag(self.ref['job'],pair80.db,pair80.decks,pair80.model,mode,pick,
                        self.ref['rows'],capture=True,witness=self)
        finally:
            state.Zone.shuffle=original_shuffle

def prepare():
    global diag
    pair80.prepare()
    import diagnostic
    code=inspect.getsource(diagnostic.diagnostic)
    code=code.replace('capture=False):','capture=False,witness=None):\n    snapshot=witness.snapshot')
    start=code.index('                    ref=reference')
    end=code.index('                    options=',start)
    code=code[:start]+'                    witness.validate(eng,rows)\n'+code[end:]
    anchor='                r["answer"] = ans'
    assert code.count(anchor)==1
    code=code.replace(anchor,anchor+'''
                if r.get("intervention"):
                    observe(eng,r)
                    rng_learn.manual_seed(pick["continuation"])
                    eng.rng.seed(pick["continuation"]+1000003)
                    r["future_rng"]=rng_hash(rng_learn)
                    r["shuffle_rng"]=digest(eng.rng.getstate())
''')
    ns=dict(inspect.unwrap(diagnostic.diagnostic).__globals__,observe=pair80.observe)
    exec(code,ns)
    diag=ns['diagnostic']

def control(item):
    i,j,info=item
    w=Witness(j)
    r=w.play('stop',info['seed'])
    assert not any(r['errors']) and w.done,r.get('exception')
    f=old/'raw'/(info['arms']['stop']['tag']+'.json.gz')
    assert sha(f)==info['arms']['stop']['sha']
    ref=json.loads(gzip.decompress(f.read_bytes()))
    assert r['final']==ref['final'] and r['winner']==ref['winner']
    assert all(all(a[k]==b[k] for k in ('answer','before','after','moves','receipt'))
               for a,b in zip(r['rows'],ref['rows'],strict=True))
    return w.witness

def freeze():
    manifest={r['path']:r['sha256'] for r in read(p/'WS-AI-R80.manifest.json')['files']}
    for name in ('plan.json','index.jsonl','summary_full.json','receipts_full.json'):
        assert sha(old/name)==manifest[name]
    for k,h in base['pins'].items():assert sha(p/k)==h
    assert sha(ck)==read(source/'plan.json')['parent']
    logs=list(map(json.loads,(old/'index.jsonl').read_bytes().splitlines()))
    assert all(q['job']==base['jobs'][i%60] and q['seed']==base['base']+100*(i//60)+i%60 for i,q in enumerate(logs))
    with ProcessPoolExecutor(12,initializer=prepare) as pool:
        controls=list(pool.map(control,[(i,j,logs[i]) for i,j in enumerate(base['jobs'])]))
    plan=dict(jobs=base['jobs'],trials=16,controls=controls,runner=sha(Path(__file__)),
              protocol='R80 same policy and future seeds. Hidden order seed 8100000+100*n+i. No replacements. '
              'Primary R80 25 stable signs, test on all 16 resamples; ties abstain and disclose. Require at least 20 informative windows, >=2/3 agreement, one-sided exact p<.05 and one-sided Fisher p<.05. '
              'Also require replication across new halves using R80 criteria and public transfer beyond majority on unseen definitions. Otherwise stop supervision. Unchanged permutations kept; report degenerate windows.')
    with (x/'plan.json').open('x') as f:json.dump(plan,f,indent=2)
    print(Counter(len(s['free']) for c in controls for s in c['sides']))

if __name__=='__main__' and sys.argv[2]=='freeze':freeze()
