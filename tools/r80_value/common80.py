from pathlib import Path
from collections import Counter, defaultdict
import sys, gzip, json, hashlib, os, torch
import arena, cards, training_gate as gate

x=Path(sys.argv[1]).resolve()
p=x.parent
a=p/'r78-replay'
source=p/'r79'
ck=a/'A.pt'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
read=lambda path:json.loads(path.read_bytes())

def original(j):
    f=source/'eval'/('R79P%d.json.gz'%j['seed'])
    assert sha(f)==j['sha']
    return json.loads(gzip.decompress(f.read_bytes()))

def inventory():
    torch.set_num_threads(1)
    model=arena.build_model_from_checkpoint(arena.load_checkpoint(ck))
    assert sha(ck)==read(source/'plan.json')['parent']
    pool=[]
    freq=Counter()
    for line in (source/'parent.jsonl').read_bytes().splitlines():
        i=json.loads(line)
        c=i['cond']
        if c['learner_deck']!='tuizi':continue
        assert i['valid']
        j=dict(seed=c['seed'],sha=i['sha'],seat=c['seat'],order=c['turn_order'])
        r=original(j)
        assert r['layered_v2']['admitted'] and r['job']['weights']==gate.weights(model)
        for w in r['rows']:
            if w['source']!='model' or w['t']!='main_action' or w['selected'][0]!='pass':continue
            for n,m in enumerate(w['menu']):
                if m[0] not in ('use_act','play_event'):continue
                assert w['receipt'] and w['mask'][n]
                card=model.card_vocab[w['ids'][n]-1] if w['ids'][n] else '?'
                pool.append(dict(j,turn=w['turn'],seq=w['seq'],kind=m[0],card=card,uid=m[1],
                                 idx=n,pass_idx=w['index'],menu=m))
                freq[m[0],card,m[5]]+=1
    print(freq, len(set((j['seed'],j['seq']) for j in pool)))
    with (x/'pool.json').open('x') as f:json.dump(pool,f)

if __name__=='__main__':inventory()
