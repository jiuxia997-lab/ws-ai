"""Evaluate policies on parent menus and first divergence. No gradients."""
from parent import *
from collections import Counter,defaultdict
import numpy as np
import math,yesno_policy as yn

def raw(path,info):
    assert sha(path)==info['sha']
    r=json.loads(gzip.decompress(path.read_bytes()))
    assert r['terminated'] and not r['truncated'] and r['layered_v2']['admitted']
    return r

def score(models,rows):
    t=lambda key: torch.tensor([w[key] for w in rows])
    args=t('state'),t('candidates'),t('ids')
    kwargs=dict(mask=t('mask'),categories=t('categories'),yesno_v1=yn.batch([w.get('yesno_v1') for w in rows]))
    return {k:m.policy_distribution(*args,**kwargs)[0].exp().numpy() for k,m in models.items()}

def rescore(models,frames):
    groups=defaultdict(list)
    for w in frames:groups[len(w['menu'])].append(w)
    for group in groups.values():
        for i in range(0,len(group),256):
            batch=group[i:i+256]
            scores=score(models,batch)
            for n,w in enumerate(batch):
                w['q']={k:v[n] for k,v in scores.items()}

def resources(r):
    seat=r['job']['seat']
    zones=Counter()
    stage={'left','mid','right','leftback','rightback'}
    c=Counter(games=1)
    def apply(moves):
        for u,a,b in moves:
            assert 1<=u<=100
            if (1 if u<=50 else 2)==seat:
                zones[a]-=1;zones[b]+=1
    apply(r['setup'])
    for w in r['rows']:
        if w['source']=='model' and w['t']=='main_action':
            key=w['selected'][0]
            c[key]+=1
            if key=='pass':
                kinds={m[0] for m in w['menu']}
                c['pass_char']+=int('play_char' in kinds)
                c['pass_skill']+=int(bool(kinds & {'play_event','use_act'}))
                c['hand']+=zones['hand'];c['stock']+=zones['stock']
                c['stage']+=sum(zones[k] for k in stage)
                c['empty_stock']+=int(not zones['stock'])
            if key=='play_char':
                c['overwrite']+=int(zones[w['selected'][3]]>0)
                c['paid_play']+=int(any(a=='stock' and b=='wr' for _,a,b in w['moves']))
        apply(w['moves'])
    return c

def pair_stats(games,k):
    d=np.array([g[k]-g['P'] for g in games])
    a,b=int((d>0).sum()),int((d<0).sum())
    return dict(n=len(d),wins=sum(g[k] for g in games),parent=sum(g['P'] for g in games),
        delta=d.mean(),flips=[a,b],p=min(1,2*sum(math.comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b)),
        ci=np.quantile(np.random.default_rng(795601).choice(d,(10000,len(d))).mean(1),[.025,.975]).tolist(),
        first=Counter(g['first'][k] for g in games))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    conditions=check()
    models={k:arena.build_model_from_checkpoint(arena.load_checkpoint(ck if k=='P' else candidate(k))).eval() for k in 'PAB'}
    parents=list(map(json.loads,(root/'parent.jsonl').read_bytes().splitlines()))
    children=list(map(json.loads,(src/'pairs.jsonl').read_bytes().splitlines()))
    games=[]
    agg=defaultdict(Counter)
    res=defaultdict(Counter)
    for i,(c,h,j) in enumerate(zip(conditions,parents,children,strict=True)):
        assert c==h['cond']==j['cond']
        if not h['valid']:continue
        seed=c['seed'];deck=c['learner_deck']
        r=raw(root/'eval'/f'R79P{seed}.json.gz',h)
        rows=r['rows']
        result=dict(seed=seed,deck=deck,P=h['win'],first={})
        res[deck+'P'].update(resources(r))
        for k in 'AB':
            rec=raw(src/'eval'/f'R78{k}{seed}.json.gz',j['arms'][k])
            assert rec['job']['seed']==r['job']['seed']==seed
            res[deck+k].update(resources(rec))
            result[k]=j['arms'][k]['win']
            for a,b in zip(rows,rec['rows']):
                if a['answer']!=b['answer']:
                    assert all(a[t]==b[t] for t in ('before','before_rng','t','menu','mask','categories'))
                    result['first'][k]=a['t']
                    break
            else:
                assert len(rows)==len(rec['rows']) and rec['winner']==r['winner']
                result['first'][k]='same'
        games.append(result)
        frames=[w for w in rows if w['source']=='model']
        rescore(models,frames)
        rng=torch.Generator().manual_seed(seed)
        for w in frames:
            p=w['q']['P']
            assert abs(float(p[w['index']])-w['prob'])<2e-6
            assert gate.rng_hash(rng)==w['before_rng']
            def draw(q,g):return int(torch.multinomial(torch.from_numpy(q),1,generator=g))
            saved=rng.get_state()
            assert draw(p,rng)==w['index'] and gate.rng_hash(rng)==w['after_rng']
            if sum(w['mask'])<2:continue
            for k in 'AB':
                q=w['q'][k];z=draw(q,torch.Generator().set_state(saved))
                for key in ('all',deck,deck+'.'+w['t']):
                    t=agg[k+'.'+key];t.update(n=1,tv=float(abs(q-p).sum()/2),top=int(q.argmax()!=p.argmax()),changed=int(z!=w['index']))
                if w['t']!='main_action':continue
                m=w['menu']
                for typ in ('use_act','play_event','play_char','pass','move'):
                    ids=[n for n,v in enumerate(m) if v[0]==typ]
                    if ids:
                        agg[k+'.'+deck+'.'+typ].update(n=1,parent=float(p[ids].sum()),after=float(q[ids].sum()),
                            old=int(w['index'] in ids),new=int(z in ids))
                if len({v[1] for v in m if v[0]=='play_char'})>=2:
                    old,new=w['selected'],m[z]
                    t=agg[k+'.'+deck+'.role']
                    t['offers']+=1
                    if old[0]==new[0]=='play_char':
                        t.update(both=1,instance=int(old[1]!=new[1]),slot=int(old[3]!=new[3]),
                                 definition=int(w['ids'][w['index']]!=w['ids'][z]))
        if i%64==63:print(i+1,flush=True)
    wins={k+'.'+d:pair_stats([g for g in games if d=='all' or g['deck']==d],k) for d in ('all','tuizi','xingta') for k in 'AB'}
    with (root/'impact.json').open('x') as f:
        json.dump(dict(wins=wins,games=games,menus=agg,resources=res),f,indent=2)

if __name__=='__main__':main()
