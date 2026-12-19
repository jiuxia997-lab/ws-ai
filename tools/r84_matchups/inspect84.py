"""Read-only retrospective on R83. No simulator, gradients, or training."""
import sys, json, gzip, hashlib
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

out=Path(sys.argv[1]).resolve()
root=out.parent
src=root/'r83-final'
read=lambda f:json.loads(f.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
keys='PAB'
side={'tuizi':'T','xingta':'X'}
def check(args):
    path,h,c,k,model,held=args
    b=(src/path).read_bytes()
    assert sha(b)==h
    r=json.loads(gzip.decompress(b) if held else b)
    j=r['job']
    assert j['policy']==model and j['opponent_mode']==c.get('opponent_mode','heuristic')
    assert all(c[a]==j[a] for a in ['first','seat','decks','seed'])
    assert r['terminated'] and not r['truncated'] and r['layered_v2']['admitted'] and not r['reasons']
    assert r['reward'] in [-1,1] and (r['winner']==j['seat'])==(r['reward']==1)
    assert r['reward']==c['game_result']
    seat=j['seat']
    deck=j['decks'][seat-1]
    assert deck==c['learner_deck']
    code=side[deck]+side[j['decks'][2-seat]]
    first=seat==j['first']
    metrics=Counter()
    risks=[]
    end=r['rows'][-1]['turn']
    assert end>6
    for w in r['rows']:
        own=w['seat']==seat
        who='me' if own else 'op'
        if w['t']=='main_action':
            act=w['answer']['kind']
            metrics[who+'_'+act]+=1
            if own and w['source']=='model':
                assert w['receipt'] and w['mask'][w['index']]
                legal={m[0] for m,b in zip(w['menu'],w['mask'],strict=True) if b}
                assert act in legal
                if 3<=w['turn']<=6 and act=='play_char':
                    idx={'left':0,'mid':1,'right':2,'leftback':3,'rightback':4}
                    slot=w['selected'][3]
                    empty=any(b and m[0]=='play_char' and m[1]==w['selected'][1]
                              and m[3] in idx and idx[m[3]]<3 and not w['state'][16+idx[m[3]]]
                              for m,b in zip(w['menu'],w['mask'],strict=True))
                    metrics['deploy_choice']+=1
                    if empty:
                        metrics['open_front']+=1
                        metrics['back_instead']+=idx[slot]>=3
                        metrics['replace_instead']+=idx[slot]<3 and bool(w['state'][16+idx[slot]])
                # STAGE_ORDER starts with the three front slots. Ignore opening turn limits.
                if 3<=w['turn']<=6 and act=='pass':
                    n=int(sum(w['state'][16:19]))
                    metrics['passes']+=1
                    metrics['vacancies']+=3-n
                    front={'left':0,'mid':1,'right':2}
                    available={m[3] for m,b in zip(w['menu'],w['mask'],strict=True)
                               if b and m[0]=='play_char' and m[3] in front
                               and not w['state'][16+front[m[3]]]}
                    if n<3:
                        metrics['vacant_pass']+=1
                        metrics['fillable']+=bool(available)
                        metrics['no_play']+=('play_char' not in legal)
                        metrics['hand_sum']+=round(12*w['state'][3])
                        metrics['stock_sum']+=round(15*w['state'][2])
                for key in ['use_act','play_event']:
                    if key in legal:metrics[key+'_offers']+=1
        if own and w['source']=='model' and w['t']=='yesno':
            v=w['yesno_v1']
            if v[0] and v[9]:
                assert w['receipt'] and int(w['answer'])==w['index']
                lethal=v[4:6]==[3,6]
                tx,=[t for t in r['programs'] if t['id']==w['parent']]
                paid=tx['paid']==[True] and any(m[1:]==['wr','clock'] for m in tx['moves'])
                if lethal:
                    assert paid==bool(w['answer'])
                    if paid:
                        assert r['reward']==-1 and r['rows'][-1]['parent']==tx['id']
                        assert any(m[1:]==['clock','level'] for m in tx['moves'])
                risks.append(dict(seq=w['seq'],lethal=lethal,answer=w['answer'],paid=paid,
                     probability=w['prob'] if w['answer'] else 1-w['prob'],
                     input=dict(state=w['state'],candidates=w['candidates'],ids=w['ids'],
                      mask=w['mask'],categories=w['categories'],vector=v)))
        if not 1<=w['turn']<=6:continue
        for uid,slot,mode,pos in w['modes']:
            tag='me' if (uid<=50)==(seat==1) else 'op'
            metrics[tag+'_attacks']+=1
            metrics[tag+'_'+mode]+=1
        for uid,a,b in w['moves']:
            assert 1<=uid<=100
            tag='me' if (uid<=50)==(seat==1) else 'op'
            if a=='damage' and b=='clock':metrics[tag+'_received']+=1
            if a=='stock':metrics[tag+'_spent']+=1
            if b=='stock':metrics[tag+'_earned']+=1
            if a=='hand' and b in ('left','mid','right','leftback','rightback'):
                metrics[tag+'_deploy']+=1
            if a=='hand' and b=='climax':metrics[tag+'_climax']+=1
            if a in ('left','mid','right') and b=='wr':metrics[tag+'_front_wr']+=1
            if a=='wr' and b in ('left','mid','right'):metrics[tag+'_wr_front']+=1
    return dict(path=path,k=k,seed=j['seed'],seat=seat,first=first,code=code,held=held,
                mode=j['opponent_mode'],win=int(r['reward']==1),end=end,m=metrics,risks=risks)

if __name__=='__main__':
    assert __debug__
    out.mkdir(exist_ok=True)
    hashes={}
    for f in root.glob('WS-AI-R83-*.manifest.json'):
        for rec in read(f)['files']:hashes[rec['path']]=rec['sha256']
    def pin(f):
        assert sha(f.read_bytes())==hashes[f.relative_to(root).as_posix()]
    pin(src/'frozen.json');pin(src/'pairs.jsonl')
    frozen=read(src/'frozen.json')
    rows=list(map(json.loads,(src/'pairs.jsonl').read_bytes().splitlines()))
    assert len(rows)==640 and [r['cond'] for r in rows]==frozen['conditions']
    todo=[]
    for r in rows:
        c=r['cond']
        for k in keys:
            w=r['arms'][k]
            path='eval/R83'+k+str(c['seed'])+'.json.gz'
            assert w['valid'] and hashes['r83-final/'+path]==w['sha']
            todo.append((path,w['sha'],dict(c,game_result=2*w['win']-1),k,frozen['pins'][k],True))
    for k,stage in zip('PA','AB'):
        f=src/stage/'data/manifest.json'
        pin(f)
        for c in read(f)['episodes']:
            path=stage+'/data/'+c['raw_path']
            assert c['admitted'] and c['replay_success'] and hashes['r83-final/'+path]==c['raw_sha256']
            todo.append((path,c['raw_sha256'],c,k,frozen['pins'][k],False))
    assert len(todo)==2944 and len(set(q[2]['seed'] for q in todo))==1664
    with ProcessPoolExecutor(8) as pool,(out/'verified.jsonl').open('x') as f:
        for i,q in enumerate(pool.map(check,todo,chunksize=6),1):
            print(json.dumps(q,separators=(',',':')),file=f)
    print(i,'verified')
