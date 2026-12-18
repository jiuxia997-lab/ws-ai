"""No optimizer. Probe actor gradients without changing any tensor."""
from pair import read, record, sha, Path, sys, json, gzip
import arena, torch, cards, training_gate as gate, os


def probe(x):
    p=x.parent
    torch.set_num_threads(1)
    jobs=read(x/'plan.json')['jobs']
    cases=read(x/'pairs.json')
    assert jobs==[q['job'] for q in cases]
    parent=p/'r55/init.pt'
    for path,h in read(p/'r69/plan.json')['pins'].items():
        assert sha(Path(path))==h
        if path.endswith('.pt'):
            obj=arena.load_checkpoint(Path(path))
            arena.build_model_from_checkpoint(obj).load_state_dict(obj['model'],strict=True)
    obj=arena.load_checkpoint(parent)
    E=arena.build_model_from_checkpoint(obj).eval()
    V=arena.build_model_from_checkpoint(arena.with_attack_risk(obj)).eval()
    start=gate.weights(V)
    signals=[]
    for q in cases:
        j=q['job']
        a=q['front']
        w=record(p,j)['rows'][j['seq']]
        st,c,ids,mask,cat=[torch.tensor([w[k]]) for k in ('state','candidates','ids','mask','categories')]
        def dist(m,rev=False):
            v=lambda t:t.flip(1) if rev else t
            return m.policy_distribution(st,v(c),v(ids),categories=v(cat),mask=v(mask))
        original=dist(E)
        actual=dist(V)
        assert all(torch.equal(u,v) for u,v in zip(original,actual,strict=True))
        assert torch.allclose(actual[0],dist(V,True)[0].flip(1))
        assert abs(actual[0][0,w['index']].item()-w['log_prob'])<2e-6
        signal=arena.attack_risk_features(c,cat,mask)
        gap=a['power']-a['def_power']
        expected=[gap/16000,float(gap<0),float(gap==0)]
        if a['power']>=12000 or a['def_power']>=16000:
            expected=[0.,0.,0.]
        expected.extend([a['def_level']/4,min(a['soul'],a['def_level'])/6])
        torch.testing.assert_close(signal[0],torch.tensor(expected))
        grad,=torch.autograd.grad(actual[0][0,1]-actual[0][0,0],V.category_head.attack_risk_v1)
        torch.testing.assert_close(grad,signal[0])
        signals.append(signal[0])
    matrix=torch.stack(signals)
    print('exact pairs',len(signals),'feature rank',torch.linalg.matrix_rank(matrix).item(),flush=True)
    assert gate.weights(V)==start
    game=Path(os.environ['WS_GAME_ROOT'])
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    for deck in ('tuizi','xingta'):
        j=next(j for j in jobs if j['deck']==deck)
        ref=record(p,j)
        job=ref['job']
        spec=gate.layered_v2_job('R77-'+deck,decks,job['decks'],seed=j['seed'],seat=job['seat'],
            first=job['first'],opponent_mode='heuristic',model=V,db=db,model_yesno=True,model_choose=True)
        assert spec['attack_risk_version']==1
        r=gate.collect_layered_v2(spec,db,decks,V)
        with gzip.open(x/(deck+'.json.gz'),'xt') as f:
            json.dump(r,f)
        result=gate.verify_layered_v2(r,spec,V,db,decks,replay=True)
        assert all(a['answer']==b['answer'] and a['moves']==b['moves'] for a,b in
                   zip(r['rows'],ref['rows'],strict=True))
        assert r['winner']==ref['winner'] and not result['training_eligible']
        print(deck,j['seed'],result,flush=True)
    assert start==gate.weights(V)


if __name__=='__main__':
    probe(Path(sys.argv[1]))
