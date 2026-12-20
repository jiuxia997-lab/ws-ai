"""R94 offline integration checks. No optimizer or checkpoint updates."""
from pathlib import Path
import gzip
import json
import sys
from copy import deepcopy

import torch
import arena
import yesno_policy as yn
import training_gate as gate
import rl_contract as rlc
import ppo_trainer as ppo
import r47_c4_ppo_update as runner
from r47_c4_collect import cards, sha256_file
sys.path.insert(0, str(Path(__file__).with_name('r93_clock')))
from verify import batch, live
from clock_probe import isolated_logp, outcome

torch.set_num_threads(1)
root = Path(sys.argv[1])
out = Path(sys.argv[4]) if len(sys.argv)>4 else root/'r94'
manifest = json.loads((root/'r92/manifest.json').read_bytes())
pins = json.loads((root/'r91/plan.json').read_bytes())['pins']
def checkpoint(k):
    f = Path(next(f for f,h in pins.items() if h == manifest['models'][k]))
    assert sha256_file(f) == manifest['models'][k]
    return arena.load_checkpoint(f)

def init():
    assert __debug__
    m = yn.anchor_checkpoint(checkpoint('A2'))
    target = out/'A2-clock.pt'
    with target.open('xb') as f:
        torch.save(m,f)
    print(sha256_file(target))

@torch.no_grad()
def history():
    f = root/'r92/offers.gz'
    assert sha256_file(f) == manifest['files']['offers.gz']
    rows = list(map(json.loads,gzip.open(f)))
    x = batch(rows)
    a2 = arena.build_model_from_checkpoint(checkpoint('A2')).eval()
    model = arena.build_model_from_checkpoint(arena.load_checkpoint(out/'A2-clock.pt')).eval()
    assert torch.equal(live(a2,x),live(model,x))
    ref = arena.build_model_from_checkpoint(checkpoint('P')).eval()
    trial = yn.anchor_checkpoint(checkpoint('P'))
    trial['model'].update(checkpoint('A2')['model'])
    mix = arena.build_model_from_checkpoint(trial).eval()
    delta = (isolated_logp(a2,ref,*x,deck_counts=[r['size'] for r in rows])-live(mix,x)).abs().max().item()
    assert delta < 1e-6
    db = cards.CardDB(Path('D:/CyberWS CH-0.7/Weiss Schwarz_Data/StreamingAssets/Cards'))
    decks = arena.load_decks(db,Path('D:/CyberWS CH-0.7'),['tuizi','xingta'])
    models = {k:arena.build_model_from_checkpoint(yn.anchor_checkpoint(checkpoint(k))).eval() for k in ['P','A']}
    results=[]
    for seed,k,learner,seq,*_ in json.loads((root/'r92/conversion.json').read_bytes())['edge']:
        old = json.load(gzip.open(root/'r91/eval'/f'R91{k}{seed}.json.gz'))
        j=old['job']
        current = model if k=='A2' else models[k]
        kw = dict(opponent_model=models['P'])
        job=gate.layered_v2_job(j['episode'],decks,j['decks'],seed=seed,seat=j['seat'],first=j['first'],
            opponent_mode='frozen_eval',model=current,db=db,opponent_sha=gate.weights(models['P']),
            model_yesno=True,model_choose=True,**kw)
        rec=gate.collect_layered_v2(job,db,decks,current,**kw)
        with gzip.open(out/(j['episode']+'.json.gz'),'xt') as f: json.dump(rec,f)
        assert len(old['rows'])==len(rec['rows']),str(rec.get('reasons'))
        assert old['final']==rec['final']
        for orig,new in zip(old['rows'],rec['rows']):
            assert all(orig.get(s)==new.get(s) for s in ('before','after','menu','mask','index','answer','prob','receipt','moves'))
        gate.verify_layered_v2(rec,job,current,db,decks,replay=True,**kw)
        row=rec['rows'][seq]
        tx=rec['programs'][row['parent']-1]
        label=outcome(rec,row,tx)
        events=tx.get('search_risk_v1',[])
        assert [u['result'] for u in events]=={'decline':[],'no_selection_request':['no_target'],'refresh_loss':['take_last']}[label]
        if events:
            bad=deepcopy(tx)
            bad['search_risk_v1'][0]['result']='skip_last'
            try: gate.verify_search_risk(bad,rec['rows'])
            except ValueError:pass
            else:raise AssertionError('wrong risk accepted')
            bad=deepcopy(tx)
            bad['search_risk_v1'][0]['pre']['options']={'choose':'safe'}
            try: gate.verify_search_risk(bad,rec['rows'])
            except ValueError:pass
            else:raise AssertionError('wrong pre-choice labels accepted')
        results.append([seed,k,seq,label,events])
    return dict(rows=len(rows),max_error=delta,cases=results)

@torch.no_grad()
def dry():
    ck=out/'A2-clock.pt'
    audit=json.loads((out/'audit/independent_audit_manifest.json').read_bytes())
    assert audit['admitted'] and audit['replay_verified']
    model=arena.build_model_from_checkpoint(arena.load_checkpoint(ck)).eval()
    data=out/'data'
    manifest=json.loads((data/'manifest.json').read_bytes())
    traj=[]
    for e in manifest['episodes']:
        raw=data/e['raw_path']
        assert sha256_file(raw)==e['raw_sha256']
        traj.append(rlc.build_learner_trajectory(json.loads(raw.read_bytes())))
    assert gate.trajectories_digest(traj)==audit['trajectories_digest']
    updater=ppo.PPOUpdater(model,ppo.PPOConfig(min_episodes=16,category_mix_eps=0.,
                                              model_yesno=True,model_choose=True))
    kwargs=dict(rollout_manifest_path=data/'manifest.json',
                audit_manifest_path=out/'audit/independent_audit_manifest.json',
                expected_audit_sha256=sys.argv[3],expected_checkpoint_sha=sha256_file(ck),
                require_admission_binding=True)
    before=gate.weights(model)
    diag=updater.validate_update_inputs(traj,**kwargs)
    # Alter just a frozen buffer in a disposable in-memory copy.
    bad=deepcopy(model)
    bad.clock_v1_head_w[0,0]+=1
    try:ppo.PPOUpdater(bad,updater.config).validate_update_inputs(traj,**kwargs)
    except ppo.PPOUpdateGateError as error:rejection=str(error)
    else:raise AssertionError('anchor substitution passed')
    ts=[t for tr in traj for t in tr.transitions]
    cfg=dict(batch_size=len(ts),normalize_advantages=True,category_mix_eps=0.0,clip_epsilon=.2,
             value_loss_coefficient=.5,entropy_coefficient=.01)
    step=runner.run_step0_dry_run(model,ts,cfg)
    assert before==gate.weights(model) and updater.total_updates_executed==0
    return dict(step0=step,episodes=len(traj),anchor_rejected=rejection,
                max_lp=diag['max_behavior_logp_err'],max_value=diag['max_old_value_err'],
                searches=sum(bool(t.yesno_v1 and t.yesno_v1[9] and t.yesno_v1[13]) for t in ts))

if __name__=='__main__':
    mode=sys.argv[2]
    if mode=='init':init()
    else:
        result={'history':history,'dry':dry}[mode]()
        with (out/('bound.json' if mode=='dry' else mode+'.json')).open('x') as f:json.dump(result,f,indent=2)
        print(result)
