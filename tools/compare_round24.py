"""Offline only. python -B tools/compare_round24.py REPO RUN_ROOT"""
from pathlib import Path
import hashlib, sys, json, copy, torch
if not __debug__: raise RuntimeError("enable assertions")
repo,b=map(Path,sys.argv[1:3])
sys.path.insert(0,str(repo/'trainer/sim'))
import native_mixed as mix, native_shadow as shadow
torch.set_num_threads(1)
db=next((b/'client').glob('**/S133/CardData.txt'))
ck=b/'r19/r19-test-v2.pt'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
index=b/'r24/inputs.json'
assert sha(index)=='1e796a5832e6e8833ad25374cb566dec065a3ba08d7e16de75e03de175734bc7'
def negative_probe(trace,log):
    lines=log.splitlines()
    j,=[i for i,s in enumerate(lines) if " TX_ARRIVAL " in s]
    cases={"missing":lines[:j]+lines[j+1:], "duplicate":lines[:j]+[lines[j]]+lines[j:],
           "reordered":lines[:j]+[lines[j+1],lines[j]]+lines[j+2:]}
    for label,seq,change in [
        ("wrong object",0,dict(reference=-1)), ("stale uid",0,dict(current_uid=-1)),
        ("offset",0,dict(offset=99)), ("parent",0,dict(parent=0)),
        ("session",0,dict(session="other")), ("sequence",0,dict(seq=2)),
        ("wrong destination",2,dict(to="scry")), ("final location",7,dict(located=True)),
        ("missing parent return",8,dict(event="interrupted"))]:
        tag=" TX " if seq else " TX_ARRIVAL "
        bad=lines.copy()
        for n,line in enumerate(lines):
            if tag not in line:continue
            prefix,data=line.split(tag,1)
            row=json.loads(data)
            if not seq or row["seq"]==seq:
                bad[n]=prefix+tag+json.dumps(dict(row,**change))
                break
        cases[label]=bad
    expected={'missing': 'shadow: arrival seal', 'duplicate': 'shadow: arrival seal', 'reordered': 'shadow: arrival seal', 'wrong object': 'shadow: arrival identity', 'stale uid': 'shadow: intermediate', 'offset': 'shadow: arrival identity', 'parent': 'shadow: arrival identity', 'session': 'shadow: arrival identity', 'sequence': 'shadow: arrival identity', 'wrong destination': 'shadow: move result', 'final location': 'shadow: intermediate', 'missing parent return': 'shadow: fixture context'}
    reasons={}
    for label,bad in cases.items():
        try:shadow.directed(trace,"\n".join(bad))
        except ValueError as e:
            assert str(e)==expected[label],(label,e)
            reasons[label]=str(e)
        else:raise AssertionError(label)
    assert reasons==expected
    return reasons


results={}
for run,meta in json.loads(index.read_bytes()).items():
    q=b/run
    plan=b/('r24/probe.json' if run=='r24probe1' else run[:3]+'/freeze'+run[-1]+'.json')
    assert sha(plan)==meta['freeze']
    f=json.loads(plan.read_bytes())
    hashes=meta['hashes']
    assert all(sha(q/n)==v for n,v in hashes.items())
    assert sha(ck)==f['policy']
    trace=mix.native.records(q/'native_policy.jsonl')
    log=(q/'ws_train.log').read_text(encoding='utf8')
    try:
        report=mix.inspect(q,ck,f,evidence_sha=hashes,card_data=db)
        assert report['training_eligible'] is False
        a=report['status']
    except ValueError as exc:
        a='rejected: '+str(exc)
    if run=='r24probe1':
        fp=json.loads((q/'fingerprints.json').read_bytes())
        assert all(fp[k].lower()==f[k] for k in ('assembly','plugin','p1','p2','config'))
        assert 'directed_refresh_probe' in log and a.startswith('rejected')
        c=shadow.directed(trace,log)
        c['negatives']=negative_probe(trace,log)
    else:
        c=shadow.compare(trace,log,f['seat'])
        predictions=mix.native.records(q/'predictions.jsonl')
        model=mix.native.load_policy(ck)
        def audit(rows):
            with torch.inference_mode():
                return mix.native.audit(trace,rows,model=model,policy_sha=f['policy'],sample_seed=f['sample_seed'])
        def reasons(result):
            return result['failures']+[v for e in result['episodes'] for v in e['failures']]
        outcome=audit(predictions)
        c['learning_failures']=reasons(outcome)
        if run=='r21run2':
            assert not reasons(outcome) and a=='candidate_only'
            for field in ['probability','mask']:
                altered=copy.deepcopy(predictions)
                if field=='mask':altered[0]['mask'][0]=False
                else:altered[0]['behavior']['probability']=-1
                failures=reasons(audit(altered))
                expected="prediction_mask_mismatch" if field=="mask" else "sampling mismatch: behavior"
                assert failures and expected in failures[0],failures
                c[field+'_negative']=failures[0]
    assert c['training_eligible'] is False
    results[run]=dict(A=a,C=c)
print(json.dumps(results,indent=2))
