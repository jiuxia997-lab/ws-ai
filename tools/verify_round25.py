"""Targeted, read-only R25 tests against the archived ledgers."""
import copy
import json
from pathlib import Path
import sys
if not __debug__: raise RuntimeError("enable assertions")
repo,root=map(Path,sys.argv[1:3])
sys.path.insert(0,str(repo/'trainer/sim'))
import native_shadow as c
import native_transactions as tx


def read(run):
    folder=root/run
    trace=list(map(json.loads,(folder/'native_policy.jsonl').read_bytes().splitlines()))
    log=(folder/'ws_train.log').read_text(encoding="utf8")
    rel=[json.loads(l.split(' REL ')[1]) for l in log.splitlines() if ' REL ' in l]
    return trace,log,rel


trace,log,rel=read('r21run2')
opened,ends,_=tx.ledger(trace,*tx.read_log(log),1)
assert c.selected_cycle(rel,62,opened,ends)==[64,3,66,71]
for seq,change,reason in [
        (64,dict(chosen=56),'chosen'),(64,dict(pool=[55]),'item'),
        (71,dict(kind='check'),'drain'),(65,dict(effect=6),'reuse'),
        (65,dict(item=dict(rel[64]['item'],source=12)),'item'),
        (65,dict(item=dict(rel[64]['item'],ability=4)),'item'),
        (66,dict(kind='resolve'),'completion'),(65,dict(offset=20),'effect'),
        (71,dict(pool=[55]),'drain'),(71,dict(phase='other'),'queue context')]:
    rows=copy.deepcopy(rel)
    rows[seq-1].update(change)
    try:c.selected_cycle(rows,62,opened,ends)
    except ValueError as e:assert str(e)=='shadow: '+reason,(seq,e)
    else:raise AssertionError(seq)
    print(seq,reason)

trace,log,rel=read('r22run1')
for seq,change,reason in [
        (61,dict(session='wrong'),'relation identity'),(61,dict(seat=2),'relation identity'),
        (61,dict(episode=7),'relation identity'),(61,dict(turn=55),'payment context'),
        (62,dict(phase='bad'),'payment context'),(11,dict(turn=33),'payment context'),
        (11,dict(phase='bad'),'payment context'),(59,dict(offset=57),'payment linkage'),
        (61,dict(payment=28),'self payment tree'),(62,dict(amount=0),'stock order'),
        (61,dict(call=27),'missing or duplicate relation')]:
    lines=log.splitlines()
    j,=[j for j,l in enumerate(lines) if ' REL ' in l and json.loads(l.split(' REL ')[1])['seq']==seq]
    lines[j]=lines[j].split(' REL ')[0]+' REL '+json.dumps(dict(rel[seq-1],**change))
    bad='\n'.join(lines)
    for verify in (tx.relations,c.compare):
        try:result=verify(trace,bad,1)
        except ValueError as e:assert str(e)=='transaction: '+reason,(seq,e)
        else:
            assert any(x[2]=='transaction: '+reason for x in result['unverified']),(seq,result.get('unverified'))
            assert all(p['payment']!=(2 if seq==11 else 16)
                       for key in ('payments','compound','stock_self') for p in result.get(key,[]))
    print(seq,reason)
