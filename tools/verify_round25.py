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

for rows,returns,why in [(rel[:70],ends,"missing drain"),(rel,{i:z for i,z in ends.items() if i!=3},"missing effect return")]:
    try:c.selected_cycle(rows,62,opened,returns)
    except ValueError as e:assert str(e)=="shadow: "+why
    else:raise AssertionError(why)
    print(why)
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

import collections, hashlib
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
index=root/'r25/inputs.json'
assert digest(index)=='765231520f0c9d13fb609ebf80540b29118b29a73a6663ac65fd53b395a131a2'
q=root/'r25probe1'
assert all(digest(q/k)==v for k,v in json.loads(index.read_bytes()).items())
plan=root/'r25/probe.json'
assert digest(plan)=='7c44613af454c657a6fc3093eba68cacaed3dcf94bc7f255e2d0984a7bccf5ae'
f=json.loads(plan.read_bytes())
fp=json.loads((q/'fingerprints.json').read_bytes())
assert all(fp[k].lower()==f[k] for k in ('plugin','assembly','config','p1','p2'))
assert fp['weights'].lower()==f['policy']
trace,log,rel=read(q.name)
assert 'MIXED_REJECT directed_swap_probe' in log
assert [l.split('REL_END ')[1] for l in log.splitlines() if 'REL_END ' in l]==[f'events={len(rel)}']
assert all(x["seq"]==i for i,x in enumerate(rel,1))
models={}
teachers=[]
for j,x in enumerate(rel):
    if x['kind']!='swap':continue
    end=rel[j+1]
    assert sum(y.get('request')==x['seq'] for y in rel)==1
    if x['origin']=='model':
        assert x['decision'] not in models
        models[x['decision']]=c.model_swap(trace,x,end)
    else:
        assert x['origin']=='teacher_window' and x['window']==17 and x['offset']==290
        assert x['caller']=='<PositionCardAsAttacker>d__73'
        teachers.append((x,c.swap_pair(x,end)))
assert {x["decision"] for x in trace if x["event"]=="execution" and x["action"]["kind"]=="move"}==set(models)
print("model",collections.Counter(models.values()))
assert [v for x,v in teachers]==['empty','occupied']
def negative(reason,fn,*args):
    try:fn(*args)
    except ValueError as exc:assert str(exc)=='shadow: '+reason,(reason,exc)
    else:raise AssertionError(reason)
    print("refused",reason)
a,z=rel[97:99]
for change,reason in [(dict(can=[True,False]),"mobility"),(dict(can=[False,True]),"mobility"),
                      (dict(origin="unknown"),"swap provenance"),(dict(call=2),"swap provenance"),
                      (dict(decision=5),"model owner")]:
    negative(reason,c.model_swap,trace,dict(a,**change),z)
negative("swap successor",c.swap_pair,a,dict(z,objects=a["objects"]))
negative("swap envelope",c.swap_pair,a,dict(z,request=0))
negative("swap envelope",c.swap_pair,a,dict(z,kind="missing"))
def predictions(run):
    return list(map(json.loads,(root/run/'predictions.jsonl').read_bytes().splitlines()))
ps=predictions(q.name)
for a in rel:
    if a["kind"]!="swap" or a["origin"]!="model": continue
    frame,receipt=trace[a["offset"]:a["offset"]+2]
    pred,=[p for p in ps if p["identity"]==[a["session"],a["episode"],a["decision"]]]
    assert pred["candidate_order"]==frame["actions"] and pred["index"]==receipt["index"]
    assert pred["behavior"]["source"]==receipt["source"] and pred["policy_sha256"]==f["policy"]
    assert pred["mask"][pred["index"]] is True
assert sum(x["kind"]=="swap_return" for x in rel)==len(models)+len(teachers)
pair=tx.read_log(log)[1][17]
proof=c.control(trace,ps,pair,f['policy'])
board=trace[288]['me']['stage'][:]
calls=[]
for x,shape in teachers:
    u,v=map(c.SLOTS.index,x["slots"])
    assert [board[u],board[v]]==[o["template"] if o else "" for o in x["objects"]]
    board[u],board[v]=board[v],board[u]
    calls.extend([k+str(o["uid"] if o else "-") for k,o in zip(("swap_from:","swap_to:"),x["objects"])])
assert board==trace[292]['me']['stage'] and calls==proof["calls"]
print("teacher",proof)
for i,change,why in [(289,dict(reason="unapproved"),"teacher authority"),
                     (291,dict(phase="enter"),"duplicate control"),
                     (292,dict(event="terminal"),"control recovery"),
                     (293,dict(index=-1),"resume receipt")]:
    bad=trace.copy();bad[i]=dict(trace[i],**change)
    negative(why,c.control,bad,ps,pair,f["policy"])
negative("control reuse",c.control,trace,ps+[ps[136]],pair,f["policy"])
negative("teacher sampling",c.control,trace,ps[:136]+[dict(ps[136],index=0)]+ps[137:],pair,f["policy"])
for run in json.loads((root/'r24/inputs.json').read_bytes()):
    if run.startswith('r19'):continue
    t,l,_=read(run)
    for number,events in tx.read_log(l)[1].items():
        if events[0]["kind"]!="teacher_main":continue
        try:result=c.control(t,predictions(run),events,f['policy'])
        except (KeyError,ValueError) as e:result=str(e)
        print(run,number,result)
