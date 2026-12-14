"""R23 development regression only. python -B tools/verify_round23.py REPO RUN_ROOT"""
import sys, json, hashlib, copy
from pathlib import Path
if not __debug__: raise RuntimeError("assertions required")
repo,b=map(Path,sys.argv[1:3])
sys.path.insert(0,str(repo/'trainer/sim'))
import native_mixed as mix, native_transactions as nt, native_blockers
import torch
torch.set_num_threads(1)
db=next((b/'client').glob('**/S133/CardData.txt'))
ck=b/'r19/r19-test-v2.pt'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
archive=b/'r22/R22-native.zip'
manifest=b/'r22/R22-native.manifest.json'
plan=b/'r22/plan.json'
assert sha(archive)=='23ffde0fcfdd384b08f4be4eac6eb73c9dbcaae560dd2282ea1d5c5d50430db0'
assert sha(manifest)=='bcee47793d318b28d95544869aa45f47ef4b085036c676402a365578a88a6531'
assert sha(plan)=='54b7a4c4dcc36deb52ea871cdde0dba0a617d96088b19fa7e9ae9521d7406b84'
expected=set("com.ws.train.cfg fingerprints.json lifecycle.jsonl LogOutput.log native_policy.jsonl predictions.jsonl server.err server.log summary.json unity-player.log ws_train.log".split())
for i in (1,2):
    q=b/f'r22run{i}'
    hashes={Path(x['path']).name:x['sha256'] for x in json.loads((b/'r22/R22-native.manifest.json').read_bytes()) if x['path'].startswith(q.name+'/')}
    assert set(hashes)==expected
    assert all(sha(q/k)==v for k,v in hashes.items())
    trace=mix.native.records(q/'native_policy.jsonl')
    log=(q/'ws_train.log').read_text(encoding='utf8')
    f=json.loads((b/f'r22/freeze{i}.json').read_bytes())
    assert f==json.loads(plan.read_bytes())["runs"][i-1]
    try:mix.inspect(q,ck,f,evidence_sha=hashes,card_data=db)
    except ValueError as e:
        import traceback
        reason,stage = ("incomplete auto","passive_queue") if i==1 else ("move result","reveal_discard")
        assert str(e)=="transaction: "+reason and stage in [x.name for x in traceback.extract_tb(e.__traceback__)], e
        print(i,'reject',stage,e)
    else:raise AssertionError('unexpected admission')
    result=nt.relations(trace,log,1)
    events,windows=nt.read_log(log)
    opened,ends,_=nt.ledger(trace,events,windows,1)
    rel=[json.loads(l.split(" REL ",1)[1]) for l in log.splitlines() if " REL " in l]
    for proof in result["stock_self"]:
        cid=proof["payment"]
        a=opened[proof["parent"]]
        start,=[x for x in rel if x.get("payment")==cid and x["kind"]=="payment"]
        rows=rel[start["seq"]-3:start["seq"]+2]
        assert [x["kind"] for x in rows]==["check","use_effect","payment","stock","stock_return"]
        assert all(x[k]==a[k] for x in rows for k in ("session","episode","seat","turn","phase"))
        assert opened[cid]["offset"]==ends[cid]["offset"]==start["offset"]
        assert proof["status"]=="payment_only"
    print(result.get('stock_self'),result.get('unverified'))
    assert [x['payment'] for x in result['stock_self']]==([16,28] if i==1 else [93])
    if i==2:continue
    def mutate(tag,seq,patch):
        lines=log.splitlines()
        changed=0
        for j,line in enumerate(lines):
            if tag not in line:continue
            pre,raw=line.split(tag,1)
            row=json.loads(raw)
            if row['seq']!=seq:continue
            changed+=1
            row.update(patch)
            lines[j]=pre+tag+json.dumps(row)
        assert changed==1
        return '\n'.join(lines)
    for tag,seq,patch in [(' REL ',62,dict(amount=2)),(' REL ',63,dict(stock=[46])),
        (' TX ',36,dict(source=48)),(' TX ',37,dict(located=False)),(' TX ',38,dict(done=False)),
        (' TX ',38,dict(paid=[4,4])),(' TX ',36,dict(parent=28)),(' TX ',40,dict(located=False)),
        (' TX ',41,dict(line=4)),(' REL ',61,dict(payment=28))]:
        bad=mutate(tag,seq,patch)
        try:v=nt.relations(trace,bad,1)
        except ValueError as e:
            assert seq==36 and str(e)=="transaction: "+("completion" if "source" in patch else "parent"), e
        else:
            reason={62:"stock order",63:"wrong debit",37:"payment movement",61:"self payment tree",
                    38:"partial or repeated payment",40:"partial or repeated payment",41:"partial or repeated payment"}[seq]
            assert [61,"payment","transaction: "+reason] in v["unverified"]
            assert [x["payment"] for x in v.get("stock_self",[])]==[28]
        print('refused',seq,patch)
    assert nt.unresolved('time MIXED_REJECT unknown',[])==['unknown']
