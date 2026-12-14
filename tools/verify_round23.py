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
for i in (1,2):
    q=b/f'r22run{i}'
    hashes={Path(x['path']).name:x['sha256'] for x in json.loads((b/'r22/R22-native.manifest.json').read_bytes()) if x['path'].startswith(q.name+'/')}
    assert all(sha(q/k)==v for k,v in hashes.items())
    trace=mix.native.records(q/'native_policy.jsonl')
    log=(q/'ws_train.log').read_text(encoding='utf8')
    f=json.loads((b/f'r22/freeze{i}.json').read_bytes())
    try:mix.inspect(q,ck,f,evidence_sha=hashes,card_data=db)
    except ValueError as e:print(i,'reject',e)
    else:raise AssertionError('unexpected admission')
    result=nt.relations(trace,log,1)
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
        except ValueError:pass
        else:assert not any(x['payment']==16 for x in v.get('stock_self',[]))
        print('refused',seq,patch)
    assert nt.unresolved('time MIXED_REJECT unknown',[])==['unknown']
