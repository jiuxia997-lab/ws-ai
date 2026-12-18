"""Only re-evaluate the missing frozen parent on the R78 conditions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, os, json, hashlib, gzip, traceback
import arena, cards, training_gate as gate, torch

root = Path(sys.argv[1]).resolve()
src = root.parent/'r78-replay'
read = lambda f: json.loads(f.read_bytes())
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
ck = src/'A.pt'

def candidate(k):
    return src/k/'run/checkpoints'/f'r78_{k}_candidate.pt'

def check():
    frozen = read(src/'frozen.json')
    for k in 'AB':
        assert sha(candidate(k)) == frozen['pins'][k]
    assert sha(ck) == read(src/'risk_pre.json')['A']['sha'] == read(src/'A/run/summary.json')['starting_checkpoint_sha256']
    for path,h in read(src/'plan.json')['pins'].items():
        assert sha(Path(path)) == h
    conditions = frozen['conditions']
    assert len(conditions)==512 and {q['seed'] for q in conditions}==set(range(7860001,7860513))
    return conditions

def prepare():
    global db,decks,model
    torch.set_num_threads(1)
    game=Path(os.environ['WS_GAME_ROOT'])
    db=cards.CardDB(game/'Weiss Schwarz_Data/StreamingAssets/Cards')
    decks=arena.load_decks(db,game,['tuizi','xingta'])
    sys.path.insert(0,str(Path('tools').resolve()))
    from r47_c4_collect import c2e
    model=c2e.strict_load_model(ck,arena.effect_fingerprint(db,decks))[0].eval()

@torch.inference_mode()
def run(c):
    item=dict(cond=c,valid=False)
    try:
        job=gate.layered_v2_job('R79P'+str(c['seed']),decks,c['decks'],seed=c['seed'],
                seat=c['seat'],first=c['first'],opponent_mode='heuristic',model=model,db=db,
                checkpoint_sha=sha(ck),model_yesno=True,model_choose=True)
        rec=gate.collect_layered_v2(job,db,decks,model)
        file=root/'eval'/(job['episode']+'.json.gz')
        with gzip.open(file,'xt',compresslevel=1) as f:
            json.dump(rec,f,separators=(',',':'))
        item.update(sha=sha(file),win=int(rec['reward']==1),reasons=rec['reasons'])
        assert rec['terminated'] and not rec['truncated'] and not rec['training_eligible']
        item['audit']=gate.verify_layered_v2(rec,job,model,db,decks,replay=True)
        item['valid']=True
    except Exception:
        item['error']=traceback.format_exc()
    return item

if __name__=='__main__':
    conditions=check()
    with (root/'plan.json').open('x') as f:
        json.dump(dict(parent=sha(ck),frozen=sha(src/'frozen.json'),runner=sha(Path(__file__)),
                  comparison='Posthoc paired A-P primary; B-P sensitivity, same seeds, no replacement; exact McNemar and paired bootstrap 10000 seed 795601. Fixed P menus, no updates.'),f)
    (root/'eval').mkdir()
    with (root/'parent.jsonl').open('x') as f, ProcessPoolExecutor(14,initializer=prepare) as pool:
        for i,item in enumerate(pool.map(run,conditions),1):
            print(json.dumps(item),file=f,flush=True)
            if i%64==0:print(i,flush=True)
    check()
