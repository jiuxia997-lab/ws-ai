"""Frozen plans and fresh supervision for R180."""
from concurrent.futures import ProcessPoolExecutor
import random
import sys
import torch
from r180_replay import OUT,PREV,old,r,read,write,verify
from r178_roots import replay
from r179_cache import extract
from action_afterstate import public_view

RULES = dict(seed=180,minimum=dict(games=12,agree=50,high=10,changes=4),
    grades="net>0; keep>=.95; unsupported <=.05; positive net in >=2 decks, transfer positive in >=2 folds for new methods",
    compare="vs B: errors -2 at >=80% changes; or net or absorbed +2 with keep no more than 1pp lower; or >=2 extra positive decks at net within 2. Allow qualified B.",
    selection="best eligible net, then precision, then absorption. No per-deck thresholds.",
    calibration="3-way softmax on held-out R179 g1 and valid g2 predictions; learn cross and within risks",
    threshold="dev-only cross/within cutoffs, maximize net + .5 absorbed subject to .96 retention; fixed application",
    shift="max absolute unsupported class count change / menus <=.05 per group",
    cluster="2000 whole-game bootstrap draws, seed 180, 95% percentile",
    G2="absorption >=.2; keep >=.95; non-target keep >=.99; net positive; shift <=.05; all safety checks and 85 assets")


def freeze():
    assert read(OUT/"after.json")["result"]["valid"]
    historical = read(PREV/"plan.json")["parts"]
    parts = dict(train=historical["train"],dev=historical["dev"],
        calibration=historical["g1"]+[g["spec"] for g in read(PREV/"g2/games.json") if g["valid"]])
    decks = list(old.SEEN)
    rng = random.Random(180)
    for j,tag in enumerate(("g1","g2")):
        grid = [(x,decks[(i+k)%8],1+(i+m)%2) for i,x in enumerate(decks)
            for m,k in enumerate((0,2,3,7) if j==0 else (0,1,5,6))]
        rng.shuffle(grid)
        parts[tag] = [[1801000000+10000*j+i,*spec] for i,spec in enumerate(grid)]
    seeds = [s[0] for rows in parts.values() for s in rows]
    assert len(set(seeds))==len(seeds)
    assert r.digest(PREV/"candidate.pt")==read(PREV/"candidate.json")["sha"]
    write(OUT/"plan.json",dict(parts=parts,rules=RULES,folds=[decks[i:i+2] for i in range(0,8,2)],
          parent=r.digest(r.CHAMP_CKPT),
          protected=read(OUT/"before.json")["protected"]))


def sample(job):
    tag,spec = job
    result,rows = old.game(spec)
    with (OUT/tag/f"{spec[0]}.pt").open("xb") as f:
        torch.save(dict(game=result,rows=rows if result["valid"] else []),f)
    return result


def rebuild(spec,labels):
    guard,rows = {},[]
    def visit(z,frame,search):
        rows.append(extract(z,frame,guard))
    replay(spec,visit,records=labels,project_view=public_view)
    with (OUT/"features"/f"{spec[0]}.pt").open("xb") as f:
        torch.save(rows,f)
    return len(rows)


def cache(job):
    tag,spec = job
    data = torch.load(OUT/tag/f"{spec[0]}.pt",weights_only=False)
    return rebuild(spec,data["rows"]) if data["game"]["valid"] else 0


def load(tag):
    rows = []
    for spec in read(OUT/"plan.json")["parts"][tag]:
        file = (OUT if tag in ("g1","g2") else PREV)/"features"/f"{spec[0]}.pt"
        if not file.exists() and tag in ("g1","g2"):
            assert not torch.load(OUT/tag/file.name,weights_only=False)["game"]["valid"]
            continue
        for z in torch.load(file,weights_only=False):
            assert z["seed"]==spec[0]
            z["decks"] = spec[1:3]
            rows.append(z)
    return rows


def run(tag):
    if tag=="g1":
        freeze()
    else:
        assert tag=="g2" and read(OUT/"frozen.json")["sha"]==r.digest(OUT/"candidate.pt")
        assert read(OUT/"g1.json")["upper"]>=.2
    jobs = [(tag,s) for s in read(OUT/"plan.json")["parts"][tag]]
    (OUT/tag).mkdir()
    (OUT/"features").mkdir(exist_ok=True)
    with ProcessPoolExecutor(8,initializer=old.init) as pool:
        games = []
        for result in pool.map(sample,jobs):
            games.append(result)
            if len(games)%8==0:
                print(tag,len(games),sum(g["valid"] for g in games),sum(g["labels"] for g in games),flush=True)
        write(OUT/tag/"games.json",games)
        print("cached",sum(pool.map(cache,jobs)))


if __name__=="__main__":
    run(sys.argv[1])
