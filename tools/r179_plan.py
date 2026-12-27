"""Immutable split and budget for R179. Never append replacements."""
from concurrent.futures import ProcessPoolExecutor
import random
import sys
import torch
from r178_roots import PARTS, BASE, a, old, r, OUT as HISTORY, verify, read, write

OUT = HISTORY.parent/"r179"
KINDS = ["main_action","clock","climax_play","attack_mode"]
RULES = dict(min_pairs=50,min_sign=10,min_games=12,min_high=12,balanced=.60,
    retention=.95,mode_retention=.985,rank_noninferiority=.03,unsupported_shift=.05,
    decks="positive overall after removing best deck; >=2 positive decks",
    comparison="D vs C: higher net with retention within 1pp, or >=2 fewer losses with net within 2, or cluster lower rank gain >0. Prefer qualified C if D fails.",
    policy="dev max net at retention >=.96 (.99 mode), ties favor fewer losses; C original cut also recorded",
    probes="archived R177-context and R178-relation 48 SiLU; D same 8 epochs with public afterstate, identical paired Huber",
    bootstrap="paired whole games 2000 draws, seed 179, percentile 95%",
    g2="high >=.20, keep >=.95, non-target >=.99, net>0, no >5pp unsupported class shift, no safety errors")


def freeze():
    OUT.mkdir()
    prior = read(HISTORY/"summary.json")
    assert r.digest(BASE)==prior["plan"]["config"]["parent"]
    assert r.digest(HISTORY/"probes.pt")==prior["probe_sha256"]
    decks = list(old.SEEN)
    rng = random.Random(179)
    parts = {k:PARTS[k] for k in ("train","dev")}
    for j,tag in enumerate(("g1","g2")):
        spec = [(x,decks[(i+offset)%8],1+(i+k)%2) for i,x in enumerate(decks)
                for k,offset in enumerate((0,1,3,6) if j==0 else (0,2,5,7))]
        rng.shuffle(spec)
        parts[tag] = [[1791000000+10000*j+i,*row] for i,row in enumerate(spec)]
    seeds = [x[0] for part in parts.values() for x in part]
    assert len(seeds)==len(set(seeds))
    write(OUT/"plan.json",dict(parts=parts,rules=RULES,base=r.digest(BASE),
        archive=r.digest(HISTORY/"probes.pt"),protected=verify()["protected"]))


def job(pair):
    tag,spec = pair
    game,rows = old.game(spec)
    with (OUT/tag/f"{spec[0]}.pt").open("xb") as f:
        torch.save(dict(game=game,rows=rows if game["valid"] else []),f)
    return game


def sample(tag):
    plan = read(OUT/"plan.json")
    assert plan["rules"]==RULES and r.digest(BASE)==plan["base"]
    if tag=="g2":
        candidate = read(OUT/"candidate.json")
        assert candidate["sha"]==r.digest(OUT/"candidate.pt")
        assert read(OUT/"g1-report.json")["upper"]>=.20
    (OUT/tag).mkdir()
    with ProcessPoolExecutor(8,initializer=old.init) as pool:
        games = []
        for g in pool.map(job,[(tag,s) for s in plan["parts"][tag]]):
            games.append(g)
            if len(games)%8==0:
                print(tag,len(games),sum(z["valid"] for z in games),sum(z["labels"] for z in games),flush=True)
    write(OUT/tag/"games.json",games)


if __name__=="__main__":
    tag = sys.argv[1]
    assert tag in ("g1","g2")
    if tag=="g1":
        freeze()
    sample(tag)
