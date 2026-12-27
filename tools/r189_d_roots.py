"""Replay three bounded prefixes and one candidate each. Never finish a game."""
import gzip
import json
from collections import Counter
from pathlib import Path
import torch
from r188 import r

OLD = Path("D:/temp/ws-d11-native-9bfda18/r189-ac3")
ROOTS = [(20,75,5,76009),(124,79,0,80045),(225,77,5,78103)]


@torch.inference_mode()
def check():
    r.DECK_POOL = ["xingta","mxd","airen_v2","jukufll"]
    r._init_worker(str(r.CHAMP_CKPT),engine_v2=True)
    for n,decision,index,seed in ROOTS:
        a = json.loads(gzip.decompress((OLD/f"C{n:04d}.audit.gz").read_bytes()))
        spec = a["game"]["spec"]
        gs = r.ls.TrackedState(r._DB,[r._DECKS[k] for k in spec[1:3]],seed=spec[0])
        gs.moves = []
        eng = r.g.StrictEngine(gs,spec[0],deck_reorder=True)
        eng.clock_audit = eng.slot_enabled = True
        eng.protected_seats = {1,2}
        eng.rule_audit = Counter()
        eng.episode = "prefix"
        eng.rows = [{"seq":0}]
        eng.ability_trace = []
        eng.attack_observer = lambda *_:None
        gen = eng.play_game(first_player=spec[3]-1)
        req = next(gen)
        for j,(e,answer) in enumerate(zip(a["events"],a["answers"])):
            assert req["t"]==answer[0] and len(gs.moves)==answer[3],(j,req["t"],answer[0])
            if e.get("decision")==decision:
                break
            eng.rows.append({"seq":j})
            req = gen.send(answer[1])
        assert e.get("decision")==decision and not gs.game_over
        p = req["p"]
        search = r.make_search(r._MODEL,r._DB,r._DECK_IDS[spec[p]],r._DECK_IDS[spec[3-p]],
                               r.POLICIES["v4"],backend="serial")
        acts = r.a.enumerate_actions(eng,req)
        frame,prior = r.project(eng,req,acts,decision,search)
        old = next(b for b in e["branches"] if b["index"]==index and b["seed"]==seed)
        before = r.snapshot(gs)
        audit = dict(index=index,seed=seed,answers=[])
        it = search._branch_steps(frame,index,seed,audit)
        f = it.gi_frame
        try:
            next(it)
            raise AssertionError("serial branch unexpectedly suspended")
        except StopIteration as end:
            value = end.value
        branch = f.f_locals["eng"]
        assert r.snapshot(gs)==before and not branch.gs.game_over
        print(json.dumps(dict(game=n,decision=decision,index=index,seed=seed,
            card=e["projected"][index]["card"],matches=audit["answers"]==old["answers"],
            old=old["value"],value=value,residue=[(c.id,c.uid) for c in branch.gs.effect_zone.cards],
            moves=[m for m in branch.gs.moves if "effect" in m[1:]][:14])),flush=True)
        gen.close()


if __name__=="__main__":
    check()
