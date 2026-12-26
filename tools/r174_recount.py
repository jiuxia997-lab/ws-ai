"""Independent paired recount. No imports from the game driver."""
from collections import Counter
import json
import math
from pathlib import Path

from r174_verify import BASE, digest, verify

DECKS = "tuizi xingta airen_v2 hyj mxd 8yfc 8ytjll gay".split()
OUT = BASE / "r174/formal_lifo"


def recount(opp, start):
    path = OUT / f"v4_vs_{opp}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 128
    wins = Counter()
    games = Counter()
    pairs = Counter()
    total = Counter()
    for i, row in enumerate(rows):
        seed, a, b, first, seat, tag = row.pop("spec")
        assert (seed, a, b, first, seat, tag) == (
            start + 2*(i//2) + 1, DECKS[i//16], DECKS[i//2 % 8], 1+i//2 % 2, 1+i%2, opp)
        winner = row.pop("winner")
        assert row["fb"] == 0 and winner in (0, 1)
        assert 0 <= row["changes"] <= row["modes"] <= row["searched"]
        assert 0 <= row["lt3"] <= row["turns"] and row["all_attacks"] >= row["attacks"]
        key = (a, b) if seat == 1 else (b, a)
        games[key] += 1
        wins[key] += int(winner == seat-1)
        pairs[seed] += int(winner == seat-1)
        total.update(row)
    assert len(games) == 64 and set(games.values()) == {2}
    w = sum(wins.values())
    l = 128-w
    n = sum(x != 1 for x in pairs.values())
    k = sum(x == 2 for x in pairs.values())
    p = min(1, 2*sum(math.comb(n, j) for j in range(max(k, n-k), n+1))/2**n)
    return dict(sha256=digest(path), games=128, wins=w, losses=l, fb=0, nt=0,
                win_rate=w/128, delta_elo=400*math.log10(w/l) if w*l else None,
                pair_sign_p=p, pair_sweeps=k, pair_swept=n-k,
                win_matrix=[[wins[a,b] for b in DECKS] for a in DECKS],
                attacks_per_game=total["all_attacks"]/128,
                lt3_after_opening=total["lt3"]/total["turns"],
                ms_per_search=total["ms"]/total["searched"],
                delta_q=total["gain"]/max(1, total["changes"]), totals=dict(total))


if __name__ == "__main__":
    raw = recount("raw", 197430000)
    v3 = recount("v3", 197440000)
    summary = json.loads((OUT / "r174_audit_summary.json").read_text())
    for name, data in (("raw", raw), ("v3", v3)):
        official = summary["v4_vs_" + name]
        assert official["wins_v4"] == data["wins"]
        assert official["attack_mode_overridden"] == data["totals"]["changes"]
        assert official["avg_attacks_per_game"] == data["attacks_per_game"]
    frozen = BASE / "r174/protected-start.json"
    assert verify() == json.loads(frozen.read_text())
    result = dict(decks=DECKS, raw=raw, v3=v3, frozen=digest(frozen), protected=85,
                  strict_win=v3["wins"] > v3["losses"])
    (OUT / "independent.json").write_text(json.dumps(result, indent=2))
    print(raw["wins"], v3["wins"], "protected 85/85")
