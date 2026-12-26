"""Independent paired recount. No imports from the game driver."""
from collections import Counter
import json
import math
from pathlib import Path

from r174_verify import BASE, digest, verify

DECKS = "tuizi xingta airen_v2 hyj mxd 8yfc 8ytjll gay".split()
OUT = BASE / "r174/p0_protocol_v1"


def recount(opp, start):
    path = OUT / f"v4_vs_{opp}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 256
    wins = Counter()
    games = Counter()
    pairs = Counter()
    total = Counter()
    for i, row in enumerate(rows):
        seed, a, b, first, seat, tag = row.pop("spec")
        assert (seed, a, b, first, seat, tag) == (
            start + i//2, DECKS[i//32], DECKS[i//4 % 8], 1+i//2 % 2, 1+i%2, opp)
        winner = row.pop("winner")
        assert row["fb"] == 0 and winner in (0, 1)
        assert 0 <= row["changes"] <= row["modes"] <= row["searched"]
        assert 0 <= row["lt3"] <= row["turns"] and row["all_attacks"] >= row["attacks"]
        key = (a, b) if seat == 1 else (b, a)
        games[key] += 1
        wins[key] += int(winner == seat-1)
        pairs[seed] += int(winner == seat-1)
        total["search_failures"] += len(row.pop("diagnostics"))
        total.update(row)
    assert len(games) == 64 and set(games.values()) == {4}
    w = sum(wins.values())
    l = 256-w
    n = sum(x != 1 for x in pairs.values())
    k = sum(x == 2 for x in pairs.values())
    p = min(1, 2*sum(math.comb(n, j) for j in range(max(k, n-k), n+1))/2**n)
    return dict(sha256=digest(path), games=256, wins=w, losses=l, fb=0, nt=0,
                win_rate=w/256, delta_elo=400*math.log10(w/l) if w*l else None,
                pair_sign_p=p, pair_sweeps=k, pair_swept=n-k,
                win_matrix=[[wins[a,b] for b in DECKS] for a in DECKS],
                attacks_per_game=total["all_attacks"]/256,
                lt3_after_opening=total["lt3"]/total["turns"],
                ms_per_search=total["ms"]/total["searched"],
                delta_q=total["gain"]/max(1, total["changes"]), totals=dict(total))


if __name__ == "__main__":
    plan = json.loads((OUT / "protocol.json").read_text())
    from r174_protocol import preflight
    actual = preflight()
    if actual["training"] != plan["training"]:
        raise ValueError("training corpus changed since schedule freeze")
    training = {seed for shard in plan["training"].values() for seed in shard["seeds"]}
    for opp in ("raw", "v3"):
        seeds = {row[0] for row in plan["suites"][opp]}
        assert len(seeds) == 128 and not training.intersection(seeds)
        training.update(seeds)
        assert [row["spec"] for row in map(json.loads, (OUT / f"v4_vs_{opp}.jsonl").read_text().splitlines())] == plan["suites"][opp]
    assert not list(OUT.glob("failed-*.json"))
    raw = recount("raw", 1741000000)
    v3 = recount("v3", 1742000000)
    summary = json.loads((OUT / "r174_audit_summary.json").read_text())
    for name, data in (("raw", raw), ("v3", v3)):
        official = summary["v4_vs_" + name]
        assert official["wins_v4"] == data["wins"]
        assert official["attack_mode_overridden"] == data["totals"]["changes"]
        assert official["avg_attacks_per_game"] == data["attacks_per_game"]
    frozen = BASE / "r174/protected-start.json"
    assert verify() == json.loads(frozen.read_text())
    result = dict(decks=DECKS, raw=raw, v3=v3, frozen=digest(frozen), protected=85,
                  simulation_win=v3["wins"] > v3["losses"], promoted=False)
    (OUT / "independent.json").write_text(json.dumps(result, indent=2))
    print(raw["wins"], v3["wins"], "protected 85/85")
