"""Gate R single-group replay of the accounting, without importing the runner."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

from r174_gate_r import inputs, plan, require
from r174_verify import digest

DECKS = "tuizi xingta airen_v2 hyj mxd 8yfc 8ytjll gay".split()
TYPES = ("clock", "main_action", "climax_play", "attack_choice", "attack_mode")


def expected(group):
    start = {"smoke": 1749000000, "raw": 1741000000, "v3": 1742000000}[group]
    for i in range(8 if group == "smoke" else 128):
        a, b = (i, (i+1) % 8) if group == "smoke" else (i//16, i//2 % 8)
        for seat in (1, 2):
            yield [start+i, DECKS[a], DECKS[b], i % 2 + 1, seat, "v3" if group == "v3" else "raw"]


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False)


def sign(w, l):
    # Exact binomial recurrence, excluding split pairs.
    term = tail = 1
    for i in range(1, min(w, l)+1):
        term = term*(w+l+1-i)//i
        tail += term
    return min(1., float(Fraction(2*tail, 2**(w+l))))


def verify_search(e, number, k, count):
    info, probs, cands = e["info"], e["probabilities"], e["proposed"]
    require(not ({"reason", "candidate", "seed", "error"} & info.keys())
            and e["decision"] == number and math.isfinite(info["elapsed_ms"]) and info["elapsed_ms"] >= 0,
            "search failure or missing diagnostic")
    require(len(probs) == e["legal"] and all(0 <= x <= 1 for x in probs)
            and abs(sum(probs)-1) < .0001, "bad prior")
    require(1 <= len(cands) <= 5 and len(cands) == len(set(cands))
            and all(type(i) is int and 0 <= i < len(probs) for i in cands)
            and type(e["index"]) is int and e["index"] in cands, "illegal action")
    if len(cands) == 1:
        require(e["kind"] == "main_action" and not e["branches"] and e["source"] == "prior"
                and info["searched"] is False and info["changed"] is False, "invalid guarded prior")
        return
    require(e["source"] == "searched" and info["searched"] is True
            and info["n_cands"] == len(cands), "missing search")
    base = number*1009 + e["turn"]*37
    scores = {}
    branches = iter(e["branches"])
    for ci in cands:
        values = []
        for seed in range(base+1, base+k+1):
            b = next(branches, None)
            require(b and b["index"] == ci and b["seed"] == seed and "error" not in b
                    and b["applied"] is True and b["prefix"] is (e["kind"] == "attack_mode")
                    and b["steps"] == len(b["answers"]) and b["steps"] <= 60
                    and math.isfinite(b["value"]), "incomplete or failed branch")
            for p, kind, source in b["answers"]:
                require(kind and source in ("model", "forced"), "invalid branch source")
                count(p, "branch", source)
            values.append(b["value"])
        scores[ci] = sum(values)/k
    require(next(branches, None) is None and info["scores"] == {str(i): v for i,v in scores.items()},
            "extra branch or score drift")
    prior = max(range(len(probs)), key=probs.__getitem__)
    if e["kind"] == "main_action" and prior not in cands:
        prior = cands[0]
    best = max(cands, key=lambda i: scores[i]+.001*probs[i])
    if prior in scores and scores[best]-scores[prior] < .015:
        best = prior
    require(e["index"] == best and info["changed"] is (prior != best)
            and info["q_best"] == round(scores[best], 4)
            and info["q_prior"] == round(scores.get(prior, 0.), 4), "selection drift")


def validate(group, rows, report, *, diagnose=False):
    failed = []
    schedule = list(expected(group))
    require(canonical([r["spec"] for r in rows]) == canonical(schedule), "schedule mismatch")
    wins, sources, windows, isolation, zones = [], Counter(), Counter(), Counter(), Counter()
    totals = Counter(truncated=0, unknown_winner=0, errors=0)
    isolated_candidates = 0
    for r in rows:
        seed, _, _, first, seat, opp = r["spec"]
        require(0 < len(r["events"]) == r["steps"] <= 2048 and r["seconds"] > 0, "invalid trace")
        if diagnose and r["truncated"] is True and r["ended"] is False and r["winner"] is None:
            require(r["errors"] and r.get("trace"), "unexplained truncation")
            totals.update(truncated=1, unknown_winner=1, errors=len(r["errors"]))
            failed.append(dict(game=len(wins)+1, seed=seed, steps=r["steps"],
                               errors=r["errors"], reason=r["trace"].splitlines()[-1]))
            wins.append(None)
        else:
            require(r["ended"] is True and r["truncated"] is False and not r["errors"] and "trace" not in r
                    and not any("safety limit" in key for key in r["rules"]), f"invalid game {seed}")
            require(type(r["winner"]) is int and r["winner"] in (0,1), "invalid winner")
            wins.append(int(r["winner"]+1 == seat))

        def count(p, location, source):
            require(type(p) is int and p in (1, 2), "invalid seat")
            role = "v4" if p == seat else opp
            sources[f"{role}/{location}/{source}"] += 1

        number = 0
        require(r["events"][0]["active"] == first, "initiative mismatch")
        for e in r["events"]:
            p, kind, src = e["seat"], e["kind"], e["source"]
            count(p, "actual", src)
            require("error" not in e and "isolation_pending" not in e and e["active"] in (1, 2) and kind, "decision error")
            k = 6 if p == seat else (4 if opp == "v3" else 0)
            eligible = k and e["active"] == p and kind in TYPES[:5 if k == 6 else 4]
            if eligible:
                require(type(e["legal"]) is int and e["legal"] >= 1, "empty menu")
            if eligible and e["legal"] > 1:
                number += 1
                if diagnose and wins[-1] is None and e is r["events"][-1] and src == "search_failure":
                    require(not e.get("branches") and "info" not in e, "unaccounted branch")
                    continue
                verify_search(e, number, k, count)
                windows[kind+"/"+src] += 1
                totals["windows"] += 1
                totals["changed"] += int(e["info"]["changed"])
                totals["searched"] += int(src == "searched")
                totals["branches"] += len(e["branches"])
                totals["candidates"] += len(e["proposed"])
                if "isolation" in e:
                    require(src == "searched", "invalid probe")
                    isolation[kind] += 1
                    isolated_candidates += len(e["proposed"])
                    zones.update(e["isolation"])
            else:
                require(src in ("forced", "model") and not ({"info","branches","proposed","decision"} & e.keys())
                        and (not eligible or src == "forced"), "unapproved actual source")
        require(number > 0 and {e["seat"] for e in r["events"]} == {1,2}, "missing decisions")
    if diagnose:
        valid_pairs = [a+b for a,b in zip(wins[::2], wins[1::2], strict=True)
                       if a is not None and b is not None]
        valid = [v for v in wins if v is not None]
        require(canonical(report["sources"]) == canonical(sources) and
                canonical(report["totals"]) == canonical(totals) and report["games"] == len(rows),
                "raw event totals drift")
        return dict(accepted=False, failed=failed, planned_games=len(schedule), completed_games=len(valid),
                    valid_games=len(valid), complete_pairs=len(valid_pairs),
                    outcomes=[sum(valid), len(valid)-sum(valid)],
                    pair_outcomes=[valid_pairs.count(i) for i in (2,1,0)],
                    invalid_summary_fields=[k for k in ("wins","win_rate","pairs","p") if report[k] is not None],
                    sources=sources, totals=totals, windows=windows, isolation=isolation, zones=zones,
                    isolated_candidates=isolated_candidates)
    pair_counts = Counter(a+b for a,b in zip(wins[::2], wins[1::2], strict=True))
    pairs = [pair_counts[i] for i in (2,1,0)]
    stats = dict(games=len(rows), wins=sum(wins), win_rate=sum(wins)/len(rows), pairs=pairs,
                 p=sign(pairs[0],pairs[2]), sources=sources, totals=totals)
    require(canonical(stats) == canonical(report), "runner summary mismatch")
    forbidden = {name: sum(v for key,v in sources.items() if key.endswith("/"+name))
                 for name in ("fallback", "teacher", "heuristic", "unrepresented_teacher")}
    return dict(stats=stats, windows=windows, isolation=isolation, zones=zones,
                isolated_candidates=isolated_candidates, planned_games=len(schedule),
                completed_games=len(rows), valid_games=len(rows), complete_pairs=sum(pairs),
                **forbidden, illegal_actions=totals["errors"],
                unknown_winner=totals["unknown_winner"], truncated=totals["truncated"],
                unexplained_search_failures=sum(v for key,v in sources.items() if key.endswith("/search_failure")),
                independent_recount_mismatches=0)


def recount(group, out, *, diagnose=False):
    def read(name):
        return json.loads((out/name).read_text("utf8"))

    manifest, summary = read("manifest.json"), read("summary.json")
    require(canonical(inputs(out, manifest["code_commit"], historical=True)) == canonical(manifest), "input drift")
    require(canonical(read("plan.json")) == canonical(plan(group)), "plan drift")
    hashes = {n: digest(out/n) for n in ("manifest.json","games.jsonl","summary.json","plan.json")}
    require(summary["manifest"] == hashes["manifest.json"] and summary["games"] == hashes["games.jsonl"]
            and summary["seconds"] > 0, "evidence drift")
    rows = [json.loads(line) for line in (out/"games.jsonl").read_text("utf8").splitlines()]
    return dict(group=group, path=str(out.resolve()), code_commit=manifest["code_commit"], hashes=hashes,
                **validate(group, rows, summary["stats"], diagnose=diagnose))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["smoke","raw","v3"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnose", action="store_true", help="non-accepting accounting of truncated runs")
    args = parser.parse_args()
    print(json.dumps(recount(args.group, args.out, diagnose=args.diagnose), indent=2))
    if args.diagnose:
        raise SystemExit(2)
