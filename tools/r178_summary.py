"""Offline stop record with original denominators and change-only calibration."""
import json
from r178_roots import OUT, KINDS, r, read, write, verify, BASE
from r178_stability import summarize, aggregate


def finish():
    plan = read(OUT/"plan.json")
    assert r.digest(BASE)==plan["config"]["parent"]
    stats = read(OUT/"stability.json")
    g = read(OUT/"g1.json")
    records = [summarize(json.loads(x)) for x in (OUT/"roots.jsonl").read_text().splitlines()]
    for kind in [*KINDS,"all"]:
        rows = [x for x in records if kind=="all" or x["kind"]==kind]
        stats[kind]["changed_calibration"] = {i:aggregate([x for x in rows if x["label"]!="agree" and x["band"]==i])
                                              for i in range(5)}
        stats[kind]["high_by_deck"] = {d:aggregate([x for x in rows if x["deck"]==d and x["label"]=="high"])
                                       for d in sorted({x["deck"] for x in rows})}
    eligible = [k for k in KINDS if g[k]["pass"]]
    def total(keys,field):
        return sum(g[k][g[k]["selected"]][field] for k in keys)
    high = total(KINDS,"high")
    coverage = total(eligible,"high")/high
    assert high==918 and coverage<.20
    result = dict(plan=plan,stability=stats,g1=g,eligible=eligible,high=high,upper=coverage,
        probe_sha256=r.digest(OUT/"probes.pt"),random_pair_baseline=.5,
        probe_only=dict(gain=total(eligible,"gain"),lost=total(eligible,"lost"),
            absorbed=total(eligible,"absorbed"),agree=total(KINDS,"agree")),
        protected=verify()["protected"],tests=dict(engine=111,core=261,special=5),
        decision="G1 coverage below 20%; no full training, no G2 test; retain H_yn_all3 + LiveSearch v4",
        full_training=0,fresh_games=0,formal_games=0)
    write(OUT/"summary.json",result)
    print(result["probe_sha256"],result["protected"],result["probe_only"],coverage)
    print([(i,x["n"],x["reproduce"]) for i,x in stats["all"]["changed_calibration"].items()])


if __name__=="__main__":
    finish()
