"""Independent G2 only. Reuse R189 production evidence and classification, never C2 splits."""
from collections import Counter
import gzip
from pathlib import Path
import subprocess

import torch

from r190_cycle import PLAN, stream, safe
from r190_release import OUT, DATA, INDEX, Static, read, write, cert, validate_row, load_index, chunks, ROOT
from r190_dataset import PARENT, MANIFEST, DEVELOPMENT
from r190_eval import PurePolicy, independent
from r190_metrics import acceptance, Metrics

DEST = OUT/"independent"


def worker():
    import r189
    r189.OUT = DEST
    r189.CONTROL = DATA/"frozen"
    r189.DECKS = DEVELOPMENT
    r189.init()


def selection():
    pick = read(OUT/"selected.json")["winner"]
    if not pick or cert.digest(pick["path"]) != pick["sha"]:
        raise ValueError("no frozen candidate")
    cfg = read(OUT/"formal"/pick["mode"]/"config.json")["config"]
    return pick,cfg


def generate():
    import r189
    pick,cfg = selection()
    frozen = read(PLAN)
    assert cert.digest(DATA/"manifest.json")==MANIFEST
    base = read(DATA/"manifest.json")["plan"]
    head = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    assert head==frozen["commit"] and cert.digest(r189.r.CHAMP_CKPT)==PARENT
    plan = {k:base[k] for k in ("schema","parent","policy","rules","version","dictionary","controls","blocked","eligible")}
    plan.update(games=frozen["schedules"]["g2"],stage="G",dataset="R190-G2",freeze=head,workers=4,
                candidate=pick["sha"])
    for key in ("dictionary","controls"):
        assert cert.digest(DATA/"frozen"/(key+".json"))==plan[key]
    for dk,meta in read(DATA/"frozen/dictionary.json").items():
        assert cert.digest(r189.r188.ROOT/(dk+".txt"))==meta["copy"]
    DEST.mkdir()
    write(DEST/"plan.json",plan)
    results = r189.collect(plan,0,40,DEST,r189.game,worker)
    if any(r["status"]!=cert.READY for r in results.values()):
        write(DEST/"result.json",dict(passed=False,failures=[i for i,r in results.items() if r["status"]!=cert.READY]))
        return
    games = [f"G{i:04d}" for i in range(40)]
    manifest = dict(split="independent",pool=DEVELOPMENT,games=games,plan=plan,
                    seeds=sorted({s[0] for s in plan["games"]}),
                    records={g:cert.digest(DEST/(g+".json")) for g in games})
    write(DEST/"manifest.json",manifest)
    evaluate(cert.digest(DEST/"manifest.json"))


def reader(path,sha,runner,static):
    import r189_report as report
    report.OUT = DEST
    assert cert.digest(path)==sha
    info = read(path)
    plan = info["plan"]
    assert plan==read(DEST/"plan.json") and plan["games"]==read(PLAN)["schedules"]["g2"]
    assert plan["candidate"]==selection()[0]["sha"] and plan["stage"]=="G" and plan["parent"]==PARENT
    assert plan["rules"]==cert.RULES and plan["version"]==cert.VERSION and plan["schema"]==2
    assert plan["freeze"]==read(PLAN)["commit"] and plan["dictionary"]==read(PLAN)["pins"]["dictionary"]
    assert len(info["seeds"])==20 and len(plan["games"])==40
    for i,spec in enumerate(plan["games"]):
        gid = f"G{i:04d}"
        assert cert.digest(DEST/(gid+".json"))==info["records"][gid] and read(DEST/(gid+".start"))==spec
        assert plan["games"][i^1]==[spec[0],spec[2],spec[1],1,0,"v4"]
        game,xs,ys = report.inspect(plan,i)
        assert game["data_status"]==cert.READY and not game["failed_searches"]
        audit,source = [__import__("json").loads(gzip.decompress((DEST/(gid+"."+key+".gz")).read_bytes()))
                        for key in ("audit","source")]
        assert not audit["failures"] and all(audit[k]==source[k] for k in ("moves","answers","events","programs"))
        assert game["terminal"]["tail"]==[m[1:] for m in audit["moves"][game["terminal"]["move"]:]]
        rows = []
        for x,y in zip(xs,ys,strict=True):
            assert y["game"]==gid and y["seed"]==spec[0] and y["seat"]==audit["events"][y["seq"]]["seat"]
            validate_row(x,y,runner.parent.card_lookup,static.index["rows"])
            rows.append((x,y,spec[y["seat"]]))
        yield from stream([static.pack(rows)],runner)


@torch.no_grad()
def evaluate(sha):
    pick,cfg = selection()
    runner = PurePolicy(pick["path"],INDEX,read(PLAN)["pins"],cfg).runner
    static = Static(runner.parent.card_lookup,load_index(INDEX,read(PLAN)["configs"]["C"]))
    records = []
    def collect(path,digest):
        for batch in reader(path,digest,runner,static):
            x,f,y,meta = batch
            a = runner.parent.policy_distribution(**x)[0].argmax(1)
            b = runner.net(x,f)[0].argmax(1)
            for old,new,(_,deck,label),target in zip(a.tolist(),b.tolist(),meta,y["target"].tolist()):
                records.append([label["game"],label["decision"],deck,old,new,label["pick"],target])
            yield batch
    z = independent(collect,runner,manifest=DEST/"manifest.json",sha=sha,
                    used_seeds=range(cert.FIRST_SEED,cert.FIRST_SEED+192),
                    used_games={f"C{i:04d}" for i in range(384)},used_shas={MANIFEST})
    write(DEST/"decisions.json",records)
    net = Counter()
    edits = agree = kept = other = unchanged = 0
    for game,decision,deck,a,b,k,target in read(DEST/"decisions.json"):
        net[deck]+=int(b==k)-int(a==k)
        edits+=a!=b
        agree+=a==k
        kept+=a==b==k
        other+=not target
        unchanged+=not target and a==b
    counts = z["scopes"]["all"]["counts"]
    assert all(net[k]==row["net"] for k,row in z["decks"].items())
    assert (edits,agree,kept,sum(net.values()))==tuple(counts[k] for k in ("edits","agree","kept","net"))
    assert other==z["scopes"]["other"]["counts"].get("n",0)
    assert unchanged==other-z["scopes"]["other"]["counts"].get("edits",0)
    assets = read(ROOT/"r133/before.json")
    audit = dict(assets=sum(cert.digest(ROOT/k)==v.lower() for k,v in assets.items()),category_ok=safe(z),
                 isolated=True,truncated=0,teacher=0,leak=0,fallback=0,search_errors=0,recount_errors=0)
    passed = acceptance(z,audit) and counts["high"]>0
    write(DEST/"result.json",dict(sha=sha,passed=passed,audit=audit,report=z,recount=net))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    generate()
