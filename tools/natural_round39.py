"""R39 standalone diagnostic. No update authority. No game unless --once SHA."""
import sys
import json
import subprocess
from collections import Counter
from pathlib import Path

args=sys.argv[1:]
root=Path("D:/temp/ws-d11-native-9bfda18")
dest=root/"r39"/"natural"
sys.argv[1:]=[".",str(root),str(dest)]
from audit_round27 import inputs,g,arena,torch

need=g.require


def git(*a):
    return subprocess.check_output(["git",*a]).decode().strip()


def write(path,item):
    with path.open("xb") as f:
        f.write(g.canonical(item))


def jobs():
    db,decks,model,meta=inputs()
    need(not g.APPROVED_PLANS and meta["encoding"]==2 and
         meta["weights"]=="001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf"
         and meta["decks_sha"]=="4b9c0f56eac1e29b6f9de41f849c7c5c63a9a17e1584f044ac2533fbd6491a55"
         and meta["effects"]=="e0ffeb8f93013de03da2fcdcb24682a14df431ca33db7ab22a710c3da5a5ab97"
         and meta["gate"]=="85ab225b28da08680b8ee0044a0a9b722c641d0df2cf12f7c206d4291938eb75","identity")
    return [dict(meta,kind="diagnostic39",episode=f"R39-{i}",seed=390001+i,
                 decks=["bd2","xingta"] if i<2 else ["xingta","bd2"],
                 first=1+i//2,seat=1+i%2,frozen=True) for i in range(4)]


def validate(job,i):
    need(0<=i<4 and g.digest(job)==g.digest(jobs()[i]),"plan")


def chain(rec,job):
    need(rec["job"]==job and g.digest(rec["layout"])==rec["initial"] and
         len({x[0] for x in rec["cards"]})==100,"initial")
    if rec["terminated"]:
        need(rec["winner"] in [1,2] and rec["reward"]==(1 if rec["winner"]==job["seat"] else -1),"reward")
    prev=rec["initial"]
    for n,row in enumerate(rec["rows"]):
        need(row["before"]==prev and row["seq"]==n and row["episode"]==job["episode"],"chain")
        prev=row["after"]
    need(prev==rec["final"],"final")


@torch.no_grad()
def review(rec,i):
    job=rec["job"]
    validate(job,i)
    need(rec["seal"]==g.digest({k:v for k,v in rec.items() if k!="seal"}),"seal")
    chain(rec,job)
    model=inputs()[2]
    rng=torch.Generator().manual_seed(job["seed"])
    counts=Counter()
    issues=[]
    for row in rec["rows"]:
        src=row["source"]
        counts[src]+=1
        if not row["receipt"] or src=="fallback":
            issues.append([row["seq"],row["t"],src])
        if src=="model":
            if row["seat"]==job["seat"]:
                counts["learner"]+=1
            need(g.rng_hash(rng)==row["before_rng"] and all(row["mask"]),"mask or RNG")
            scores,_=model(torch.tensor([row["state"]]),torch.tensor([row["candidates"]]),
                           torch.tensor([row["ids"]]))
            probs=scores[0].softmax(0)
            j=int(torch.multinomial(probs,1,generator=rng))
            need(j==row["index"] and float(probs[j])==row["prob"] and
                 g.rng_hash(rng)==row["after_rng"],"sample")
        if row["receipt"]:
            g.validate_row(row,job["episode"],row["seq"])
    if rec["terminated"]:
        reject(chain,dict(rec,reward=-rec["reward"]),job)
    reject(chain,dict(rec,final="bad"),job)
    return dict(plan=True,terminal=rec["terminated"],truncated=rec["truncated"],reward=rec["reward"],
                counts=counts,issues=issues,reasons=rec["reasons"],rules=rec["rules"],
                confirmed_transitions=not issues and not rec["rules"] and not rec["reasons"],
                training_eligible=False)


def reject(fn,*args):
    try:
        fn(*args)
    except (ValueError,PermissionError):
        return
    raise AssertionError("guard")


plan=jobs()
for i,j in enumerate(plan):
    validate(j,i)
    for k in ("weights","episode","seed","teacher","decks","seat","policy","engine","encoding"):
        reject(validate,dict(j,**{k:None}),i)
reject(arena.update,None,None,None,None,None)
print("plan checks passed",g.digest(plan))
if args:
    code=git("rev-parse","HEAD")
    need(args==["--once",code] and code==git("rev-parse","@{u}") and
         git("rev-parse","HEAD^")=="261c42a20acf1c19409d02e3aa2d37bd7c27e74b" and not git("status","--porcelain")
         and git("branch","--show-current")=="feat/independent-engine-parity","freeze")
    db,decks,model,_=inputs()
    dest.mkdir()
    write(dest/"plan.json",dict(jobs=plan,decks=decks,code=code,limit=4,
          strict="unchanged strict gate; no unsupported, unverified, truncated or exceptional episode",
          candidate="requires separate independent replay and approval; no optimizer"))
    for i,j in enumerate(plan):
        validate(j,i)
        write(dest/f"{i}.spent",j)
        rec=g.collect(j,db,decks,model,capture=True)
        write(dest/f"{i}.json",rec)
        try:
            result=review(rec,i)
        except Exception as e:
            result=dict(error=repr(e),training_eligible=False)
        write(dest/f"{i}.audit.json",result)
        print(i,rec["terminated"],len(rec["rows"]),result.get("error"),flush=True)
