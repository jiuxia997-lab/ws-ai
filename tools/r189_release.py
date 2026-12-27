"""Package completed production pairs without scheduling or mutating a game."""
from collections import Counter
import gzip
import json

from r189_report import OUT, read, publish, cert


def terminal_issue(audit):
    # The frozen generator assigns IDs 1..50 and 51..100. A level swap
    # goes through WR and is not a clock-group resolution.
    levels = Counter()
    for i,(uid,src,dst) in enumerate(audit["moves"]):
        if (src,dst)!=("clock","level"):
            continue
        side = int(uid > 50)
        levels[side]+=1
        if levels[side]!=4:
            continue
        if audit["answers"][-1][3]>i:
            return "response after level four"
        if audit["game"]["winner"]!=1-side:
            return "winner mismatch"
        remaining = audit["moves"][i+1:]
        if len(remaining)<6 or any((s,d)!=("clock","wr") for _,s,d in remaining[:6]):
            return "incomplete level resolution"
        tail = remaining[6:]
        # take_damage finishes the same damage packet after a refresh
        # penalty. A completed damaging packet cannot initiate another.
        if tail and (audit["moves"][i-1][1:]!=["deck","clock"] or
                     any((s,d) not in (("deck","damage"),("damage","wr"),("damage","clock"))
                         for _,s,d in tail)):
            return "unresolved post-terminal moves"
        return None
    return "no level-four witness"


def release():
    plan = read(OUT/"C-plan.json")
    n = len(list(OUT.glob("C0???.start")))
    assert 0<n<=512 and n%32==0
    quarantine = {}
    for i in range(n):
        gid = f"C{i:04d}"
        audit = json.loads(gzip.decompress((OUT/(gid+".audit.gz")).read_bytes()))
        issue = terminal_issue(audit)
        if issue or cert.classify(audit["game"],plan)["status"]!=cert.READY:
            quarantine[gid] = issue or "not certified"
    for gid in list(quarantine):
        quarantine.setdefault(f"C{int(gid[1:])^1:04d}", "paired game quarantined")
    print(n,quarantine,flush=True)
    publish(plan,n,"manifest",quarantine=quarantine)


if __name__=="__main__":
    release()
