"""Analyze the frozen R27 menus without modifying the action space."""
import json
from collections import Counter
from pathlib import Path
import sys
import torch
from audit_round27 import inputs, out, g


def repeats(rows):
    seen = set()
    count = 0
    for r in rows:
        if r.get("selected", [None])[0] != "move":
            seen.clear()
            continue
        seen.add(r["before"])
        if r["after"] in seen:
            count += 1
    return count


@torch.inference_mode()
def analyze(path, model):
    rows = json.loads(path.read_bytes())["rows"]
    counts, events, phases = Counter(), [], Counter()
    for j,r in enumerate(rows):
        if r["t"] != "main_action":
            continue
        menu = r["menu"]
        phases[r["turn"]] += 1
        kinds = [a[0] for a in menu]
        counts.update(kinds)
        logits,_ = model(torch.tensor([r["state"]]),torch.tensor([r["candidates"]]),torch.tensor([r["ids"]]))
        prob = logits[0].softmax(0)
        m = [i for i,k in enumerate(kinds) if k=="move"]
        enc = [(tuple(r["candidates"][i]),r["ids"][i]) for i in m]
        event = dict(seq=j,turn=r["turn"],menu=len(menu),kinds=dict(Counter(kinds)),
                     move_share=len(m)/len(menu), move_mass=float(prob[m].sum()),
                     entropy=float(torch.special.entr(prob).sum()),p_pass=float(prob[kinds.index("pass")]),
                     move_duplicates=len(m)-len(set(enc)),
                     reverse_pairs=sum(any(menu[i][3:5]==menu[h][3:5][::-1] for h in m if h<i) for i in m))
        if r["selected"][0]=="move" and j+1<len(rows):
            nxt=rows[j+1]
            if nxt["t"]=="main_action" and nxt["turn"]==r["turn"]:
                event.update(state_same=r["state"]==nxt["state"],menu_same=menu==nxt["menu"],
                             reverse=nxt["selected"][0]=="move" and nxt["after"]==r["before"])
        events.append(event)
    return dict(menus=events,counts=counts,phases=phases,returns=repeats(rows))


if __name__ == "__main__":
    model=inputs()[2]
    runs=[analyze(p,model) for p in sorted(out.glob("w1-*.json"))]
    events=[e for run in runs for e in run["menus"]]
    stats = {k:sum(e.get(k,0) for e in events) for k in
             ("state_same","menu_same","reverse","move_duplicates","reverse_pairs")}
    stats.update({k:sum(e[k] for e in events)/len(events) for k in
                  ("menu","move_share","move_mass","entropy","p_pass")})
    print(stats,[(r["returns"],max(r["phases"].values())) for r in runs])
    (out.parent/"loops.json").write_text(json.dumps(runs))
