"""Join public stage snapshots with archived menus by game and decision."""
import json
import torch
from r181_cache import OUT,LAST,PREV,old,read
from stage_relations import spatial


def load(tag):
    result = []
    root = LAST if tag in ("g1","g2") else PREV
    for spec in read(OUT/"plan.json")["parts"][tag]:
        name = f"{spec[0]}.pt"
        frames = torch.load(OUT/name,weights_only=False)
        for z in torch.load(root/"features"/name,weights_only=False):
            if z["kind"]!="main_action":
                continue
            frame = frames.pop(z["number"])
            actions = frame["actions"]
            keys = [json.dumps(a,sort_keys=True) for a in actions]
            assert len(set(keys))==len(keys)==z["width"]
            cats = [old.a.ACTION_CATEGORIES.index("main_"+a["kind"]) for a in actions]
            assert [cats[i] for i in z["ids"]]==[x[-1] for x in z["details"]]
            space,cids = spatial(frame,z["ids"],old.r._DB)
            z.update(keys=keys,cats=cats,space=space,cids=cids,decks=spec[1:3])
            result.append(z)
        assert not frames
    return result


if __name__=="__main__":
    old.init()
    for tag in ("train","dev","g1","g2"):
        rows = load(tag)
        with (OUT/f"{tag}.pt").open("xb") as f:
            torch.save(rows,f)
        print(tag,len(rows),flush=True)
