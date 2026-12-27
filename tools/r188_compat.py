"""Compare the same frozen menus under both simulator continuation schemas."""
import copy
import torch
import benchmark_world_batch as b
from r188 import OUT,write


@torch.inference_mode()
def check():
    b.init("AB",True)
    r = b.run
    rows = []
    for spec,event,(f,prior,_) in b.bench.roots():
        seat = spec[4]
        args = r._MODEL,r._DB,r._DECK_IDS[spec[seat]],r._DECK_IDS[spec[3-seat]]
        item = dict(spec=spec,decision=event["decision"],kind=event["kind"],old=event["index"])
        for tag in ("archive","current"):
            frame = copy.deepcopy(f)
            if tag=="current":
                frame.act_schema = 1
            obj = r.make_search(*args,r.POLICIES["v4"])
            pick,info = obj.select_action(frame,prior)
            assert obj.proposed==event["proposed"]
            changed = [dict(seed=x["seed"],index=x["index"],old=y["value"],new=x["value"],
                            steps=[y["steps"],x["steps"]]) for x,y in zip(obj.branches,event["branches"],strict=True)
                       if x!=y]
            item[tag] = dict(pick=pick,changed=changed)
            if changed:
                serial = r.make_search(*args,r.POLICIES["v4"],backend="serial")
                alt,_ = serial.select_action(frame,prior)
                item[tag]["serial_equal"] = pick==alt and obj.branches==serial.branches
        rows.append(item)
    write(OUT/"compat.json",rows)
    for tag in ("archive","current"):
        print(tag,len(rows),sum(x[tag]["pick"]==x["old"] for x in rows),
              sum(bool(x[tag]["changed"]) for x in rows),
              sum(x[tag].get("serial_equal")==False for x in rows))


if __name__=="__main__":
    check()
