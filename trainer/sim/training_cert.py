"""Simulation-only admission. Native parity is a separate evidence stream."""
import gzip
import hashlib
import json
import math
from pathlib import Path

VERSION = "189.D"
RULES = "ch07-189.D"
FIRST_SEED = 1894200000


def terminal_valid(t, winner):
    if (not isinstance(t,dict) or type(winner) is not int or winner not in (0,1)
            or t.get("winner")!=winner or t.get("post_answers")!=0 or not t.get("conserved")):
        return False
    for src,dst in t["tail"]:
        if t["damage"] and (src,dst) in (("deck","damage"),("damage","clock"),("damage","wr")):
            continue
        if t["trigger"] and src=="trigger" and dst in ("stock","wr"):
            continue
        if src=="effect" and dst=="wr":
            continue
        return False
    return True
READY = "TRAINING_READY"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify(game, plan=None):
    """Recompute, including legacy evidence. No caller-supplied status is trusted."""
    def result(status, *why):
        return dict(status=status, reasons=list(why), version=VERSION, rules=RULES if plan else "188")

    if not isinstance(game, dict) or not {"valid", "bad", "rules", "issues"} <= game.keys():
        return result("UNCERTIFIED", "missing evidence")
    if (game["valid"] is not True or game["bad"] or game.get("errors") or game.get("fb")
            or game.get("branch_errors") or game.get("truncated") or game.get("failed_searches")
            or game.get("violations")):
        return result("REJECT", "invalid path", *game.get("errors", []), *game.get("bad", []),
                      *game.get("violations", []))
    rules = set(game["rules"]) | set(game.get("branch_rules", []))
    problems = sorted(k for k in rules if any(s in k for s in
                      (" command:", "unsupported cost:", "unknown control flow:")))
    if game["issues"] or problems:
        return result("EXCLUDE_INCOMPLETE", *sorted(game["issues"]), *problems)
    if plan is None:
        review = sorted(k for k in rules if k.startswith(("unverified menu:", "unrepresented "))
                        or not k.startswith("unverified "))
        return result("REVIEW", *review) if review else result("UNCERTIFIED", "legacy")
    expected = plan.get("freeze")
    if "previous_freeze" in plan and game.get("spec") in plan["games"][:plan["resume_index"]]:
        expected = plan["previous_freeze"]
    if (plan.get("rules") != RULES or plan.get("version") != VERSION or
            game.get("freeze") != expected or not game.get("freeze")
            or game.get("spec") not in plan.get("games", [])):
        return result("UNCERTIFIED", "unknown provenance")
    if (game.get("ended") is not True or game.get("winner") not in (0, 1)
            or any(game.get(key) != 0 for key in ("fb", "branch_errors"))
            or game.get("violations") != [] or not game.get("steps")
            or sum(game.get("sources", {}).values()) != game["steps"]
            or set(game["sources"]) - {"forced", "model", "prior", "searched"}
            or game.get("verified_steps") != game["steps"]):
        return result("REJECT", "execution evidence")
    if not terminal_valid(game.get("terminal"),game.get("winner")):
        return result("REJECT", "terminal boundary")
    if game["spec"][-1] != "v4" or not game.get("samples"):
        return result("UNCERTIFIED", "no search supervision")
    if (game["samples"] != game["sources"].get("searched")
            or not game.get("checks") or game.get("branch_rules") is None):
        return result("REJECT", "search evidence")
    gaps = sorted(k for k in rules if " condition:" in k or "scope:" in k or
                  k.startswith(("unrepresented ", "unverified dynamic act", "unverified target count")))
    for dk in game["spec"][1:3]:
        gaps.extend(plan.get("blocked", {}).get(dk, []))
    if gaps:
        return result("EXCLUDE_INCOMPLETE", *gaps)
    unknown = sorted(k for k in rules if not k.startswith(
        ("unverified program: ", "unverified grants: ", "unverified cost: ")))
    if unknown:
        return result("REVIEW", *unknown)
    if not set(game["spec"][1:3]) <= set(plan.get("eligible", [])):
        return result("UNCERTIFIED", "deck evidence")
    return result(READY, "simulator controls + executed trace + six worlds")


def validate(x, y):
    n = len(x["actions"])
    if n < 2 or set(x)-{"categories","public","occupied"} != {"state", "candidates", "card_ids", "mask", "actions"}:
        raise ValueError("input schema")
    action_keys = {"kind","card","slot","ability","destination","skip","source","target","instance","amount"}
    if not all(isinstance(a,dict) and set(a) <= action_keys for a in x["actions"]):
        raise ValueError("unexpected action field")
    if (len(x["candidates"]) != n or len(x["card_ids"]) != n or x["mask"] != [True]*n
            or not x["state"] or not all(math.isfinite(z) for z in x["state"])
            or not all(a and all(math.isfinite(z) for z in a) for a in x["candidates"])):
        raise ValueError("menu")
    p, q = y["prior"], y["worlds"]
    if (len(p) != n or len(q) != n or not all(0 <= a <= 1 for a in p)
            or abs(sum(p)-1) > 1e-4 or not 0 <= y["pick"] < n or not q[y["pick"]]
            or sum(v is not None for v in q) < 2 or len(y["seeds"]) != 6
            or len(set(y["seeds"])) != 6):
        raise ValueError("supervision")
    for i, values in enumerate(q):
        if values is None:
            if y["mean"][i] is not None:
                raise ValueError("unsearched label")
        elif (len(values) != 6 or not all(math.isfinite(a) for a in values)
              or abs(sum(values)/6-y["mean"][i]) > 1e-7):
            raise ValueError("worlds")


def load(root, manifest_sha, split="train", filename="manifest.json"):
    """Caller pins the published manifest. Only x goes to the online policy."""
    root = Path(root)
    if digest(root/filename) != manifest_sha:
        raise ValueError("manifest")
    manifest = json.loads((root/filename).read_text("utf8"))
    plan = manifest["plan"]
    if split not in ("train", "dev", "diagnostic"):
        raise ValueError("split")
    if plan.get("schema") != 2 or plan["stage"] != "C" or digest(root/"frozen"/"dictionary.json") != plan["dictionary"]:
        raise ValueError("training provenance")
    if not plan.get("freeze") or plan["rules"]!=RULES or plan["version"]!=VERSION:
        raise ValueError("rules provenance")
    seen = {}
    ids = set()
    for item in manifest["shards"]:
        if (not item["id"].startswith("C") or not item["id"][1:].isdigit()
                or item["spec"][0] < FIRST_SEED or item["spec"][0] >= FIRST_SEED+192):
            raise ValueError("non-production seed")
        if item["split"] not in ("train","dev","diagnostic"):
            raise ValueError("unknown split")
        if item["id"] in ids or item["spec"] != plan["games"][int(item["id"][1:])]:
            raise ValueError("duplicate or misbound shard")
        ids.add(item["id"])
        seed = item["spec"][0]
        if seen.setdefault(seed, item["split"]) != item["split"]:
            raise ValueError("seed leakage")
        if split != item["split"]:
            continue
        paths = [root/(item["id"]+"."+suffix+".gz") for suffix in ("audit", "x", "y")]
        if [digest(p) for p in paths] != item["sha"]:
            raise ValueError("shard integrity")
        audit, xs, ys = [json.loads(gzip.decompress(p.read_bytes())) for p in paths]
        game = audit["game"]
        if (classify(game, plan) != game.get("cert") or game["data_status"] != READY
                or classify(game, plan)["status"] != READY or game["spec"] != item["spec"]
                or len(xs) != game["samples"] or len(xs) != len(ys)
                or len({y["decision"] for y in ys}) != len(ys)):
            raise ValueError("uncertified data")
        if (len(audit["events"]) != game["steps"] or len(audit["answers"]) != game["steps"]
                or audit["failures"] or game["id"] != item["id"]):
            raise ValueError("execution trace")
        for x, y in zip(xs, ys):
            event = audit["events"][y["seq"]]
            if (event["source"] != "searched" or event["decision"] != y["decision"]
                    or event["index"] != y["pick"] or y["game"] != game["id"]
                    or y["seed"] != seed or y["seat"] != event["seat"]
                    or y["prior"] != event["probabilities"] or len(x["mask"]) != event["legal"]):
                raise ValueError("action evidence")
            verify_sample(x,y,event,audit)
            if y["value"] != (1 if game["winner"] == y["seat"]-1 else -1):
                raise ValueError("outcome")
            yield x, y


def verify_sample(x,y,event,audit):
    validate(x,y)
    n = len(x["actions"])
    if (len(x["categories"]) != n or len(event["menu"])!=n
            or event["projected"] != x["actions"] or event["menu"][y["pick"]] != event["answer"]
            or audit["answers"][y["seq"]][:2] != [y["window"],event["answer"]]
            or y["evaluated"] != [v is not None for v in y["worlds"]]
            or y["ranking"] != sorted(range(n),key=lambda j:-y["prior"][j])
            or y["turn"]!=event["turn"] or y["window"]!=event["kind"]):
        raise ValueError("menu or action mismatch")
    view = x["public"]
    allowed = {"lv","clk","wr","dk","stk","hnd","mem","clx","stage","lv_cards","clk_cards",
               "wr_cards","mem_cards","clx_cards","stage_markers","known_deck","known_stock","stage_pos"}
    if (set(view)!={"me","op"} or set(view["op"])-allowed or set(view["me"])-allowed-{"hand"}
            or len(view["me"]["hand"])!=view["me"]["hnd"]
            or any(len(v["stage"])!=5 for v in view.values())
            or x["occupied"]!=list(map(bool,view["me"]["stage"]))):
        raise ValueError("public state")
    if set(event["proposed"])!={i for i,v in enumerate(y["evaluated"]) if v}:
        raise ValueError("candidate coverage")
    for i in event["proposed"]:
        bs = [b for b in event["branches"] if b["index"]==i]
        if ([b["seed"] for b in bs]!=y["seeds"] or [b["value"] for b in bs]!=y["worlds"][i]
                or any(not b["applied"] or b.get("error") for b in bs)):
            raise ValueError("branch evidence")
        for b in bs:
            if "terminal" in b:
                t = b["terminal"]
                if (not terminal_valid(t,t["winner"]) or
                        b["value"]!=(1.0 if t["winner"]==t["observer"] else -1.0)):
                    raise ValueError("invalid terminal world")


def batches(records, size=64, device="cpu"):
    """Separate the dense legality mask from the supervision mask."""
    import torch
    from itertools import islice
    from torch.nn.utils.rnn import pad_sequence
    if size < 1:
        raise ValueError("size")
    it = iter(records)
    while rows := list(islice(it,size)):
        xs,ys = zip(*rows)
        def pad(source,key,dtype):
            return pad_sequence([torch.tensor(v[key],dtype=dtype) for v in source],
                                batch_first=True).to(device)
        inputs = dict(states=torch.tensor([x["state"] for x in xs],device=device,dtype=torch.float32),
                      candidates=pad(xs,"candidates",torch.float32),card_ids=pad(xs,"card_ids",torch.long),
                      categories=pad(xs,"categories",torch.long),mask=pad(xs,"mask",torch.bool))
        yield inputs,pad(ys,"evaluated",torch.bool),ys
