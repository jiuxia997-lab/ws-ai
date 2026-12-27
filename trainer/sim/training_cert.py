"""Simulation-only admission. Native parity is a separate evidence stream."""
import gzip
import hashlib
import json
import math
from pathlib import Path

VERSION = "189.1"
RULES = "ch07-189.1"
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
    if (plan.get("rules") != RULES or plan.get("version") != VERSION or
            game.get("freeze") != plan.get("freeze") or not game.get("freeze")
            or game.get("spec") not in plan.get("games", [])):
        return result("UNCERTIFIED", "unknown provenance")
    if (game.get("ended") is not True or game.get("winner") not in (0, 1)
            or any(game.get(key) != 0 for key in ("fb", "branch_errors"))
            or game.get("violations") != [] or not game.get("steps")
            or sum(game.get("sources", {}).values()) != game["steps"]
            or set(game["sources"]) - {"forced", "model", "prior", "searched"}
            or game.get("verified_steps") != game["steps"]):
        return result("REJECT", "execution evidence")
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
    if n < 2 or set(x) != {"state", "candidates", "card_ids", "mask", "actions"}:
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


def load(root, manifest_sha, split="train"):
    """Caller pins the published manifest. Only x goes to the online policy."""
    root = Path(root)
    if digest(root/"manifest.json") != manifest_sha:
        raise ValueError("manifest")
    manifest = json.loads((root/"manifest.json").read_text("utf8"))
    plan = manifest["plan"]
    if split not in ("train", "dev", "diagnostic"):
        raise ValueError("split")
    if plan["stage"] != "C" or digest(root/"dictionary.json") != plan["dictionary"]:
        raise ValueError("training provenance")
    seen = {}
    ids = set()
    for item in manifest["shards"]:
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
        if (classify(game, plan)["status"] != READY or game["spec"] != item["spec"]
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
            validate(x, y)
            if y["value"] != (1 if game["winner"] == y["seat"]-1 else -1):
                raise ValueError("outcome")
            yield x, y
