"""Pinned release verification and compact, split-local public tensor batches."""
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import statistics
import sys

import torch

from r190_train import ROOT, parent_model, cert, chunks, load_index
from r190_dataset import Certified, MANIFEST, COUNTS, WINDOWS, collate, coverage

OUT = ROOT/"r190"
DATA = ROOT/"r189-ac3"
INDEX = ROOT/"r190-a/semantic_index.json"
CFG = Path(__file__).resolve().parents[1]/"configs/r190-c0"


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=1)


class Static:
    """Cache only public action features. Trainable outputs are recomputed every step."""
    def __init__(self, lookup, semantic):
        self.lookup = lookup
        self.api, self.index = semantic
        self.features = {}
        self.ids = {}

    def feature(self, act):
        key = act.get("card"), act.get("kind"), act.get("ability")
        if key not in self.ids:
            i = len(self.ids)
            self.ids[key] = i
            x = dict(actions=[act])
            f = self.api.encode_menu(x,self.index)
            tags = coverage(x,f,self.lookup,self.index["vocab"])[0]
            self.features[i] = f, tags
        return self.ids[key]

    def pack(self, rows):
        x, _, y, meta = collate(rows,self.lookup,list(set(WINDOWS.values())))
        refs = torch.zeros_like(x["mask"],dtype=torch.long)
        table = {}
        for i, ((public,_,_),(_,_,row)) in enumerate(zip(rows,meta)):
            seq = [self.feature(a) for a in public["actions"]]
            refs[i,:len(seq)] = torch.tensor([table.setdefault(j,len(table)) for j in seq])
            row["coverage"] = [self.features[j][1] for j in seq]
            row["ids"] = sorted({a["card"] for a in public["actions"] if a.get("card")})
            row["unknown_ids"] = sorted(set(row["ids"])-self.lookup.keys())
            for key in ("worlds","uncertainty","advantage","trace_span","seeds"):
                row.pop(key,None)
        f = self.api.collate_semantics([self.features[j][0] for j in table])
        f["inverse"] = refs
        y["quality"] = torch.tensor([{"reliable":1.,"weak":.25,"tie":0.}[z["tier"]] for _,_,z in meta])
        return x, f, y, meta


def validate_row(x,y,lookup,known):
    if y["window"] not in WINDOWS or y["seat"] not in (1,2):
        raise ValueError("window/seat")
    for a,i in zip(x["actions"],x["card_ids"],strict=True):
        cid = a["card"]
        if (cid and cid not in known) or lookup.get(cid,0)!=i:
            raise ValueError("card mismatch")
    means = y["mean"]
    a,b = sorted((j for j,v in enumerate(means) if v is not None),key=lambda j:-means[j])[:2]
    gap = means[a]-means[b]
    se = statistics.stdev(u-v for u,v in zip(y["worlds"][a],y["worlds"][b]))/6**.5
    tier = "tie" if gap<1e-7 else "reliable" if gap>=max(.015,2*se) else "weak"
    if not (abs(y["gap"]-gap)<1e-7 and abs(y["se"]-se)<1e-7 and tier==y["tier"]):
        raise ValueError("paired labels")


def prepare():
    torch.set_num_threads(1)
    net = parent_model()
    data = Certified(DATA,MANIFEST,net.card_lookup)
    static = Static(net.card_lookup,load_index(INDEX,read(CFG/"C.json")))
    assert set(data.cards)==set(static.index["rows"])
    manifest = read(DATA/"manifest.json")
    verify = data.verification
    terminal = worlds = 0
    labels, first, games = Counter(),Counter(),Counter()
    parts = {s:Counter() for s in COUNTS}
    for item in manifest["shards"]:
        gid = item["id"]
        audit = json.loads(gzip.decompress((DATA/(gid+".audit.gz")).read_bytes()))
        terminal += sum("terminal" in b for e in audit["events"] for b in e.get("branches",[]))
        first[item["spec"][1]] += 1
        parts[item["split"]].update(item["spec"][1:3])
        games[item["split"]] += 1
    assert first==verify["first"] and parts==verify["participation"] and terminal==verify["terminal_worlds"]
    assert games==dict(train=298,dev=36,diagnostic=38)
    seen, tags = set(),set()
    report = dict(pins=data.pins,terminal=terminal,games=games,quarantine=sorted(manifest["quarantine"]),splits={})
    for split,count in COUNTS.items():
        directory = OUT/"cache"/split
        directory.mkdir(parents=True)
        lengths, windows, tiers, unknown, ids = Counter(), Counter(), Counter(), Counter(), Counter()
        batches = {}
        for block in chunks(data.stream(split,190),1024):
            for x,y,deck in block:
                validate_row(x,y,net.card_lookup,data.cards)
                key = y["game"],y["decision"]
                assert key not in seen
                seen.add(key)
                tags.add(y["game"])
                labels[deck]+=1
                worlds += 6*sum(y["evaluated"])
                lengths[len(x["mask"])]+=1
                windows[y["window"]]+=1
                tiers[y["tier"]]+=1
                cards = {a["card"] for a in x["actions"] if a.get("card")}
                ids.update(cards)
                unknown.update(cards-net.card_lookup.keys())
            block.sort(key=lambda r:len(r[0]["mask"]))
            for group in chunks(block,256):
                batch = static.pack(group)
                path = directory/f"{len(batches):04d}.pt"
                torch.save(batch,path)
                batches[path.name] = cert.digest(path)
        assert sum(windows.values())==count
        report["splits"][split] = dict(samples=count,windows=windows,tiers=tiers,ids=ids,unknown=unknown,
                                      max_width=max(lengths),lengths=lengths,cache=batches)
        print(split,count,windows,tiers,len(unknown),max(lengths),flush=True)
    assert labels==verify["labels"] and worlds==verify["worlds"] and tags==set(data.decks)
    report.update(labels=labels,worlds=worlds,unique=len(seen),static=194,unknown=55)
    write(OUT/"verified.json",report)


def batches(split):
    info = read(OUT/"verified.json")
    assert info["pins"]["manifest"] == MANIFEST
    for name,sha in info["splits"][split]["cache"].items():
        path = OUT/"cache"/split/name
        if cert.digest(path)!=sha:
            raise ValueError("derived batch")
        yield torch.load(path,map_location="cpu",weights_only=True)


if __name__=="__main__":
    prepare()
