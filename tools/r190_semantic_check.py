"""One CPU-only verification pass, no replay or search dependencies."""
import hashlib
import json
import platform
import statistics
import sys
import time
import unittest
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"trainer/sim"))
import r190_semantics as s
import test_r190_semantics as tests
from cards import CardDB

BASE = Path("D:/temp/ws-d11-native-9bfda18")
CARDS = Path("D:/CyberWS CH-0.7/Weiss Schwarz_Data/StreamingAssets/Cards")
DECKS = "tuizi xingta airen_v2 hyj mxd 8ytjll gay jukufll tdc dct".split()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stats(rows):
    lengths = sorted(row["length"] for row in rows)
    unknown = Counter()
    for row in rows:
        unknown.update(row["unknown"])
    return dict(count=len(rows), complete=sum(not r["unknown"] for r in rows),
                unknown=unknown, over96=sum(n>96 for n in lengths),
                lengths={str(q):lengths[round((len(rows)-1)*q/100)] for q in (0,50,90,95,99,100)})


def main():
    torch.set_num_threads(1)
    torch.manual_seed(190)
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else BASE/"r190-a"
    out.mkdir(exist_ok=True)
    path = out/"semantic_index.json"
    summary = out/"summary.json"
    if path.exists() or summary.exists():
        raise FileExistsError("select a fresh output directory")
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(tests))
    db = CardDB(CARDS,engine_v2=True)
    decks = [ROOT/"decks/ch07"/(name+".txt") for name in DECKS]
    ids = sorted({db.get(cid).id for path_deck in decks for cid in db.load_deck(path_deck)})
    index = s.build_semantic_index(db,allowed_ids=ids)
    s.save_semantic_index(index,path)
    assert index == s.load_semantic_index(path)
    cards = [entry["card"] for entry in index["rows"].values()]
    acts = [row for entry in index["rows"].values() for row in entry["acts"].values()]
    actions = [dict(kind="use_act", card=cid, ability=i)
               for cid in ids for i,b in enumerate(db.get(cid).blocks) if b.label=="Act"]
    actual = s.encode_menu(dict(actions=actions),index)
    matched = sum(actual["tokens"][i,:len(row["tokens"])].tolist()==row["tokens"]
                  for i,a in enumerate(actions)
                  if (row:=index["rows"].get(a["card"],{}).get("acts",{}).get(str(a["ability"]))))
    net = s.SemanticEncoder(len(index["vocab"])).eval()
    x = dict(actions=[dict(kind="play_char",card=c) for c in ids[:16]])
    features = s.collate_semantics([s.encode_menu(x,index)])
    def median_ms(fn):
        fn()
        samples = []
        for _ in range(15):
            start = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns()-start)/1e6)
        return statistics.median(samples)
    with torch.inference_mode():
        cpu = dict(batch=1, candidates=16, repeats=15, forward_ms=median_ms(lambda:net(**features)),
                   encode_ms=median_ms(lambda:s.encode_menu(x,index)))
    manifest = BASE/"r133/before.json"
    assets = json.loads(manifest.read_text("utf-8-sig"))
    mismatches = [k for k,v in assets.items() if not (BASE/k).is_file() or digest(BASE/k)!=v]
    passed = (result.wasSuccessful() and len(assets)==85 and not mismatches
              and len(cards)==len(ids) and matched==len(actions))
    data = dict(passed=passed, tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                protected=len(assets)-len(mismatches), mismatches=mismatches, manifest=digest(manifest),
                python=platform.python_version(), torch=torch.__version__, seed=190,
                deck_sha256={p.stem:digest(p) for p in decks}, requested=len(ids),
                metadata=s.get_semantic_metadata(index), index_sha256=digest(path),
                cards=stats(cards), acts=stats(acts), matched=matched, requested_acts=len(actions),
                parameters=sum(p.numel() for p in net.parameters()), cpu=cpu, scales=s.dsl.SCALES)
    summary.write_text(json.dumps(data,indent=2),encoding="utf8")
    print({k:v for k,v in data.items() if k not in ("scales","deck_sha256")})
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
