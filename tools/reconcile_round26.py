"""R26 sealed, offline evidence join. Run after verify21 and compare_round24.
python -B tools/reconcile_round26.py REPO RUN_ROOT OUTPUT_DIR
Trace and prediction offsets are zero-based. TX and REL use native sequence numbers.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("enable assertions")
repo, root, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo / "trainer/sim"))
import native_transactions as tx
import native_shadow as c


def sealed(path, digest):
    # Only generated text reports may differ by shell BOM and line endings.
    data = path.read_text(encoding="utf-8-sig").encode() if path.parent == out else path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest, path.name
    return json.loads(data)


def read(run, hashes):
    q = root / run
    for name, digest in hashes.items():
        assert hashlib.sha256((q / name).read_bytes()).hexdigest() == digest, name
    def rows(name):
        return list(map(json.loads, (q / name).read_bytes().splitlines()))
    log = (q / "ws_train.log").read_text(encoding="utf8")
    rel = [json.loads(l.split(" REL ")[1]) for l in log.splitlines() if " REL " in l]
    assert [x["seq"] for x in rel] == list(range(1, len(rel)+1))
    return rows("native_policy.jsonl"), rows("predictions.jsonl"), log, rel


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def scope(x):
    return x["session"], x["episode"], x.get("seat", x.get("p"))


class Book:
    def __init__(self, context):
        self.context = context
        self.rows = {}
        self.used = {}

    def add(self, event, row, required, proofs, **links):
        need(scope(row) == self.context, "context")
        need(event not in self.rows, "duplicate event")
        for dimension, (provider, refs) in proofs.items():
            need(provider in ("A", "C") and refs, "source")
            for ref in refs:
                key = dimension, ref
                need(key not in self.used, "duplicate proof")
                self.used[key] = event
        missing = sorted(set(required) - proofs.keys())
        self.rows[event] = dict(offset=row.get("offset"), required=required, proofs=proofs,
                                missing=missing, complete_event=not missing, **links)

    def complete(self, verdict):
        need(verdict == "candidate_only", "A veto")
        need(self.rows and all(x["complete_event"] for x in self.rows.values()), "missing obligation")
        return True


def parent_link(v, choice):
    need(choice["id"] == v["parent"], "parent")
    need(choice["window"] == v["window"], "window")


def executions(book, trace, ps):
    frames = {}
    n = 0
    for i, x in enumerate(trace):
        if x["event"] == "decision":
            d = x["decision"]
            need(d not in frames and scope(x) == book.context, "decision")
            p = ps[n]
            need(p["seat"] == book.context[2] and p["identity"] == [*book.context[:2], d] and p["candidate_order"] == x["actions"], "prediction")
            frames[d] = i, n, p
            n += 1
        if x["event"] == "execution":
            d = x["decision"]
            need(d in frames, "receipt identity")
            j, k, p = frames.pop(d)
            idx = x["index"]
            need(idx == p["index"] and idx >= 0 and p["mask"][idx] is True
                 and p["behavior"]["source"] == x["source"]
                 and trace[j]["actions"][idx] == x["action"], "receipt")
            dim = "model_execution" if x["source"] == "model" else "forced_execution"
            book.add(f"decision:{d}", dict(x, offset=j), [dim],
                     {dim: ("A", [f"policy:{j}", f"prediction:{k}", f"policy:{i}"])},
                     action=x["action"], index=idx)
    need(not frames and n == len(ps) == 150, "missing receipt")


def join(a, history, trace, ps, log, rel):
    need(a["status"] == history["A"] == "candidate_only" and not a["training_eligible"], "A veto")
    assert (len(a["model_decisions"]), a["forced"], a["delegated"]) == (143, 7, 5)
    assert a["terminated"] and not a["truncated"] and a["reward"] == -1
    assert a["loss_preview"]["total"] == -2.3445878656897468
    book = Book(scope(a))
    executions(book, trace, ps)
    assert [x["decision"] for x in trace if x["event"] == "execution" and x["source"] == "model"] == a["model_decisions"]
    events, windows = tx.read_log(log)
    starts, ends, choices = tx.ledger(trace, events, windows, a["seat"])
    local = json.loads(json.dumps(c.compare(trace, log, a["seat"])))
    assert all(history["C"][k] == v for k, v in local.items())
    assert not any(local[k] for k in ("unverified","unsafe_swap","payments","queue_errors"))
    assert local["queue"] == [[64,3,66,71]] and local["moves"] == [[4,7,"verified"],[5,9,"verified"]]
    assert set(starts) == set(ends) == set(range(1,11))
    for x in events + rel + [w for pair in windows.values() for w in pair]:
        need(scope(x) == book.context, "context")
    for i, x in starts.items():
        y = ends[i]
        refs = [f"TX:{x['seq']}", f"TX:{y['seq']}"]
        proofs = {"semantic_proof": ("A", refs)}
        if x["kind"] == "move":
            assert x["parent"] == 3 and x["source"] == 41 and [i,x["seq"],"verified"] in local["moves"]
            proofs["movement_only"] = ("C", refs)
        book.add(f"tx:{i}", x, ["semantic_proof"] + (["movement_only"] if i in (4,5) else []),
                 proofs, parent=x["parent"], source=x["source"], uid=x["uid"], end_uid=y["uid"],
                 ability=x.get("ability"), program=x.get("hash"), kind=x["kind"])
    for entry, effect in [(65,3),(68,6)]:
        x = rel[entry-1]
        assert x["effect"] == effect and x["offset"] == starts[effect]["offset"] == 21
        assert all(x["item"][k] == starts[effect][k] for k in ("source","ability"))
    mixed = [json.loads(l.split(" MIXED ")[1]) for l in log.splitlines() if " MIXED " in l]
    assert all(scope(m) == book.context and m["offset"] == m["request"] == 1 for m in mixed)
    assert [m["stage"] for m in mixed] == ["choice","move","move","draw","draw","return"]
    book.add("teacher:1", dict(trace[1], offset=1), ["semantic_proof"],
             {"semantic_proof": ("A", ["policy:1","MIXED:request1"])}, kind="mulligan")
    covered = {1}
    for v in a["transactions"]["verified_events"]:
        i, w, parent = v["offset"], v["window"], v["parent"]
        assert i not in covered and trace[i]["kind"] == v["kind"] and parent in starts
        refs = [f"policy:{i}"]
        proofs = {"semantic_proof": ("A", refs)}
        if w is not None:
            parent_link(v, choices[i])
            assert windows[w][0]["offset"] == i and windows[w][0]["kind"] == "target"
            refs.extend([f"WINDOW:{w}", f"TX:{choices[i]['seq']}"])
        else:
            assert (i,parent,v["kind"]) == (21,3,"effect_order")
            refs.append("REL:63")
            proofs["queue_only"] = ("C", [f"REL:{n}" for n in (64,65,66,71)])
        book.add(f"teacher:{i}", v, ["semantic_proof"] + (["queue_only"] if i == 21 else []),
                 proofs, parent=parent, window=w, kind=v["kind"])
        covered.add(i)
    assert covered == {i for i,x in enumerate(trace) if x["event"]=="fallback"} == {x[0] for x in local["isolated"]}
    assert set(choices) == covered - {1,21} and set(windows) == set(range(1,8))
    for w in (2,4,6,7):
        x = windows[w][0]
        assert x["kind"] == "counter"
        book.add(f"counter:{w}", x, ["semantic_proof"], {"semantic_proof": ("A",[f"WINDOW:{w}"])})
    assert trace[-1]["winner"] == "p2"
    book.add("terminal", a, ["reward"], {"reward": ("A",[f"policy:{len(trace)-1}"])}, reward=-1)
    return dict(context=book.context, events=book.rows, complete=book.complete(history["A"]),
                loss=a["loss_preview"], training_eligible=False)


def instance_check(trace, start, end):
    c.model_swap(trace, start, end)
    ids = [o["uid"] for o in start["objects"]]
    need(len(set(ids)) == len(set(start["cards"])) == 2, "instance")
    for delta, expected in [(0, ids), (2, ids[::-1])]:
        menu = trace[start["offset"]+delta]["actions"]
        moves = [a for a in menu if a["kind"] == "move"]
        for slot, uid in zip(start["slots"], expected):
            i = c.SLOTS.index(slot)
            need({a["instance"] for a in moves if a["slot"] == i} == {uid}
                 and {a["slot"] for a in moves if a["instance"] == uid} == {i}, "instance")
    return ids


def probe(trace, ps, log, rel):
    assert "MIXED_REJECT directed_swap_probe" in log
    f = sealed(root/"r25/probe.json","7c44613af454c657a6fc3093eba68cacaed3dcf94bc7f255e2d0984a7bccf5ae")
    events, windows = tx.read_log(log)
    pair = windows[17]
    proof = c.control(trace, ps, pair, f["policy"])
    book = Book(scope(pair[0]))
    assert not any(x["offset"] == 290 for x in events)
    assert [x["seq"] for x in rel if x["offset"] == 290] == [594,595,596,597]
    calls = []
    board = trace[288]["me"]["stage"][:]
    for x in (rel[593],rel[595]):
        y = rel[x["seq"]]
        need(x["window"] == 17 and x["origin"] == "teacher_window" and
             x["caller"] == "<PositionCardAsAttacker>d__73" and not x["decision"], "window")
        c.swap_pair(x,y)
        assert sum(v.get("request") == x["seq"] for v in rel) == 1
        a,b = map(c.SLOTS.index,x["slots"])
        assert [board[a],board[b]] == [o["template"] if o else "" for o in x["objects"]]
        board[a],board[b] = board[b],board[a]
        calls.extend(k+str(o["uid"] if o else "-") for k,o in zip(("swap_from:","swap_to:"),x["objects"]))
        book.add("swap:"+str(x["seq"]), x, ["swap_only","semantic_proof"],
                 {"swap_only": ("C",[f"REL:{z['seq']}" for z in (x,y)])}, window=17, objects=x["objects"])
    assert board == trace[292]["me"]["stage"] and proof["calls"] == calls
    book.add("teacher:137", pair[0], ["control_only","semantic_proof"],
             {"control_only": ("C",["WINDOW:17","policy:288-293","predictions:137-138"])},
             children=["swap:594","swap:596"], control=proof)
    same = {}
    for x in rel:
        if x["kind"] == "swap" and all(x["objects"]) and len({o["template"] for o in x["objects"]}) == 1:
            same[x["decision"]] = instance_check(trace,x,rel[x["seq"]])
    assert set(same) == {84,97}
    return dict(context=book.context, events=book.rows, instance_swaps=same,
                complete=False, training_eligible=False)


def negatives(raw, directed):
    passed = []
    def reject(reason, fn, *args):
        try:
            fn(*args)
        except ValueError as e:
            if str(e) != reason:
                raise
            passed.append(reason)
        else:
            raise AssertionError(reason)
    trace,ps,_,_ = raw
    x = trace[1]
    book = Book(scope(x))
    args = (x, ["semantic_proof"], {"semantic_proof": ("A",["MIXED:request1"])})
    book.add("one",*args)
    reject("duplicate event",book.add,"one",*args)
    reject("duplicate proof",book.add,"two",*args)
    for k in ("session","episode","seat"):
        reject("context",book.add,"two",dict(x,**{k:0}),*args[1:])
    reject("A veto",book.complete,"rejected")
    for dim in ("payment_only","queue_only","control_only"):
        partial = Book(scope(x))
        partial.add("test",x,["semantic_proof",dim],{dim: ("C",["test"])})
        reject("missing obligation",partial.complete,"candidate_only")
    v = preview["transactions"]["verified_events"][0]
    reject("parent",parent_link,v,dict(id=3,window=1))
    reject("window",parent_link,v,dict(id=2,window=3))
    reject("missing receipt",executions,Book(scope(x)),trace[:3]+trace[4:],ps)
    t,p,l,r = directed
    bad = copy.deepcopy(t)
    for a in bad[178]["actions"]:
        if a["kind"] == "move" and a["instance"] == 120:
            a["instance"] = 104
    reject("instance",instance_check,bad,r[360],r[361])
    reject("shadow: mobility",c.swap_pair,dict(r[360],can=[None,None],legal=None),r[361])
    wrong = r[:]
    wrong[593] = dict(r[593],window=16)
    reject("window",probe,t,p,l,wrong)
    return passed



def partial(run, local):
    # Join C witnesses to their own source calls, never transfer approval
    # across a parent edge. Unsupported moves stay in the original C ledger.
    trace, _, log, rel = read(run, index[run]["hashes"])
    first = trace[0]
    book = Book((first["session"], first["episode"], first["controlled_seat"]))
    events, _ = tx.read_log(log)
    starts = {x["id"]: x for x in events if x["event"] == "begin"}
    ends = {x["id"]: x for x in events if x["event"] == "return"}
    for i, seq, status in local["moves"]:
        if status != "verified":
            continue
        x = starts[i]
        assert x["seq"] == seq and x["kind"] == "move" and scope(ends[i]) == book.context
        book.add(f"move:{i}", x, ["movement_only","semantic_proof"],
                 {"movement_only": ("C",[f"TX:{seq}",f"TX:{ends[i]['seq']}"])},
                 parent=x["parent"], source=x["source"], uid=x["uid"])
    for pay in local["payments"]:
        i = pay["payment"]
        x = starts[i]
        assert x["parent"] == pay["parent"] and x["kind"] == "pay" and scope(ends[i]) == book.context
        book.add(f"payment:{i}", x, ["payment_only","semantic_proof"],
                 {"payment_only": ("C",[f"TX:{x['seq']}",f"TX:{ends[i]['seq']}"])},
                 parent=pay["parent"])
    for start, i, end, drain in local["queue"]:
        assert all(scope(rel[j-1]) == book.context for j in (start,end,drain))
        book.add(f"queue:{i}", starts[i], ["queue_only","semantic_proof"],
                 {"queue_only": ("C",[f"REL:{j}" for j in (start,end,drain)])}, effect=i)
    return dict(context=book.context, events=book.rows, complete=False, training_eligible=False)


index = sealed(root/"r24/inputs.json","1e796a5832e6e8833ad25374cb566dec065a3ba08d7e16de75e03de175734bc7")
history = sealed(out/"compare_round24.log","c41106be0e494e91a6604bd9ab5906a2b1a99abdbeee3b334c28b8433a0b41fe")
preview = sealed(out/"r21.json","5ad7f8e46eeb740cfcc62748a036f67aa1d3d1ecdbe26baa742c6a8fbaac5bb9")[0]["preview"]
raw = read("r21run2",index["r21run2"]["hashes"])
result = join(preview, history["r21run2"], *raw)
print(len(result["events"]),result["complete"])
directed = read("r25probe1",sealed(root/"r25/inputs.json","765231520f0c9d13fb609ebf80540b29118b29a73a6663ac65fd53b395a131a2"))
for run, row in history.items():
    row["training_eligible"] = False
    row["complete"] = run == "r21run2" and result["complete"]
    if not row["complete"]:
        assert row["A"].startswith("rejected")
        if run.startswith(("r20","r21","r22")):
            row["join"] = partial(run,row["C"])
        row["missing"] = [row["A"], *row["C"].get("unverified",[])]
history["r21run2"]["join"] = result
history["r25probe1"] = dict(A="isolated directed_swap_probe", **probe(*directed))
checks = negatives(raw,directed)
print("rejected",len(checks),checks)
(out/"joined.json").write_text(json.dumps(dict(history=history,negatives=checks),indent=2), encoding="utf8")
