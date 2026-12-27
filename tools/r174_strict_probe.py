"""Check a pinned, isolated P2 probe only. Does not authorize promotion."""
from r174_probe_objects import evidence, verify_objects
import hashlib
import json
import math
import re
from pathlib import Path
from r174_native_windows import Cursor, require, verify_window_sources

CURRENT = "c06506ae7566e26a010843faf6505a3d86b431185cc69e237b4291f2e7d76bb6"
PREVIOUS = "d2266db23ea47820e937e847d203418fec613b9252f7d069b2daf3e4f86211f4"
ARCHIVE = "892fad6eb62d54892cf7e5ef100671a925b926b2e8cae7de6323ecebe3e994d8"
HOOKS = "c25b8f0ed856e33e9f20dd93b6d76583e9f7ff8af177a34f0a2807b48a304760"
CALLS = {
    "ChooseCardsToDiscardAtStart": {"mulligan"}, "ChooseCardToClock": {"clock"},
    "ChooseEffectTargets": {"choose", "target"}, "ShouldUseAutoEffect": {"yesno"},
    "ChooseEffectToResolveFirst": {"effect_order"}, "ChooseCardsToDiscard": {"discard"},
    "ChooseCardsToRest": {"rest"}, "ChooseCardsToSacrifice": {"sacrifice"},
    "ChooseSlotToPlaceCard": {"slot_place"}, "ChooseSlotToMoveCard": {"slot_move"},
    "ChooseCardToLevel": {"level"}, "AnswerYesNoQuestion": {"yesno"},
    "AnswerMultipleChoiceQuestion": {"multi"}, "ScryQuestion": {"scry"},
    "ShouldUseEncore": {"encore"}, "ChooseCardToAddToHand": {"add_hand"},
}


def reconcile(rows, journal, service, callbacks):
    reset = rows[0]
    require(reset["isolated_probe"] is True and reset["controlled_seat"] == 2
            and reset["episode"] == 1 and reset["sync"] == "a2_sync_v1", "wrong scope")
    inventory = json.dumps(sorted(journal[0]["guarded"])).encode()
    require(hashlib.sha256(inventory).hexdigest() == HOOKS, "teacher hooks")
    frames, receipts, returns = {}, {}, {}
    for row in rows:
        require(row["session"] == reset["session"] and row["episode"] == 1, "foreign row")
    for x in rows[1:-1]:
        kind, i = x["event"], x["decision"]
        require(type(i) is int and i > 0, "decision number")
        if kind == "decision":
            require(i == len(frames)+1, "decision sequence")
            frames[i] = x
        elif kind == "execution":
            require(i in frames and i not in receipts, "unmatched execution")
            receipts[i] = x
        elif kind == "sync_return":
            require(i in receipts and i not in returns and x["seat"] == 2, "unmatched return")
            returns[i] = x
        else:
            raise ValueError("unaccounted event")
    require(frames.keys() == receipts.keys(), "missing receipt")
    # Attack mode may be requested before the attacker is executed.
    pairs = [x for i in frames for x in (frames[i], receipts[i])]
    require(verify_window_sources([reset, *pairs, rows[-1]], journal, service), "teacher")
    covered = set()
    last = 0
    for line in callbacks:
        method, start, end, empty = line.split()
        start, end = int(start), int(end)
        require(method in CALLS and last <= start <= end <= len(frames)
                and empty in ("0", "1") and (start < end or empty == "1"), "callback gap")
        last = end
        for i in range(start+1, end+1):
            require(frames[i]["t"] in CALLS[method], "wrong callback")
            covered.add(i)
    require(covered == {i for i, f in frames.items() if f["t"] not in
                       ("main_action", "climax_play", "attack_choice", "attack_mode", "counter", "deck_reorder")},
            "callback coverage")
    for i, receipt in receipts.items():
        if receipt["action"]["kind"] != "use_act":
            continue
        ret = returns.pop(i)
        act = ret["act"]
        require(ret["parent"] == i and ret["index"] == receipt["index"] and ret["paid"] is True
                and act["identity"] == receipt["action"]["ability"]["id"]
                and act["done"] is True and act["queue"] is True, "ACT completion")
    require(returns.keys() == {i for i, f in frames.items() if f["sync"]["effect"]}, "return coverage")
    searched, changed, mismatches, blocked = [], [], [], []
    for i, ret in returns.items():
        c, idx = Cursor.restore(frames[i]), receipts[i]["index"]
        require(ret["index"] == idx and ret["parent"] == c.parent
                and ret["paid"] is (c.answer(idx) if c.route == "payment" else None)
                and len(ret["state"]) == 6 and all(type(v) is int and v >= 0 for v in ret["state"]),
                "wrong effect return")
        info = service[i-1]["info"]
        if info.get("horizon") != "effect":
            require(not info["searched"], "false search")
            blocked.append(i)
            continue
        scores, prior = info["scores"], info["prior"]
        require(info["searched"] is True and len(scores) == len(info["states"]) == len(c.menu)
                and all(math.isfinite(v) for v in scores) and type(prior) is int and 0 <= prior < len(scores)
                and info["seeds"] == [100003*i+n for n in range(3)]
                and all(len(group) == 3 for group in info["states"])
                and idx == max(range(len(scores)), key=lambda j: (scores[j], j == prior))
                and info["changed"] is (idx != prior), "invalid search")
        searched.append(i)
        if idx != prior:
            changed.append(i)
        if not all(ret["state"] == state for state in info["states"][idx]):
            mismatches.append(i)
    return dict(decisions=len(frames), callbacks=len(callbacks), forced=sum(
        r["source"] == "forced" for r in receipts.values()),
        suspended=len(returns), searched=len(searched), changed=changed, blocked=blocked,
        count_mismatches=mismatches, formal_gate="HOLD")


def check(root, *, deployment=None):
    digest = hashlib.sha256((root/"WsTrainPlugin.dll").read_bytes()).hexdigest()
    require(digest == deployment[0] if deployment else digest in (CURRENT, PREVIOUS, ARCHIVE), "probe DLL")
    meta = json.loads((root/"run.json").read_text("utf8"))
    require(meta["dll"] == digest and meta["build"] == ("build5" if deployment else {CURRENT: "build4", PREVIOUS: "build3", ARCHIVE: "build2"}[digest])
            and type(meta["seed"]) is int, "probe metadata")
    scripts = {None: "5c6f036e26da20f5130d76699c1c703886f01a7d2e812f98e3f95875a7c449f0",
               "baseline_aux_until_reorder": "c5cf3af7cf234a96a3d57ff290b6bdc2a00585d2d20f65edaa193aaf301192ad"}
    if digest == CURRENT:
        scripts.update(prior_until_battle89="acafd6b12f7a71523b0ffc52351f8c9264b8766b14cc89dc704652f245b6fbbe",
                       prior_until_reorder="b542c012e0ac5fc5dc8eaf345332d460019f0221b946c00a99b6456ccc119114")
    require(hashlib.sha256((root/"probe.py").read_bytes()).hexdigest() == (deployment[1] if deployment else scripts.get(meta.get("diagnostic"))),
            "probe runner")
    rows, journal, service = ([json.loads(line) for line in (root/name).read_text("utf8").splitlines()]
                              for name in ("native_policy.jsonl", "dispatch.jsonl", "decisions.jsonl"))
    summary = json.loads((root/"summary.json").read_text("utf8"))
    require(summary["terminated"] == 1 and summary["truncated"] == 0 and summary["frames"] == len(service),
            "truncated")
    callbacks = facts = None
    for name in ("unity-player.log", "ws_train.log"):
        log = (root/name).read_text("utf8", errors="replace")
        require(not any(tag in log for tag in ("MIXED_REJECT", "SYNC_ABORT", "SAFETY_COUNTER_PASS")),
                "native rejection")
        require(re.findall(r" SYNC_SEED (\d+)", log) == [str(meta["seed"])]
                    and re.findall(r" TX_END events=\d+ pending=(\d+)", log) == ["0"]
                    and re.findall(r" MIXED_END windows=\d+ pending=(\w+)", log) == ["False"]
                    and re.findall(r" GAME_END n=1 winner=(p[12]) ", log) == [rows[-1]["winner"]],
                    "seed or terminal mismatch")
        if deployment:
            from r174_battle_context import verify_journal
            bindings = verify_journal(rows, log)
            require(all("stage_slots" in ev["state"] and "memory" in ev["state"]
                        for ev in evidence(log)[1] if "state" in ev), "missing build5 zones")
        observed = evidence(log)
        require(facts is None or facts == observed, "native object mirror")
        facts = observed
        mirror = [json.loads(line.split(" POLICY_SOURCE ")[1]) for line in log.splitlines()
                  if " POLICY_SOURCE " in line]
        require(mirror == [x for x in rows if x["event"] == "execution"], "receipt mirror")
        calls = [line.split(" CHOICE_CHECK ")[1] for line in log.splitlines() if " CHOICE_CHECK " in line]
        require(calls and (callbacks is None or callbacks == calls), "callback mirror")
        callbacks = calls
    result = reconcile(rows, journal, service, callbacks)
    require(result["searched"] == summary.get("effect_search", 0), "search total")
    result["reorders"] = verify_objects(rows, facts, current=digest != ARCHIVE)
    if deployment:
        result["battle_bindings"] = bindings
    result["build"] = meta["build"]
    result["diagnostic"] = meta.get("diagnostic")
    require(result["reorders"] == summary.get("kind_deck_reorder", 0), "reorder total")
    result["teacher_calls"] = journal[-1]["teacher_calls"]
    result["teacher_scope"] = "monitored P2 methods only"
    return result


if __name__ == "__main__":
    import sys
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-exact-counts", action="store_true")
    args = parser.parse_args()
    report = check(args.root)
    print(json.dumps(report))
    if args.require_exact_counts and report["count_mismatches"]:
        sys.exit(2)
