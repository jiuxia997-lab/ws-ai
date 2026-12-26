"""R174 offline gate diagnostics. Replay evidence never feeds a policy decision."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from r174_ledger import read, reconcile, require


@dataclass(frozen=True)
class Cursor:
    decision: int
    parent: int
    route: str
    pc: int
    source: tuple
    program: tuple
    menu: tuple
    trigger: tuple | None
    scry_count: int | None

    @classmethod
    def restore(cls, frame):
        # Input is only the decision frame. Future execution and TX data are
        # used for validation below, never to fill gaps in a live position.
        e = frame["sync"]["effect"]
        pc, program = e["pc"], tuple(e["lines"])
        require(type(pc) is int and 0 <= pc < len(program)
                and program[pc].split()[0] == e["command"], "effect cursor")
        route = e["route"]
        actions = frame["actions"]
        if route == "target":
            require(frame["t"] == "choose" and e["max"] == 1 and e["min"] in (0, 1)
                    and all(type(x) is int for x in e["pool"])
                    and len(set(e["pool"])) == len(e["pool"]), "target shape")
            menu = tuple(("choose", uid, cid) for uid, cid in zip(e["pool"], e["ids"], strict=True))
            if not e["min"]:
                menu += (("skip", None, None),)
        else:
            require(frame["t"] == "yesno" and (route, e["command"]) in
                    (("payment", "PayCost"), ("question", "Question")), "unhandled route")
            menu = (("decline", None, None), ("accept", None, None))
        observed = tuple((a["kind"], a["target"], (c or {}).get("id"))
                         for a, c in zip(actions, frame["cards"], strict=True))
        require(menu == observed, "suspended action mismatch")
        me = frame["me"]
        return cls(frame["decision"], e["parent"], route, pc, (e["uid"], e["source"]),
                   program, menu, tuple(me["trigger_cards"]) if "trigger_cards" in me else None,
                   me.get("scry_count"))

    def answer(self, index):
        require(type(index) is int and 0 <= index < len(self.menu), "invalid cursor answer")
        kind, uid, _ = self.menu[index]
        return uid if self.route == "target" else kind == "accept"


def replay_zones(cursor, decision_offset, begin, end, tx, frame):
    """Re-execute logged object moves, never infer missing choices from the terminal state."""
    body = tx[begin["seq"]:end["seq"]-1]
    require(all(r["offset"] != decision_offset or r["event"] == "choice" for r in body), "move before answer")
    state = {k: list(v) for k, v in begin["state"].items()}
    checked = False
    pending = None
    for r in body + [end]:
        if not checked and r["offset"] >= decision_offset:
            for zone, field in zip(("hand", "deck", "stock", "waiting", "clock", "scry"),
                                   ("hnd", "dk", "stk", "wr", "clk", "scry_count")):
                if field in frame["me"]:
                    require(len(state[zone]) == frame["me"][field], "cursor zone count")
            require(len(state["stage"]) == sum(bool(x) for x in frame["me"]["stage"]),
                    "cursor stage count")
            checked = True
        if r["event"] == "choice":
            if r["kind"] == "target" and r["window"] == cursor.decision:
                require(len(r["options"]) == len(cursor.menu) - frame["opt"], "target count")
            if begin["category"] == "TriggerIcon" and r["selected"]:
                # This probe records slot placement as a teacher fallback,
                # without a move transaction. Verify membership only.
                require("PlaceOnStage false true true true" in cursor.program
                        and len(r["selected"]) == 1 and r["selected"][0] in state["waiting"],
                        "unsupported trigger delta")
                token = r["selected"][0]
                state["waiting"].remove(token)
                state["stage"].append(token)
            continue
        if r["kind"] == "move":
            if r["event"] == "begin":
                require(pending is None and state == r["state"], "move initial state")
                pending = r
                continue
            require(pending and pending["id"] == r["id"] and pending["source"] == r["source"]
                    and pending["to"] == r["final_zone"] and r["located"] is True, "move result")
            zone = "stage" if pending["from"] == "other" else pending["from"]
            token = pending["source"]
            require(zone in state and token in state[zone], "unavailable source")
            state[zone].remove(token)
            if pending["to"] != "memory":
                state[pending["to"]].append(token)
            pending = None
        if r is end and begin["category"] == "TriggerIcon":
            require(Counter(state["stage"]) == Counter(r["state"]["stage"]), "trigger stage")
            state["stage"] = r["state"]["stage"]
        require(state == r["state"], "unexplained cursor delta")
    require(checked and pending is None, "incomplete cursor replay")


def replay_cursors(rows, tx):
    effects = defaultdict(list)
    for r in tx:
        if r["kind"] == "effect":
            effects[r["id"]].append(r)
    pending, answers, finished = {}, {}, []
    for offset, r in enumerate(rows):
        n = r.get("decision")
        if r["event"] == "decision" and r["sync"].get("effect"):
            c = Cursor.restore(r)
            require(n not in pending and len(effects[c.parent]) == 2, "missing parent")
            begin, end = effects[c.parent]
            require(begin["event"] == "begin" and end["event"] == "return"
                    and begin["offset"] < offset <= end["offset"]
                    and tuple(begin["lines"]) == c.program
                    and all((x["uid"], x["template"]) == c.source
                            and (x["turn"], x["phase"]) == (r["turn"], r["phase"])
                            for x in (begin, end)), "parent mismatch")
            replay_zones(c, offset, begin, end, tx, r)
            pending[n] = c
        elif r["event"] == "execution" and n in pending:
            require(n not in answers, "duplicate cursor answer")
            answers[n] = pending[n].answer(r["index"])
        elif r["event"] == "sync_return":
            require(n in pending and n in answers, "unexpected settlement")
            c = pending.pop(n)
            answer = answers.pop(n)
            end = effects[c.parent][1]
            counts = [len(end["state"][k]) for k in ("clock", "hand", "stock", "deck", "waiting")]
            require(end["offset"] < offset and r["parent"] == c.parent
                    and counts == r["state"][1:] and c.answer(r["index"]) == answer,
                    "cursor settlement mismatch")
            if c.route == "payment":
                require(r["paid"] is answer, "payment answer mismatch")
            finished.append(c)
    require(not pending and not answers, "unfinished suspended frame")
    return finished


def verify_window_sources(rows, journal, service):
    """Contract test for a separately captured dispatch journal, not a legacy certificate.

    The caller must independently establish hook coverage and provenance. Never
    synthesize the journal from policy events when assessing a native run.
    """
    if any(r["event"] in ("teacher_main", "fallback") for r in rows):
        return False
    if not journal:
        return None
    require(rows[0]["event"] == "reset" and rows[-1]["event"] == "terminal"
            and rows[-1]["winner"] in ("p1", "p2"), "incomplete native run")
    key = rows[0]["session"], rows[0]["episode"], rows[0]["controlled_seat"]
    require(len(journal) >= 4 and journal[0]["event"] == "open"
            and journal[-1]["event"] == "close", "incomplete dispatch journal")
    for i, event in enumerate(journal):
        require((event["session"], event["episode"], event["seat"]) == key
                and type(event["seq"]) is int and event["seq"] == i, "journal discontinuity")
    if journal[-1]["teacher_calls"] or journal[-1]["unhandled"]:
        return False
    require(all(type(journal[-1][k]) is int for k in ("teacher_calls", "unhandled", "windows")),
            "invalid terminal totals")
    events = [r for r in rows[1:-1] if r["event"] != "sync_return"]
    require(len(events) == len(journal)-2 == 2*len(service) == 2*journal[-1]["windows"],
            "unaccounted dispatch")
    for i, result in enumerate(service, 1):
        start, finish = journal[2*i-1:2*i+1]
        frame, receipt = events[2*i-2:2*i]
        require(start["event"] == "enter" and finish["event"] == "return"
                and frame["event"] == "decision" and receipt["event"] == "execution"
                and all(type(x["decision"]) is int and x["decision"] == i
                        and (x["session"], x["episode"], x.get("p", x.get("seat"))) == key
                        for x in (start, finish, frame, receipt, result)), "dispatch identity")
        menu = frame["actions"]
        require(menu and frame.get("teacher_candidates") is None
                and start["kind"] == finish["kind"] == frame["t"] == result["t"]
                and start["actions"] == menu, "dispatch menu mismatch")
        idx = result["idx"]
        expected = "forced" if len(menu) == 1 else "model"
        require(type(idx) is int and 0 <= idx < len(menu)
                and all(type(x["index"]) is int and x["index"] == idx
                        and x["action"] == menu[idx] and x["source"] == expected
                        for x in (receipt, finish)), "dispatch choice mismatch")
    return True


def source_inventory(root, rows, ledger):
    # Independent evidence for known fallback sites, including the missing
    # legacy sacrifice receipts. Keep uncorroborated events visible.
    observed = Counter()
    for prefix, kind, label in ((" MIXED ", "mulligan", "mulligan"),
                                (" WINDOW ", "target", "target"),
                                (" REL ", "order", "effect_order"),
                                (" REL ", "discard", "discard"),
                                (" REL ", "send", "sacrifice")):
        records = read(root, "ws_train.log", prefix)
        require(records == read(root, "unity-player.log", prefix), "window mirrors")
        for x in records:
            if x["kind"] != kind or (kind == "mulligan" and x["stage"] != "choice") or (
                    kind == "target" and x["phase"] != "enter"):
                continue
            offset = x["offset"]
            require(type(offset) is int and 0 <= offset < len(rows), "window offset")
            if kind == "send" and ledger["legacy_service_rows"]:
                continue
            require(rows[offset]["event"] == "fallback" and rows[offset]["kind"] == label,
                    "window source mismatch")
            observed[label] += 1
    direct = Counter(x["kind"] for x in rows if x["event"] == "fallback")
    require(not (observed - direct) and sum(direct.values()) + sum(ledger["unregistered"].values())
            == ledger["teacher_lower_bound"], "inconsistent source inventory")
    return dict(direct=direct, inferred=ledger["unregistered"], corroborated=observed,
                receipt_only=direct - observed, teacher_lower_bound=ledger["teacher_lower_bound"],
                zero_teacher=ledger["zero_teacher"])


def inspect_probe(root):
    rows = read(root, "native_policy.jsonl")
    ledger = reconcile(root, rows)
    cursors = replay_cursors(rows, read(root, "ws_train.log", " TX "))
    return dict(probe=root.name, sources=source_inventory(root, rows, ledger),
                recorded_routes=Counter(c.route for c in cursors),
                decisions=[c.decision for c in cursors], trigger=[c.decision for c in cursors if c.trigger],
                scry=[c.decision for c in cursors if c.scry_count],
                missing_zone_metadata=[c.decision for c in cursors if c.trigger is None or c.scry_count is None],
                dispatch_contract=verify_window_sources(rows, None, read(root, "decisions.jsonl")),
                counterfactual_recovery=False)


if __name__ == "__main__":
    import sys
    print(json.dumps([inspect_probe(Path(p)) for p in sys.argv[1:]], indent=2))
