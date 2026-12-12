"""Independent main-phase comparison. All inputs and detailed outputs are private."""
from collections import Counter
from hashlib import sha256
import json

import torch

import arena
import native_arena
from native_replay import Tape, canonical_action, preplay_swap
from state import STAGE_ORDER


def visible(snapshot, ids):
    """Counts and stage IDs only. Hidden card identities never enter the encoder."""
    result = {key: len(snapshot[zone]) for key, zone in (
        ("clk", "clock"), ("stk", "stock"), ("hnd", "hand"), ("dk", "deck"),
        ("wr", "wr"), ("mem", "memory"), ("clx", "climax"))}
    result["lv"] = snapshot["lv"]
    result["stage"] = [ids[stack[-1]] if (stack := snapshot["stage"][s]["cards"]) else ""
                       for s in STAGE_ORDER]
    return result


def key(action, uid):
    return (action.kind, uid, action.source, action.slot, action.destination, action.ability_index)


def align(native, python):
    if len(set(native)) != len(native) or len(set(python)) != len(python):
        raise ValueError("ambiguous_identity")
    indexes = {k: i for i, k in enumerate(python)}
    if set(native) != set(indexes):
        return None
    return [indexes[k] for k in native]


def compare_encoded(native, python, order):
    ns, nc = native
    ps, pc = python
    # Both menus are dense legal prefixes. Include one padding column as in Arena.update.
    width = max(len(nc), len(pc)) + 1
    # Native projection exposes a dense valid table. Python batches by candidate count.
    native_mask = torch.zeros(width, dtype=torch.bool)
    native_mask[:len(nc)] = True
    python_mask = torch.arange(width) < len(pc)
    if not torch.equal(native_mask, python_mask):
        return "mask", []
    if not torch.equal(ns, ps):
        return "state_encoding", (ns != ps).nonzero().tolist()[:8]
    if not torch.equal(nc, pc[order]):
        return "candidate_encoding", (nc != pc[order]).nonzero().tolist()[:8]
    return None, []


def native_inputs(row, ids):
    data = row.get("menu")
    if not data:
        raise ValueError("missing_menu")
    wire = data["wire"]
    uids = data["uids"]
    states = {s["seat"]: s for s in row["state"]}
    p = row["seat"]
    if (len(row["state"]) != 2 or set(states) != {1, 2} or wire["p"] != p
            or wire["t"] != "main_action" or wire["episode"] != row["game"]
            or wire["decision"] != row["seq"]):
        raise ValueError("frame_identity")
    by_id, by_uid = {}, {}
    for uid, item, card in zip(uids, wire["actions"], wire["cards"], strict=True):
        instance = item["instance"]
        if item.get("target") is not None:
            raise ValueError("unexpected_target")
        if item["kind"] == "pass":
            if (uid is not None or instance is not None or item["source"] is not None
                    or item["slot"] != -1 or item["destination"] != -1):
                raise ValueError("pass_identity")
            continue
        if (type(uid) is not int or type(instance) is not int or uid not in ids or not card
                or ids[uid] != card["id"] or by_id.setdefault(instance, uid) != uid
                or by_uid.setdefault(uid, instance) != instance):
            raise ValueError("instance_identity")
        src = item["source"]
        if src == "hand":
            if item["kind"] not in ("play_char", "play_event") or uid not in states[p]["hand"]:
                raise ValueError("hand_identity")
        elif (item["kind"] not in ("move", "use_act") or src not in STAGE_ORDER
              or states[p]["stage"][src]["cards"][-1:] != [uid]):
            raise ValueError("stage_identity")
    return dict(wire, me=visible(states[p], ids), op=visible(states[3-p], ids)), uids


def execution(before, after):
    """Positive evidence at the next observed boundary, never a policy receipt."""
    answer = before["answer"]
    kind, uid, slot, dest = canonical_action(answer)
    seat = before["seat"]
    if kind == "pass":
        return after["turn"] != before["turn"] or after["phase"] != "Main"
    old, new = (next(s for s in r["state"] if s["seat"] == seat) for r in (before, after))
    if kind == "play_char":
        return uid in old["hand"] and uid not in new["hand"] and new["stage"][slot]["cards"][-1:] == [uid]
    if kind == "move":
        return (old["stage"][slot]["cards"][-1:] == [uid]
                and new["stage"][dest] == old["stage"][slot]
                and new["stage"][slot] == old["stage"][dest])
    # Event/ACT resolution can span nested decisions. A later snapshot alone is insufficient.
    return False


class ParityTape(Tape):
    def __init__(self, db, rows):
        self.frames = []
        self.pending = None
        super().__init__(db, rows)

    def inferred(self):
        return any(k.startswith(("inferred_", "normalized_")) and v for k, v in self.boundaries.items())

    def compare_state(self, row):
        if len(row.get("state", [])) != 2 or {s["seat"] for s in row["state"]} != {1, 2}:
            self.fail("missing_seat_state", row)
        super().compare_state(row)
        # Never credit hypothetical states tried by legacy inference or a lookahead.
        if (self.pending is not None and self.gs is self.engine.gs
                and self.rows[self.cursor - 1] is row and row["seq"] > self.pending["seq"]):
            self.pending.update(next_state=row["seq"], inferred=self.inferred(),
                                execution=execution(self.intent, row))
            self.pending = None

    def main_action(self, req, row):
        actions = arena.enumerate_actions(self.engine, req)
        encoded = arena.observe(self.engine, req, actions)
        python = [key(a, self.native_keys[a.instance] if a.instance is not None else None)
                  for a in actions]
        frame = dict(seq=row["seq"], seat=row["seat"], inferred=self.inferred(),
                     python=len(actions), selected=row["answer"]["kind"])
        self.frames.append(frame)
        try:
            wire, uids = native_inputs(row, self.ids)
            frame["native"] = len(uids)
            ns, nc, menu = native_arena.project(wire)
            native = [key(a, uid) for a, uid in zip(menu, uids, strict=True)]
            order = align(native, python)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self.fail("menu_unavailable", row, reason=str(exc))
        for side, seat in (("me", req["p"]-1), ("op", 2-req["p"])):
            snapshot = arena.public_snapshot(self.gs.players[seat], side == "me")[0]
            for field, value in snapshot.items():
                if wire[side][field] != value:
                    self.fail("visible_state_difference", row, field=f"{side}.{field}",
                              native=wire[side][field], python=value)
        if order is None:
            self.fail("semantic_difference", row, missing=list((Counter(native)-Counter(python)).elements()),
                      extra=list((Counter(python)-Counter(native)).elements()))
        # Card IDs can differ despite identical numeric features (e.g. a rarity suffix).
        for i, j in enumerate(order):
            left, right = menu[i].card["id"], actions[j].card["id"]
            if left != right:
                self.fail("card_id_difference", row, field="candidate.id", native=left, python=right)
        frame.update(order=order, moves=sum(a.kind == "move" for a in actions),
                     kinds=dict(Counter(a.kind for a in actions)))
        kind, indexes = compare_encoded((ns, nc), encoded, order)
        if kind:
            self.fail(kind, row, indexes=indexes)
        answer = canonical_action(row["answer"])
        matches = []
        for i, (a, uid) in enumerate(zip(menu, uids, strict=True)):
            dest = a.destination if a.kind == "move" else None
            if (a.kind, uid, a.slot, dest) != answer:
                continue
            if a.kind == "use_act" and (row.get("detail") or {}).get("effect") != a.ability_ref["effect_number"]:
                continue
            matches.append(i)
        if len(matches) != 1:
            self.fail("answer_identity", row)
        i = matches[0]
        action = actions[order[i]].answer
        if action["kind"] == "play_char" and self.cursor + 1 < len(self.rows):
            if preplay_swap(row, *self.rows[self.cursor:self.cursor+2]) is not None:
                # Legacy Tape can normalize this pair. No independent second menu after the swap.
                self.fail("compound_menu_missing", row)
        frame.update(native_index=i, python_index=order[i],
                     encoding_sha256=sha256(ns.numpy().tobytes()+nc.numpy().tobytes()).hexdigest())
        self.intent = row
        self.pending = frame
        return action


def classify(diff):
    if not diff:
        return "complete"
    k = diff["kind"]
    if k == "menu_unavailable":
        reason = diff["reason"]
        if reason == "missing_menu":
            return "capture_or_unsupported"
        return "mapping" if "mapping" in reason or "identity" in reason else "invalid_frame"
    if k in ("mask", "candidate_encoding", "state_encoding"):
        return "encoding"
    if k in ("native_record_missing", "compound_menu_missing"):
        return "capture"
    if k == "shuffle_inventory_difference":
        return "random_or_inventory"
    if k == "decision_difference" and (diff.get("python_prompt") or "").startswith("是否将此卡放到卡组底?"):
        return "possible_missing_scry"
    if k in ("card_id_difference", "visible_state_difference"):
        return "visible_identity_or_state"
    if k == "state_difference":
        return "execution_or_state"
    if k in ("candidate_difference", "semantic_difference"):
        return "legal_menu"
    return "event_or_rule_unresolved"


def game_id(rows):
    # Ignore run-specific session metadata and event numbering when checking copies.
    evidence = [{k: v for k, v in row.items() if k not in ("seq", "game", "menu")} for row in rows]
    return sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    from native_replay import CardDB, compare_game, read_tape

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--game-root", type=Path, required=True)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.game_root / "Weiss Schwarz_Data/StreamingAssets/Cards"
    if not root.is_dir() or args.output.exists():
        parser.error("missing card library or output already exists")
    db = CardDB(root)
    seen, games = set(), []
    for path in args.tape:
        raw = path.read_bytes()
        grouped = read_tape(path, raw)
        if not grouped:
            parser.error("empty replay tape")
        for number, rows in grouped.items():
            digest = game_id(rows)
            if digest in seen:
                parser.error("duplicate replay game")
            seen.add(digest)
            result = compare_game(db, number, rows, tape_type=ParityTape)
            result.update(tape_sha256=sha256(raw).hexdigest(), game_sha256=digest,
                          category=classify(result["first_difference"]),
                          terminal=rows[-1]["type"] == "winner",
                          main_total=sum(r.get("decision") == "main_action" for r in rows))
            games.append(result)
    report = dict(engine=arena.engine_fingerprint(), effect_version=arena.EFFECT_SIGNATURE_VERSION,
                  action_encoding=arena.ACTION_ENCODING_VERSION, games=games)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
    print(dict(Counter(game["category"] for game in games)))
    return int(not games or any(g["first_difference"] or not g["frames"]
                                or any(f["inferred"] or not f.get("execution") for f in g["frames"])
                                or any(k.startswith(("inferred_", "normalized_")) for k in g["matched_boundaries"])
                                for g in games))


if __name__ == "__main__":
    raise SystemExit(main())
