"""Offline native prior replay on historical CH-0.7 decisions."""
import json
import sys
import argparse
from dataclasses import replace
from r174_ledger import reconcile, read
from collections import Counter
from pathlib import Path
from r174_protocol import BASE, DECKS
from r174_verify import digest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "trainer/sim"))
import live_search as ls
import native_arena as wire
import torch
import arena
import quest_features as qf
import native_sync
from types import SimpleNamespace


def audit():
    torch.set_num_threads(1)
    model = wire.load_policy(BASE / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt", sync_a2=True,
                             v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
    db = wire._get_native_card_db()
    seen, hits, hashes = set(), set(), {}
    totals, reasons, columns = Counter(), Counter(), Counter()
    root = BASE / "r171/eval_ch07_yn_all3_128/H_yn_all3_8deck_128"
    for file in sorted(root.glob("g*/native_policy.jsonl")):
        slot = int(file.parent.name[1:])
        deck = DECKS[(slot-1)//16]
        ids = ls.load_deck_ids(REPO / "decks/ch07" / (deck+".txt"))
        hashes[file.parent.name] = digest(file)
        search = ls.LiveWithinTurnSearcher(model, db, ids, ids, k_det=6, max_cands=5)
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            f = json.loads(line)
            if not isinstance(f, dict) or f.get("event") != "decision":
                continue
            identity = (slot, *wire.identity(f))
            if identity in seen:
                raise ValueError(identity)
            seen.add(identity)
            if f["t"] == "attack_mode" and "stage_uids" not in f["op"]:
                totals["unverified_attack_targets"] += 1
                continue
            try:
                res = wire.infer(model, f, own_deck_ids=ids)
            except ValueError as error:
                reasons[str(error)] += 1
                totals["invalid"] += 1
                continue
            totals["frames"] += 1
            totals["candidates"] += len(f["actions"])
            for i, value in enumerate(res["state"][-6:]):
                columns[f"S{i}"] += int(value != 0)
            for row in res["candidates"]:
                for i, value in enumerate(row[-6:]):
                    columns[f"C{i}"] += int(value != 0)
            effect = f["sync"].get("effect") or {}
            if effect.get("identity") == "tx_token_v1":
                totals["token_menus"] += 1
                stage = set(f["sync"]["stage"][:3]) - {None}
                for token, row in zip(f["actions"], res["candidates"], strict=True):
                    if token["target"] in stage:
                        totals["token_collisions"] += 1
                    if any(row[-3:-1]):
                        raise ValueError("search token classified as stage instance")
            key = (deck, f["t"])
            if (key in hits or key[1] not in ls.PHASE_FOR_DECISION or len(f["actions"]) < 2
                    or not f["arena"]["ownTurn"]):
                continue
            index, info = search.select_action(f, res)
            if not 0 <= index < len(f["actions"]):
                raise ValueError(identity)
            totals["attempts"] += 1
            if info["searched"]:
                hits.add(key)
            else:
                reasons[info.get("reason", "filtered")] += 1
    return dict(protocol="historical_offline_replay", counts=totals, nonzero=columns, sources=hashes,
                search_coverage=sorted(hits), misses=reasons, missing=sorted(
                    (d, t) for d in DECKS for t in ls.PHASE_FOR_DECISION if (d,t) not in hits))


def compare_probe(root):
    """Compare all twelve semantic columns on observed, extended native frames."""
    db = wire._get_native_card_db()
    ids = ls.load_deck_ids(BASE / "human_play/client/BepInEx/offline-decks/WsTrainP2.txt")
    totals, changes = Counter(), []
    events, fallback, sources = Counter(), Counter(), Counter()
    ledger = reconcile(root, read(root, "native_policy.jsonl"))
    pending = {}
    incomplete = []
    for line in (root / "native_policy.jsonl").read_text(encoding="utf-8-sig").splitlines():
        frame = json.loads(line)
        ev = frame["event"]
        events[ev] += 1
        key = frame["session"], frame["episode"], frame.get("decision")
        if ev == "fallback":
            fallback[frame["reason"] + "/" + frame["kind"]] += 1
        if ev == "execution":
            seat, actions = pending.pop(key)
            idx = frame["index"]
            if (seat != frame["seat"] or not 0 <= idx < len(actions)
                    or actions[idx] != frame["action"]):
                raise ValueError(f"invalid execution {key}")
            sources[frame["source"]] += 1
        if ev != "decision":
            continue
        if key in pending or frame["p"] != 2:
            raise ValueError(key)
        pending[key] = frame["p"], frame["actions"]
        if frame["teacher_candidates"]:
            totals["teacher_menus"] += 1
        _, _, acts = wire._checked_projection(frame)
        if frame["t"] == "attack_mode":
            if "stage_uids" in frame["op"]:
                arena.validate_attack_target(frame)
            else:
                totals["unverified_attack_targets"] += 1
        for side in ("me", "op"):
            view = frame[side]
            visible_count = (sum(view[k] for k in ("lv","clk","stk","hnd","dk","wr","mem","clx"))
                             + sum(map(bool, view["stage"])) + sum(map(len, view["stage_markers"])))
            if view.get("trigger_cards"):
                totals["trigger_slots"] += len(view["trigger_cards"])
                visible_count += len(view["trigger_cards"])
            if view.get("scry_count"):
                totals["scry_slots"] += view["scry_count"]
                visible_count += view["scry_count"]
            if visible_count != 50:
                incomplete.append([frame["decision"], side, 50-visible_count])
        me = frame["me"]
        stage = {}
        for slot, uid, position in zip(ls.STAGE_ORDER, frame["sync"]["stage"], me["stage_pos"], strict=True):
            if uid is not None:
                stage[slot] = SimpleNamespace(size=1, top=SimpleNamespace(
                    uid=uid, pos=(ls.Pos.STAND, ls.Pos.REST, ls.Pos.REVERSE)[position]))
        def zone(key):
            return SimpleNamespace(cards=[SimpleNamespace(card=db.get(cid), face_up=True) for cid in me[key]])
        player = SimpleNamespace(stage=stage, own_deck_ids=frozenset(ids), level_zone=zone("lv_cards"),
                                 hand=zone("hand"), memory=zone("mem_cards"))
        player.memory.size = me["mem"]
        gs = SimpleNamespace(players=[None, player], db=db, phase=frame["phase"])
        effect = frame["sync"]["effect"] or {}
        eng = SimpleNamespace(gs=gs, stack=[{"body": effect.get("lines", [])}])
        req = dict(t=frame["t"], p=2)
        if effect:
            req.update(native_sync.request_features(frame))
        sim_acts = acts
        if effect.get("identity") == "tx_token_v1":
            sim_acts = [replace(a, target=None, instance=None) for a in acts]
        sim_s, sim_c = qf.extract_semantic_features(eng, req, sim_acts)
        real_s, real_c = qf.extract_semantic_features_from_frame(frame, acts, db, own_deck_ids=ids)
        totals["frames"] += 1
        totals["actions"] += len(acts)
        for tag, expected, actual in [("S", sim_s, real_s)] + [("C", x, y) for x,y in zip(sim_c, real_c, strict=True)]:
            for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
                totals[tag+str(i)] += int(y != 0)
                if x != y:
                    changes.append((frame["decision"], frame["t"], tag+str(i), x, y))
    if (pending or not totals["frames"] or events["terminal"] != 1 or events["sync_abort"]
            or events["reset"] != 1 or frame["event"] != "terminal"):
        raise ValueError("incomplete probe")

    return dict(protocol="native_isolated_mixed", counts=totals, events=events, sources=sources, fallbacks=fallback,
                **ledger, incomplete_zones=incomplete, differences=changes, trace=digest(root / "native_policy.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", nargs="?", type=Path)
    parser.add_argument("--require-zero-teacher", action="store_true")
    args = parser.parse_args()
    if args.require_zero_teacher and not args.probe:
        parser.error("zero-teacher validation requires a complete probe")
    result = compare_probe(args.probe) if args.probe else audit()
    print(json.dumps(result, indent=2))
    if args.require_zero_teacher and not result["zero_teacher"]:
        raise SystemExit(2)
    if (result["counts"].get("invalid") or result.get("missing") or result.get("differences")
            or result.get("incomplete_zones")):
        raise SystemExit(1)
