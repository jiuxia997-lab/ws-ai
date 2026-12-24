"""R122 frozen synchronous windows. No optimizer, no game process."""
from copy import deepcopy
import json
import os
import socket
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import arena
import native_arena as wire
from native_active import NativeEpisode, sample_sync, verify_sync_predictions
from test_native_arena import frame_for_clock
from cards import Card


def fixture(kind, *, lethal=False, count=1, ordinary=False):
    eng, req, frame = frame_for_clock()
    gs = eng.gs
    p = gs.players[0]
    frame.update(turn=1, t=kind, sync=dict(version="a2_sync_v1", turn=1, main=2, moves=1,
                                         stage=[None]*5, last=None, effect=None))
    eng.main_actions_this_turn, eng.stage_moves_this_turn = 2, 1
    eng.stack = []
    if kind == "clock":
        return eng, req, frame
    if kind == "main_action":
        card = p.hand.top
        gs.move(card, p.stage["mid"])
        swap = []
        if count == 2:
            other = gs.spawn(Card("other", color="R"), 0)
            gs.move(other, p.stage["rightback"])
            swap.append(other.uid)
        pair = [card.uid, *swap]
        eng.last_main_move = (gs.turn_no, 0, "rightback", "mid", frozenset(pair))
        frame["sync"].update(stage=[None, card.uid, None, None, swap[0] if swap else None],
                             last={"from": 4, "to": 1, "pair": pair})
        frame["me"], _ = arena.public_snapshot(p, True)
        req = dict(t=kind, p=1, acts=[dict(kind="move", slot="mid", destination="rightback"),
                                     dict(kind="pass")],
                   cards=[eng._act_card(card, 0, slot="mid"),
                          dict(i=1, id="", lv=0, co=0, pw=0, so=0, col=4, cat="H", tr="",
                               st=False, pos=0, rest=False, fa=False, slot="pass")])
        frame.update(amt=0, actions=[dict(kind="move", instance=card.uid, source="mid", slot=1,
                                       destination=4, ability=None, target=None, amount=1, skip=False),
                                  dict(kind="pass", instance=None, source=None, slot=-1,
                                       destination=-1, ability=None, target=None, amount=0, skip=True)],
                     cards=[dict(arena.encode.card_json(card, 0), arenaStand=True), None])
        return eng, req, frame
    if lethal:
        for zone, n in ((p.level_zone, 3), (p.clock, 6)):
            for _ in range(n):
                gs.move(gs.spawn(Card("payment", color="R"), 0), zone)
        p.level = p.level_zone.size
        frame["arena"]["meColors"] = 4
    source = p.hand.top
    effect = dict(parent=3, source=source.id, uid=source.uid, pc=1)
    frame["sync"]["effect"] = effect
    req = dict(t=kind, p=1, amt=1, opt=1)
    if kind == "yesno":
        body = ["PayCost SendFromWaitingRoomToBottom 1 Clock HasTrait X", "{", "SearchDeck Any", "}"]
        if ordinary:
            body = ["Question Ask?"]
        effect.update(command=body[0].split()[0], route="question" if ordinary else "payment",
                      lines=["{", *body, "}"])
        eng.stack = [dict(owner=1, source=source.uid, body=body, path=[0], returned=False)]
        if not ordinary:
            del req["amt"]
        req.update(effect_source=source.uid, meta="Ask?" if ordinary else "Pay "+body[0][8:]+"?")
        frame["actions"] = [dict(kind=k, skip=i == 0, amount=i, target=None, instance=None,
                                 slot=-1, destination=-1, source=None, ability=None)
                            for i, k in enumerate(("decline", "accept"))]
        frame["cards"] = [None, None]
    else:
        for i in range(count):
            gs.move(gs.spawn(Card("candidate"+str(i), color="R", power=i*1000), 0), p.deck)
        pool = list(p.deck.cards)
        req.update(opt=True, meta="SearchDeck", uids=[c.uid for c in pool], ids=[c.id for c in pool])
        effect.update(command="SearchDeck", lines=["{", "SearchDeck Any", "}"], route="target",
                      identity="tx_token_v1", tokens=list(req["uids"]), uids=list(req["uids"]),
                      zone="deck", min=0, max=1, pool=list(req["uids"]), ids=list(req["ids"]))
        frame["cards"] = [dict(arena.encode.card_json(c, i), arenaStand=True) for i, c in enumerate(pool)] + [None]
        frame["actions"] = [dict(kind="choose", skip=False, amount=1, target=c.uid, instance=None,
                                 slot=-1, destination=-1, source=None, ability=None) for c in pool] + [
            dict(kind="skip", skip=True, amount=0, target=None, instance=None,
                 slot=-1, destination=-1, source=None, ability=None)]
        eng.optional_last = lethal and count == 1
    frame["me"], _ = arena.public_snapshot(p, True)
    return eng, req, frame


class SyncTests(unittest.TestCase):
    def test_search_reference_tokens(self):
        from native_probe_guard import audit_search_tokens
        _, _, f = fixture("choose", count=2)
        f.update(event="decision", session="s", episode=1, decision=5, p=1)
        e = f["sync"]["effect"]
        e.update(identity="tx_token_v1", tokens=[41, 17], uids=[0, 0], pool=[41, 17])
        for a, token in zip(f["actions"], e["tokens"]):
            a["target"] = token
        wire._checked_projection(f)
        tx = dict(event="choice", kind="target", session="s", episode=1, seat=1, window=5,
                  id=e["parent"], at=e["pc"], template=e["source"], uid=e["uid"],
                  amount=1, optional=True, options=[41, 17], selected=[17])
        ex = dict(event="execution", session="s", episode=1, decision=5, seat=1,
                  index=1, action=f["actions"][1])
        self.assertEqual(audit_search_tokens([f, ex], [tx]), 1)
        for change in (dict(selected=[41]), dict(options=[17, 41]), dict(id=-1)):
            with self.assertRaises(ValueError):
                audit_search_tokens([f, ex], [dict(tx, **change)])
        for change in (dict(tokens=[0, 17]), dict(tokens=[17, 41]), dict(uids=[4, 4]),
                       dict(identity="fake"), dict(pool=[]), dict(pool=[17, 17])):
            bad = deepcopy(f)
            bad["sync"]["effect"].update(change)
            with self.assertRaises(ValueError):
                wire._checked_projection(bad)

    def test_parent_and_menu(self):
        for kind in ("yesno", "choose"):
            _, _, frame = fixture(kind)
            wire._checked_projection(frame)
            for field in ("parent", "source", "pc", "lines", "route"):
                bad = deepcopy(frame)
                del bad["sync"]["effect"][field]
                with self.assertRaises((ValueError, KeyError)):
                    wire._checked_projection(bad)
        for field, value in (("max", 2), ("pool", []), ("min", 1), ("zone", "other"), ("pc", False)):
            bad = deepcopy(frame)
            bad["sync"]["effect"][field] = value
            with self.assertRaises(ValueError):
                wire._checked_projection(bad)

    def test_unproven_history(self):
        _, _, frame = fixture("main_action", count=2)
        for key in ("last", "stage", "turn", "main", "moves"):
            broken = deepcopy(frame)
            del broken["sync"][key]
            with self.assertRaises(KeyError):
                wire._checked_projection(broken)
        frame["sync"]["last"]["pair"] *= 2
        with self.assertRaises(ValueError):
            wire._checked_projection(frame)

    def test_negotiated_episode(self):
        for kind, paid in (("yesno", True), ("choose", None)):
            _, _, f = fixture(kind)
            game = dict(session="probe", episode=1)
            reset = dict(game, event="reset", sync="a2_sync_v1", isolated_probe=True, controlled_seat=1)
            index = int(kind == "yesno")
            receipt = dict(game, event="execution", seat=1, decision=2, index=index,
                           action=f["actions"][index], source="model")
            ret = dict(game, event="sync_return", decision=2, seat=1, index=index,
                       parent=3, state=[0]*6, paid=paid)
            for corruption in ("none", "missing", "index", "paid", "parent", "handshake"):
                client, peer = socket.socketpair()
                with client, peer, tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp)/"trace"
                    with path.open("w") as log:
                        print(json.dumps(dict(reset, sync="bad") if corruption == "handshake" else reset), file=log)
                        print(json.dumps(f), file=log)
                    peer.sendall((json.dumps(f)+"\n").encode())
                    env = NativeEpisode(client, path, 1, timeout=1)
                    env.sync_a2 = True
                    env.reset()
                    if corruption == "handshake":
                        self.assertEqual(env.reason, "sync_handshake")
                        continue
                    with path.open("a") as log:
                        print(json.dumps(dict(receipt, index=1-index) if corruption == "index" else receipt), file=log)
                        if corruption != "missing":
                            item = dict(ret)
                            if corruption == "parent":
                                item["parent"] += 1
                            if corruption == "paid":
                                item["paid"] = False
                            print(json.dumps(item), file=log)
                        print(json.dumps(dict(game, event="terminal", winner="p1")), file=log)
                    env.step(index)
                    self.assertEqual(peer.recv(256).decode().strip(), f"pick_a2_sync_v1 probe 1 2 {index}")
                    self.assertEqual(env.terminated, corruption == "none", env.reason)
                    self.assertEqual(env.truncated, corruption != "none")
                    with self.assertRaises(RuntimeError):
                        env.step(index)

    def test_index_and_receipts(self):
        _, _, frame = fixture("choose")
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp)/"policy"
            env = NativeEpisode(None, trace, 1)
            env.sync_a2 = True
            env.frame = frame
            env.observation = (None, frame["actions"], torch.tensor([True, True]))
            for idx in (True, -1, 2):
                with self.assertRaises(ValueError):
                    env.step(idx)
            row = dict(session="probe", episode=1, decision=2, event="sync_return",
                       seat=1, index=1, parent=3, paid=None, state=[0]*6)
            for bad in ({}, {"parent": 4}, {"index": 0}, {"state": []}, {"paid": True}):
                env = NativeEpisode(None, trace, 1)
                env.sync_a2 = True
                env.game = ("probe", 1)
                env.settlements[("probe", 1, 2)] = (1, 3, None)
                trace.write_text(json.dumps(dict(row, **bad))+"\n")
                env._receipts()
                self.assertEqual(env.truncated, bool(bad), env.reason)

    @unittest.skipUnless(os.environ.get("WS_A2_CHECKPOINT"), "restricted R112 checkpoint")
    def test_frozen_driver(self):
        ck = Path(os.environ["WS_A2_CHECKPOINT"])
        model = wire.load_policy(ck, sync_a2=True)
        with self.assertRaises(ValueError):
            wire.load_policy(ck)
        with self.assertRaises(ValueError):
            wire.infer(model, frame_for_clock()[2])
        ref = arena.build_model_from_checkpoint(arena.load_checkpoint(ck)).eval().requires_grad_(False)
        self.assertTrue(all(torch.equal(w, ref.state_dict()[k]) for k, w in model.state_dict().items()))
        for kind, args in [("clock", {}), ("main_action", {}), ("main_action", dict(count=2)),
                           ("yesno", dict(ordinary=True)), ("yesno", {}),
                           ("yesno", dict(lethal=True)), ("choose", dict(count=2)),
                           ("choose", dict(lethal=True))]:
            with self.subTest(kind=kind, args=args):
                eng, req, frame = fixture(kind, **args)
                result = wire.infer(model, frame)
                idx = sample_sync(result, torch.Generator().manual_seed(917))
                row = dict(result, version=wire.sync.VERSION, policy_sha256=wire.sync.PIN,
                           sample_seed=917, index=idx, action=frame["actions"][idx],
                           logp=result["log_probs"][idx])
                saved = json.loads(json.dumps(row, allow_nan=False))
                self.assertEqual(verify_sync_predictions(model, [frame], [saved], 917, wire.sync.PIN), 0)
                with self.assertRaises(ValueError):
                    verify_sync_predictions(model, [frame], [dict(saved, logp=saved["logp"]+.1)], 917, wire.sync.PIN)
                driver = arena.ArenaDriver(eng, ref, None, record=True, greedy=True)
                evidence = {}
                fn = ref.policy_distribution

                def capture(*a, **kw):
                    out = fn(*a, **kw)
                    evidence.update(lp=out[0][0], cats=kw["categories"][0], mask=kw["mask"][0])
                    return out

                with patch.object(ref, "policy_distribution", capture):
                    driver.answer(req)
                row = driver.trajectory[0]
                self.assertEqual(arena.enumerate_actions(eng, req)[0].kind, result["order"][0]["kind"])
                self.assertEqual(row.state.tolist(), result["state"])
                self.assertEqual(row.candidates.tolist(), result["candidates"])
                self.assertEqual(row.card_ids.tolist(), result["card_ids"])
                self.assertEqual(evidence["mask"].tolist(), result["mask"])
                self.assertEqual(evidence["cats"].tolist(), result["categories"])
                self.assertEqual([a.kind for a in arena.enumerate_actions(eng, req)],
                                 [a["kind"] for a in result["order"]])
                lp = torch.tensor([x if x is not None else -torch.inf for x in result["log_probs"]])
                torch.testing.assert_close(lp, evidence["lp"], rtol=0, atol=1e-6)
                torch.testing.assert_close(torch.tensor(result["probabilities"]), evidence["lp"].exp(),
                                           rtol=0, atol=1e-6)
                print("equivalence", kind, args, float((lp.exp()-evidence["lp"].exp()).abs().max()),
                      float((lp[lp.isfinite()]-evidence["lp"][lp.isfinite()]).abs().max()))
                if kind == "yesno" and not args.get("ordinary"):
                    self.assertEqual(result["yesno_v1"][0], 1)
                    if args.get("lethal"):
                        self.assertEqual(result["probabilities"], [1., 0.])
                if kind == "choose":
                    self.assertEqual(result["last"], bool(args.get("lethal")))
                frame["op"]["hand"] = ["private-different"]
                frame["me"]["deck_order"] = ["unseen"]
                self.assertEqual(wire.infer(model, frame), result)
                if kind == "main_action":
                    self.assertEqual(result["candidates"][0][-1], 1)
                if kind == "choose" and args.get("count") == 2:
                    for group in ("actions", "cards"):
                        frame[group][:2] = reversed(frame[group][:2])
                    for group in ("pool", "ids", "tokens", "uids"):
                        frame["sync"]["effect"][group].reverse()
                    for i in range(2):
                        frame["cards"][i]["i"] = i
                    other = wire.infer(model, frame)
                    torch.testing.assert_close(torch.tensor(other["probabilities"]),
                                               torch.tensor(result["probabilities"])[[1, 0, 2]], atol=1e-6, rtol=0)
