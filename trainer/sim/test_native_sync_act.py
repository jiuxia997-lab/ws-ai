"""Public ACT contracts on synthetic menus. No engine launch or weight updates."""
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import native_arena as wire
from native_active import NativeEpisode
from test_native_sync import fixture


class SyncActTests(unittest.TestCase):
    def test_menu(self):
        _, _, f = fixture("main_action")
        f.update(protocol=2, contract=wire.arena.ACT_CONTRACT_VERSION,
                 act_map=wire.arena.ACT_MAP_VERSION, map_sha256=wire.act_map.describe()["sha256"])
        a = f["actions"][0]
        uid = a["instance"]
        name = f["cards"][0]["id"]
        block = SimpleNamespace(arg="1 RestSelf", body=["Brainstorm 4"])
        digest = sha256(b"{\nBrainstorm 4\n}").hexdigest()
        ref = dict(schema=1, kind="act", id=f'nact:{f["session"]}:{f["episode"]}:{f["decision"]}:{uid}:1',
                   card=dict(template=name, instance=uid), slot="mid", ordinal=1, effect_number=1,
                   category="Act", granted=False, origin=None, map=f["act_map"],
                   semantic=dict(cost=block.arg, lines_sha256=digest, text_sha256="0"*64,
                                 requirement_sha256="1"*64, activation_limit=0))
        a.update(kind="use_act", destination=-1, ability=ref)
        with patch.object(wire.sync, "_act_blocks", return_value=[(2, block)]):
            actions = wire._checked_projection(f)[2]
            self.assertEqual([x.kind for x in actions], ["use_act", "pass"])
            self.assertEqual(actions[0].ability_index, 2)
            for obj, key, val in [(a, "slot", 2), (ref, "ordinal", 2), (ref["card"], "instance", uid+1),
                                  (ref["semantic"], "lines_sha256", "0"*64), (a, "kind", "hand_action"),
                                  (f["sync"]["stage"], 1, uid+1), (ref, "granted", True)]:
                old = obj[key]
                obj[key] = val
                with self.subTest(key=key), self.assertRaises(ValueError):
                    wire._checked_projection(f)
                obj[key] = old

    def test_optional_choose_card(self):
        _, _, f = fixture("choose")
        e = f["sync"]["effect"]
        e.update(command="ChooseCard", lines=["ChooseCard add"], pc=0, zone="other")
        # The shared fixture is a deck search. Other windows must reject its tokens.
        with self.assertRaisesRegex(ValueError, "search tokens"):
            wire.sync.effect(f)
        for key in ("identity", "tokens", "uids"):
            del e[key]
        wire._checked_projection(f)
        e["min"] = 1
        f["opt"] = 0
        with self.assertRaisesRegex(ValueError, "optional"):
            wire.sync.effect(f)

    def test_waiting_room_single(self):
        _, _, f = fixture("choose")
        e = f["sync"]["effect"]
        e.update(command="SearchWaitingRoom", lines=["SearchWaitingRoom Any"], pc=0, zone="other")
        # The shared fixture is a deck search. Other windows must reject its tokens.
        with self.assertRaisesRegex(ValueError, "search tokens"):
            wire.sync.effect(f)
        for key in ("identity", "tokens", "uids"):
            del e[key]
        f["me"]["wr"] = len(e["pool"])
        wire.sync.effect(f)
        f["me"]["wr"] = 0
        with self.assertRaisesRegex(ValueError, "waiting pool"):
            wire.sync.effect(f)

    def test_receipts(self):
        proof = dict(identity="ref", dispatch=1, payment=2, effect=4, before=2,
                     after=1, rest=True, zone="stage", discard=0, done=True, queue=True)
        action = dict(ability=dict(id="ref", semantic=dict(cost="1 RestSelf")))
        wire.sync.validate_act_return(dict(act=proof), action, 2)
        for bad in [dict(rest=False), dict(after=2), dict(queue=False), dict(done=False),
                    dict(payment=1), dict(identity="other"), dict(discard=1)]:
            with self.assertRaises(ValueError):
                wire.sync.validate_act_return(dict(act=dict(proof, **bad)), action, 2)
        with tempfile.TemporaryDirectory() as tmp:
            for event in ("terminal", "decision"):
                trace = Path(tmp)/"events"
                trace.write_text(json.dumps(dict(session="test", episode=1, decision=3,
                                                event=event, t="main_action"))+"\n")
                env = NativeEpisode(None, trace, 1)
                env.game = ("test", 1)
                env.sync_a2 = True
                env.settlements[("test", 1, 2)] = (1, 2, True, action, 2)
                env._receipts()
                self.assertTrue(env.truncated)
                self.assertIn("missing", env.reason)
