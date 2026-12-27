"""Single-threaded CPU contract tests for R190-B."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer/sim"))
import r190_semantics as s
from cards import Block, Card


def index_for(*cards, **kwargs):
    db = SimpleNamespace(cards={c.id: c for c in cards})
    db.get = db.cards.get
    return s.build_semantic_index(db, **kwargs)


def menu(index, *actions):
    return s.encode_menu(dict(actions=list(actions)), index)


class Contract(unittest.TestCase):
    def setUp(self):
        self.a = Card("A", blocks=[Block("Auto", "OnPlay", ["Heal 1"]),
                                   Block("Act", "1 RestSelf", ["DrawCard 2"]),
                                   Block("Act", "2", ["TargetLocation OpponentStage", "Bounce"])])
        self.idx = index_for(self.a)
        self.play = dict(kind="play_char", card="A")
        self.act = dict(kind="use_act", card="A", ability=1)

    def test_routing(self):
        out = menu(self.idx, self.play, self.act, dict(self.act, ability=2))
        fields = dict(zip(s.dsl.SCALES, out["dense"].T))
        self.assertEqual(len(fields), 48)
        torch.testing.assert_close(fields["stock"], torch.tensor([3,1,2])/8)
        torch.testing.assert_close(fields["heal"], torch.tensor([1,0,0])/4)
        torch.testing.assert_close(fields["draw"], torch.tensor([2,2,0])/6)
        self.assertTrue(fields["opponent"][2] > 0)
        self.assertEqual(len(set(map(tuple, out["tokens"].tolist()))), 3)

    def test_cost_and_target(self):
        def row(cost, zone):
            return s.dsl.summarize(Card("A", blocks=[Block("Act", cost, ["TargetLocation "+zone])]))
        self.assertNotEqual(row("1","Hand"), row("2","Hand"))
        self.assertNotEqual(row("1","Hand"), row("1","Memory"))

    def test_grant(self):
        act = Block("Act", "1", ["Repeat X", "{", "Burn X", "}"], granted=True)
        card = Card("B", blocks=[Block("Auto","OnUseAct",["GainEffect"], grants={0:[act]}), act])
        words = s.dsl.summarize(card)["words"]
        self.assertEqual(words.count("Burn"), 1)
        self.assertIn("RETURN", words)
        self.assertIn("X", words)
        idx = index_for(card)
        self.assertEqual(menu(idx, dict(self.act, card="B"))["tokens"][0,0], idx["vocab"]["ABILITY"])

    def test_holdout(self):
        def card(name):
            return Card(name, name=name, traits=(name,), blocks=[
                Block("Auto","OnAttack",["If NameEquals "+name,"{","DrawCard 1","}"])])
        x, y = card("one"), card("two")
        idx = index_for(x,y,allowed_ids=["one"])
        self.assertNotIn("two", idx["rows"])
        new = index_for(y, vocab=idx["vocab"])
        self.assertEqual(idx["rows"]["one"], new["rows"]["two"])
        self.assertEqual(s.get_semantic_metadata(idx), s.get_semantic_metadata(new))

    def test_relations_and_prompts(self):
        def row(name):
            return s.dsl.summarize(Card("A", blocks=[
                Block("Act", "Discard 1 NameEquals "+name, ["ChooseCharacterFromTargets "+name]),
                Block("Cont", "PlacedByIf HasTrigger Standby || NameEquals "+name,
                      ["PlaceOnStage true false"]) ]))
        self.assertEqual(row("Rest"), row("Some Name"))
        self.assertFalse(row("Some Name")["unknown"])

    def test_unknown(self):
        out = menu(self.idx, dict(card="missing"), dict(card=None), dict(self.act,ability=99))
        self.assertEqual(out["present"].tolist(), [True,False,True])
        self.assertEqual(out["tokens"][:,0].tolist(), [1,0,1])
        self.assertNotEqual(out["tokens"][0,1], out["tokens"][2,1])
        db = SimpleNamespace(cards={}, _missing={"missing":Card("missing")})
        db.get = db._missing.get
        self.assertFalse(s.build_semantic_index(db, allowed_ids=["missing"])["rows"])

    def test_partial_and_long(self):
        card = Card("P",blocks=[Block("Auto","OnPlay",["FutureOp", "DrawCard 1"]+
                                        ["GainPower 500"]*120+["Heal 1"])])
        row = index_for(card)["rows"]["P"]["card"]
        self.assertEqual(len(row["tokens"]), 96)
        self.assertEqual(row["dense"][-2:], [1,1])
        for w in ("DrawCard","UNK","TRUNC","Heal"):
            self.assertIn(s.dsl.VOCAB[w],row["tokens"])

    def test_public_only(self):
        class Guard(dict):
            def get(self, k, default=None):
                if k != "actions":
                    raise AssertionError(k)
                return super().get(k, default)

            def __getitem__(self, k):
                raise AssertionError(k)
        x = Guard(actions=[dict(self.act, instance=123, target=7, source=2)], y=object(),
                  audit=object(), public=object(), occupied=object(), card_ids=[9], mask=[True],
                  categories=[1], state=[0]*128, candidates=[[0]*120])
        out = s.encode_menu(x, self.idx)
        torch.testing.assert_close(out, menu(self.idx, self.act))
        self.assertFalse(s.encode_menu({"candidates":[[],[]],"card_ids":[1,2]},self.idx)["present"].any())

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"index.json"
            s.save_semantic_index(self.idx,path)
            original = path.read_bytes()
            copy = s.load_semantic_index(path)
            self.assertEqual(copy,self.idx)
            s.save_semantic_index(copy,path)
            self.assertEqual(original,path.read_bytes())

    def test_batch(self):
        item = menu(self.idx, self.play, self.act)
        with self.assertRaises(ValueError):
            s.collate_semantics([item],max_candidates=1)
        batch = s.collate_semantics([item],max_candidates=5)
        for value in batch.values():
            self.assertFalse(value[:,2:].any())
        self.assertEqual(batch["tokens"].dtype, torch.long)
        self.assertTrue(torch.equal(batch["token_mask"],batch["tokens"] != 0))

    def test_network(self):
        fixture = s.make_semantic_fixture()
        x = fixture["features"]
        self.assertTrue((fixture["candidate_mask"] & ~x["present"]).any())
        net = s.SemanticEncoder(fixture["vocab_size"])
        out = net(**x)
        self.assertEqual(out.shape,(2,4,64))
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(out[~x["present"]].any())
        perm = [2,0,3,1]
        torch.testing.assert_close(out[:,perm],net(**{k:v[:,perm] for k,v in x.items()}))
        torch.testing.assert_close(out[:1,:2],net(**{k:v[:1,:2] for k,v in x.items()}))
        out[:,:,0].sum().backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(net.embedding.weight.grad.abs().sum(),0)
        self.assertGreater(net.numeric[0].weight.grad.abs().sum(),0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
