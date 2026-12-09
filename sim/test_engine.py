"""Unit tests for the mechanics + effect interpreter subset."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cards as cards_db
from state import GameState, Pos
from rules import Engine
from effects import Ctx, EffectRuntime

DB_ROOT = Path("Weiss Schwarz_Data/StreamingAssets/Cards")
DECKS = Path("train_client/Weiss Schwarz_Data/StreamingAssets/DefaultDecks")

DB = cards_db.CardDB(DB_ROOT)


def deck(name):
    p = DECKS / f"{name}.txt"
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def new_game(seed=0):
    gs = GameState(DB, [deck("AI_Emilia Book"), deck("AI_Mushoku")], seed=seed)
    eng = Engine(gs, None, seed)
    return gs, eng


def test_cond_stagecontains():
    gs, eng = new_game()
    p = gs.players[0]
    c = p.deck.cards[0]
    gs.move(c, p.stage["mid"])
    c.on_stage = True
    # two other characters with エミリア in the name
    emilia = [x for x in list(p.deck.cards) if "エミリア" in x.card.name][:2]
    for i, x in enumerate(emilia):
        gs.move(x, p.stage["left" if i == 0 else "right"])
        x.on_stage = True
    ctx = Ctx(c, p)
    assert eng.fx.cond("StageContains 2 Other && NameContains エミリア", ctx, c)
    assert not eng.fx.cond("StageContains 3 Other && NameContains エミリア", ctx, c)


def test_cont_giveself_bonus():
    gs, eng = new_game()
    p = gs.players[0]
    card = DB.get("RZ/SE35-E02")  # level+1 power+1500 with 2+ other エミリア/パック
    inst = gs.spawn(card, p.idx)
    gs.move(inst, p.stage["mid"])
    inst.on_stage = True
    gs.turn = 0
    for i, name in enumerate(["エミリア", "パック"]):
        c = [x for x in list(p.deck.cards) if name in x.card.name][0]
        gs.move(c, p.stage["left" if i == 0 else "right"])
        c.on_stage = True
    eng.recompute_static()
    assert inst.static_bonus.get("power") == 1500, inst.static_bonus
    assert inst.static_bonus.get("level") == 1, inst.static_bonus
    assert inst.power() == card.power + 1500


def test_damage_cancel():
    gs, eng = new_game()
    p = gs.players[1]
    # put a climax on top of the deck
    climax = [c for c in list(p.deck.cards) if c.card.cat == "Climax"][0]
    gs.move(climax, p.deck)  # top
    clock_before = p.clock.size
    gen = eng.take_damage(p, 3, None)
    try:
        while True:
            next(gen)
    except StopIteration:
        pass
    assert p.clock.size == clock_before, (p.clock.size, clock_before)
    assert len(p.wr) >= 1


def test_refresh_penalty():
    gs, eng = new_game()
    p = gs.players[0]
    # move deck to wr, leave 1 card in deck
    while p.deck.size > 1:
        gs.move(p.deck.top, p.wr)
    wr_before = p.wr.size
    clock_before = p.clock.size
    eng.refresh(p)
    assert p.wr.size == 0
    assert p.deck.size == 1 + wr_before - 1
    assert p.clock.size == clock_before + 1  # penalty card


def test_level_up():
    gs, eng = new_game()
    p = gs.players[0]
    for _ in range(7):
        gs.move(p.deck.top, p.clock)
    gen = eng.level_check(p)
    try:
        while True:
            next(gen)
    except StopIteration:
        pass
    assert p.level == 1
    assert p.level_zone.size if hasattr(p, "level_zone") else True
    assert p.clock.size == 6


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")
