"""Unit tests for the mechanics + effect interpreter subset."""
from __future__ import annotations

import sys
import argparse
from pathlib import Path
from unittest import SkipTest

sys.path.insert(0, str(Path(__file__).parent))

import cards as cards_db
from state import GameState, Pos
from rules import Engine
from effects import CostStatus, Ctx, EffectRuntime
from selfplay import DEFAULT_GAME_ROOT, conservation, load_deck

GAME_ROOT = None
DB = None


def new_game(seed=0):
    global DB
    if DB is None:
        root = GAME_ROOT or DEFAULT_GAME_ROOT
        DB = cards_db.CardDB(root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards")
    decks = [load_deck(name, GAME_ROOT) for name in ("AI_Emilia Book", "AI_Mushoku")]
    gs = GameState(DB, decks, seed=seed)
    eng = Engine(gs, None, seed)
    return gs, eng


def test_cond_stagecontains():
    gs, eng = new_game()
    p = gs.players[0]
    c = gs.spawn(DB.get("RZ/SE35-E02"), p.idx)
    gs.move(c, p.stage["mid"])
    c.on_stage = True
    emilia = [gs.spawn(DB.get(cid), p.idx) for cid in ("RZ/S46-E059", "RZ/S46-E061")]
    for i, x in enumerate(emilia):
        gs.move(x, p.stage["left" if i == 0 else "right"])
        x.on_stage = True
    ctx = Ctx(c, p)
    name = "エミリア" if "エミリア" in emilia[0].card.name else "Emilia"
    assert eng.fx.cond(f"StageContains 2 Other && NameContains {name}", ctx, c)
    assert not eng.fx.cond(f"StageContains 3 Other && NameContains {name}", ctx, c)
    gs.move(emilia[1], p.wr)
    assert not eng.fx.cond(f"StageContains 2 Other NameContains {name}", ctx, c)


def test_cont_giveself_bonus():
    gs, eng = new_game()
    p = gs.players[0]
    card = DB.get("RZ/SE35-E02")
    inst = gs.spawn(card, p.idx)
    gs.move(inst, p.stage["mid"])
    inst.on_stage = True
    gs.turn = 0
    emilia = gs.spawn(DB.get("RZ/S46-E059"), p.idx)
    puck = gs.spawn(DB.get("RZ/S46-E075"), p.idx)
    gs.move(emilia, p.stage["left"])
    gs.move(puck, p.stage["right"])
    eng.recompute_static()
    assert inst.static_bonus.get("power") == 1500, inst.static_bonus
    assert inst.static_bonus.get("level") == 1, inst.static_bonus
    assert inst.power() == card.power + 1500
    gs.turn = 1
    eng.recompute_static()
    assert inst.static_bonus == {}
    gs.turn = 0
    gs.move(puck, p.wr)
    eng.recompute_static()
    assert inst.static_bonus == {}


def test_book_climax_metadata_and_bonus():
    gs, eng = new_game()
    p = gs.players[0]
    book = gs.spawn(DB.get("RZ/S46-E096"), p.idx)
    emilia = gs.spawn(DB.get("RZ/S46-E059"), p.idx)
    gs.move(emilia, p.stage["mid"])
    gs.move(book, p.climax)
    eng.recompute_static()
    assert book.card.color.startswith("B")
    assert "Book" in eng.trigger_icons(book)
    assert emilia.static_bonus.get("soul") == 1
    assert emilia.static_bonus.get("power") == 1000


def test_normal_play_requires_level_and_color():
    gs, eng = new_game()
    p = gs.players[0]
    emilia = gs.spawn(DB.get("RZ/S46-E059"), p.idx)
    gs.move(emilia, p.hand)
    assert not any(a["kind"] == "play_char" for a in eng.legal_main_actions(p))
    p.level = 1
    assert not any(a["kind"] == "play_char" for a in eng.legal_main_actions(p))
    gs.move(gs.spawn(DB.get("RZ/S46-E066"), p.idx), p.clock)
    assert any(a["kind"] == "play_char" for a in eng.legal_main_actions(p))


def test_emilia_can_be_played_early_only_while_the_named_puck_is_in_clock():
    gs, eng, p, _ = empty_game()
    emilia = put(gs, p, p.hand, "RZ/S55-E059")
    puck = put(gs, p, p.wr, "RZ/S55-E062")
    if not any(b.arg == "InHand" for b in emilia.card.blocks):
        raise SkipTest("EarlyPlayInClock is absent from this card library")
    gs.move(puck, p.clock)
    p.level = 2
    put(gs, p, p.level_zone, cards_db.Card(id="blue", color="B"))
    for i in range(2):
        put(gs, p, p.stock, cards_db.Card(id=f"stock_{i}"))
    assert len([a for a in eng.legal_main_actions(p) if a["kind"] == "play_char"]) == 5
    assert emilia.level() == 2
    gs.move(puck, p.wr)
    assert eng.legal_main_actions(p) == [{"kind": "pass"}]
    assert emilia.level() == 3


def test_emilia_check_three_can_decline_even_with_one_card_to_choose():
    gs, eng, p, _ = empty_game()
    emilia = put(gs, p, p.stage["mid"], "RZ/S55-E059")
    if not any(b.arg == "OnPlay" and any(line.strip() == "Peek Deck 3" for line in b.body)
               for b in emilia.card.blocks):
        raise SkipTest("OnPlayCheck3 is absent from this card library")
    revealed = put(gs, p, p.deck, cards_db.Card(id="last"))
    previous = put(gs, p, p.wr, cards_db.Card(id="waiting"))
    ability = eng.fire("OnPlay", p, source=emilia)
    request = next(ability)
    assert request["opt"] and request["ids"] == [revealed.id]
    assert next_after_answer(ability, []) is None
    assert not p.hand.size and not p.wr.size and p.deck.size == p.clock.size == 1
    assert set(p.deck.cards + p.clock.cards) == {revealed, previous}


def test_reveal_up_to_single_card_stops_before_refresh_in_event():
    gs, eng, p, _ = empty_game()
    event = put(gs, p, p.hand, "BRD/W139-020")
    for _ in range(event.cost()):
        put(gs, p, p.stock, cards_db.Card("stock"))
    top = put(gs, p, p.deck, cards_db.Card("top", cat="Event"))
    previous = [put(gs, p, p.wr, cards_db.Card(str(i))) for i in range(3)]
    effect = eng.play_event(p, event)
    assert next(effect)["t"] == "yesno"
    menu = effect.send(True)
    assert menu["t"] == "choose" and menu["opt"] and menu["uids"] == [top.uid], menu
    assert p.clock.size == 0 and p.deck.size == 0 and top.zone is gs.effect_zone
    assert next_after_answer(effect, []) is None
    assert p.clock.size == 1 and p.wr.cards == [event] and not gs.effect_zone.size
    assert all(c in p.deck.cards + p.clock.cards for c in previous + [top])


def test_reveal_up_to_short_deck_paid_main_act():
    gs, eng, p, source, paid = main_act_fixture("OSK/S107-070", ["OSK/S133-061"] * 2)
    previous = put(gs, p, p.wr, cards_db.Card("waiting"))
    first, second = reversed(p.deck.cards)
    main = eng.main_phase(p)
    act = next(a for a in next(main)["acts"] if a["kind"] == "use_act")
    assert main.send(act)["t"] == "yesno"
    assert main.send(True)["t"] == "yesno"
    menu = main.send(True)
    assert menu["t"] == "choose" and menu["uids"] == [first.uid, second.uid], menu
    assert not p.clock.size and not p.stock.size and paid.zone is p.wr and source.zone is p.memory
    main.send([1])
    assert p.hand.cards == [second] and not gs.effect_zone.size
    assert p.clock.size == 1 and p.deck.size == 2 and not p.wr.size
    assert set(p.deck.cards + p.clock.cards) == {paid, previous, first}
    main.close()


def test_refresh_penalty_empties_single_card_wr_declares_deck_out():
    gs, eng, p, _ = empty_game()
    only_card = put(gs, p, p.wr, cards_db.Card("only"))
    assert p.deck.size == 0 and p.wr.size == 1
    list(eng.refresh(p))
    assert only_card.zone is p.clock
    assert p.deck.size == 0 and p.wr.size == 0
    assert gs.game_over is True and gs.winner == 1 - p.idx


def test_xingta_otoha_counts_visible_and_hidden_markers_without_changing_memory_cards():
    gs, eng, p, _ = empty_game()
    otoha = put(gs, p, p.hand, "STS/W140-003")
    if not otoha.card.blocks:
        raise SkipTest("STS/W140-003 is absent from this card library")
    host = put(gs, p, p.stage["mid"], cards_db.Card(id="host"))
    memory = [put(gs, p, p.memory, cards_db.Card(id=f"memory_{i}", level=1)) for i in range(2)]
    eng.hand_continuous(p)
    assert otoha.level() == 3
    marker = gs.spawn(cards_db.Card(id="marker"), p.idx)
    gs.attach_marker(marker, host, face_up=False)
    eng.hand_continuous(p)
    assert otoha.level() == 2 and all(card.level() == 1 for card in memory)


def test_character_play_enters_standing():
    gs, eng = new_game()
    p = gs.players[0]
    character = gs.spawn(cards_db.Card(id="plain", soul=1), p.idx)
    gs.move(character, p.hand)
    main = eng.main_phase(p)
    req = next(main)
    req = main.send(next(a for a in req["acts"] if a.get("slot") == "mid"))
    assert p.stage["mid"].top is character
    assert character.pos == Pos.STAND
    assert req["acts"][-1] == {"kind": "pass"}
    main.close()


def main_act_fixture(card_id, deck_ids):
    new_game()
    gs = GameState(DB, [[], []], seed=7)
    p = gs.players[0]
    source = gs.spawn(DB.get(card_id), p.idx)
    gs.move(source, p.stage["leftback"])
    for cid in reversed(deck_ids):
        gs.move(gs.spawn(DB.get(cid), p.idx), p.deck)
    paid = gs.spawn(DB.get("RZ/SE35-E02"), p.idx)
    gs.move(paid, p.stock)
    return gs, Engine(gs, None, seed=7), p, source, paid


def test_emilia_brainstorm_searches_once_per_climax():
    deck = ["RZ/S55-E096", "RZ/SE35-E02", "RZ/S46-E096", "RZ/S55-E061",
            "RZ/S55-E062", "RZ/SE35-E08", "RZ/S46-E059"]
    gs, eng, p, source, paid = main_act_fixture("RZ/S55-E065", deck)
    main = eng.main_phase(p)
    request = next(main)
    activation = next(a for a in request["acts"] if a["kind"] == "use_act")
    request = main.send(activation)
    for _ in range(2):
        assert request["t"] == "choose" and request["opt"]
        assert len(request["uids"]) == p.deck.size
        request = main.send([0])
    assert all(a["kind"] != "use_act" for a in request["acts"])
    assert source.pos == Pos.REST and not p.stock.size
    assert p.hand.size == 2 and p.deck.size == 1
    assert p.wr.size == 5 and paid in p.wr.cards and not gs.trigger_zone.size
    main.close()


def test_emilia_brainstorm_requires_an_all_spirit_stage():
    gs, eng, p, source, _ = main_act_fixture("RZ/S55-E065", [])
    unrelated = gs.spawn(cards_db.Card("non-spirit"), p.idx)
    gs.move(unrelated, p.stage["mid"])
    assert eng.legal_main_actions(p) == [{"kind": "pass"}]
    gs.move(unrelated, p.wr)
    assert eng.legal_main_actions(p)[0]["kind"] == "use_act"
    source.pos = Pos.REST
    assert eng.legal_main_actions(p) == [{"kind": "pass"}]


def test_emilia_brainstorm_does_not_search_on_zero_climaxes():
    deck = ["RZ/S55-E061", "RZ/S55-E062", "RZ/S46-E059", "RZ/SE35-E08", "RZ/SE35-E02"]
    gs, eng, p, _, _ = main_act_fixture("RZ/S55-E065", deck)
    main = eng.main_phase(p)
    activation = next(a for a in next(main)["acts"] if a["kind"] == "use_act")
    assert main.send(activation)["acts"] == [{"kind": "pass"}]
    assert not p.hand.size and p.deck.size == 1 and p.wr.size == 5
    assert not gs.trigger_zone.size
    main.close()


def test_emilia_brainstorm_refreshes_before_search_on_last_flip():
    deck = ["RZ/S55-E096", "RZ/SE35-E02", "RZ/S55-E061", "RZ/S55-E062"]
    gs, eng, p, source, paid = main_act_fixture("RZ/S55-E065", deck)
    for cid in ("RZ/SE35-E08", "RZ/S46-E059"):
        gs.move(gs.spawn(DB.get(cid), p.idx), p.wr)
    flips = list(p.deck.cards)
    main = eng.main_phase(p)
    activation = next(a for a in next(main)["acts"] if a["kind"] == "use_act")
    request = main.send(activation)
    assert request["t"] == "choose" and len(request["uids"]) == 2
    assert p.clock.size == 1 and p.clock.top not in flips
    assert all(card in p.wr.cards for card in flips)
    assert paid not in p.wr.cards and source.pos == Pos.REST and not gs.trigger_zone.size
    main.close()


def test_puck_peeks_current_deck_and_refreshes_after_selection():
    gs, eng, p, source, paid = main_act_fixture("RZ/SE35-E08", ["RZ/S55-E061", "RZ/S55-E096"])
    source.pos = Pos.REST
    climax, eligible = p.deck.cards
    main = eng.main_phase(p)
    activation = next(a for a in next(main)["acts"] if a["kind"] == "use_act")
    request = main.send(activation)
    assert request["t"] == "choose" and request["uids"] == [eligible.uid]
    assert source in p.memory.cards and not p.stock.size and not p.clock.size
    request = main.send([0])
    assert all(a["kind"] != "use_act" for a in request["acts"])
    assert p.hand.cards == [eligible] and not gs.effect_zone.size
    assert p.clock.size == 1 and {c.uid for c in p.deck.cards + p.clock.cards} == {paid.uid, climax.uid}
    main.close()


def test_starting_player_can_only_attack_once():
    gs, eng = new_game()
    p = gs.players[0]
    gs.turn_no = 1
    for slot in ("left", "mid", "right"):
        char = gs.spawn(cards_db.Card(id=slot, soul=1), p.idx)
        gs.move(char, p.stage[slot])
    attacks = eng.attack_phase(p)
    req = next(attacks)
    seen = []
    try:
        while True:
            seen.append(req["t"])
            req = attacks.send([0] if req["t"] == "attack_choice" else True)
    except StopIteration:
        pass
    assert seen.count("attack_choice") == 1
    assert p.stock.size == 1


def test_resume_attack_keeps_prior_actions_and_skips_draw_and_stand():
    gs, eng, p, _ = empty_game()
    gs.turn_no = 11
    used = put(gs, p, p.stage["left"], cards_db.Card(id="used"))
    available = put(gs, p, p.stage["mid"], cards_db.Card(id="available"))
    top = put(gs, p, p.deck, cards_db.Card(id="deck"))
    used.pos = Pos.REST
    p.played_names.add("prior event")
    turn = eng.play_turn_from(p, "Attack")
    request = next(turn)
    assert request["t"] == "attack_choice" and request["uids"] == [available.uid]
    assert next_after_answer(turn, []) is None
    assert p.deck.cards == [top] and used.pos == Pos.REST
    assert gs.turn_no == 11 and p.played_names == {"prior event"}


def test_terminal_refresh_completes_damage_packet():
    for cancel in (True, False):
        gs, eng, p, _ = empty_game()
        p.level = 3
        for _ in range(6):
            put(gs, p, p.clock, cards_db.Card(id="clock"))
        for _ in range(4):
            put(gs, p, p.wr, cards_db.Card(id="pool"))
        gs.replay_shuffle = lambda zone: None
        second = p.wr.cards[-2]
        if cancel:
            second.card = cards_db.Card(id="cx", cat="Climax")
        first = put(gs, p, p.deck, cards_db.Card(id="last"))
        assert list(eng.take_damage(p, 2, None)) == []
        assert gs.game_over and p.level == 4 and not gs.damage_zone.size
        assert p.deck.size == 2
        assert (p.wr if cancel else p.clock).cards[-2:] == [first, second]


def test_last_search_refreshes_before_explicit_shuffle():
    gs, eng, p, _ = empty_game()
    src = put(gs, p, p.stage["mid"], cards_db.Card(id="source"))
    last = put(gs, p, p.deck, cards_db.Card(id="last"))
    pool = [put(gs, p, p.wr, cards_db.Card(id=str(n))) for n in range(3)]
    seen = []
    gs.replay_shuffle = lambda zone: seen.append(list(zone.cards))
    search = eng.fx.run(["SearchDeck Any"], src, p)
    assert next(search)["uids"] == [last.uid]
    try:
        search.send([0])
    except StopIteration:
        pass
    assert seen == [pool, pool[:-1]] and p.clock.top is pool[-1] and p.hand.top is last


def test_formal_discard_self_cost_constraints():
    for suffix in ("RestSelf", "SendSelf WaitingRoom"):
        gs, eng, p, _ = empty_game()
        src = put(gs, p, p.stage["mid"], cards_db.Card(id="src"))
        discard = put(gs, p, p.hand, cards_db.Card(id="hand"))
        ctx = Ctx(src, p)
        spec = "1 Discard 1 Any " + suffix
        assert eng.fx.cost_plan(spec, ctx).status is CostStatus.INSUFFICIENT
        put(gs, p, p.stock, cards_db.Card(id="cost"))
        assert list(eng.fx._pay_effect_cost(spec, ctx, optional=False)) == []
        assert p.stock.size == 0 and discard.zone is p.wr
        assert (src.pos == Pos.REST if suffix == "RestSelf" else src.zone is p.wr)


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


def test_canceled_damage_moves_to_waiting_in_reveal_order():
    gs, eng, p, _ = empty_game()
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    climax = put(gs, p, p.deck, cards_db.Card(id="cancel", cat="Climax"))
    first = put(gs, p, p.deck, cards_db.Card(id="first"))
    assert list(eng.take_damage(p, 3, None)) == []
    assert p.wr.cards == [first, climax] and not p.clock.size


def test_parsed_emilia_with_omitted_soul_has_one():
    _, _, p, _ = empty_game()
    assert DB.get("RZ/SE35-E07").soul == 1


def test_puck_alarm_activates_from_clock_top_instead_of_stage():
    gs, eng, p, _ = empty_game()
    puck = put(gs, p, p.stage["leftback"], "RZ/S55-E062")
    for slot in ("left", "mid", "right"):
        put(gs, p, p.stage[slot], "RZ/S55-E061")
    assert list(eng.fire("StartClimaxPhase", p)) == []
    gs.move(puck, p.clock, face_up=True)
    alarm = eng.fire("StartClimaxPhase", p)
    assert next(alarm)["t"] == "choose"
    assert next_after_answer(alarm, [0]) is None
    assert p.stage["left"].top.bonus("power") == 2000


def test_replay_stage_swap_preserves_positions_and_markers():
    gs, _, p, _ = empty_game()
    eng = Engine(gs, None, stage_moves=True)
    a = put(gs, p, p.stage["left"], cards_db.Card(id="first"))
    b = put(gs, p, p.stage["mid"], cards_db.Card(id="second"))
    a.pos = Pos.REST
    marker = gs.spawn(cards_db.Card(id="marker"), p.idx)
    gs.attach_marker(marker, a, face_up=False)
    phase = eng.main_phase(p)
    request = next(phase)
    move = next(act for act in request["acts"] if act == {"kind": "move", "slot": "left", "destination": "mid"})
    next_request = phase.send(move)
    assert next_request["t"] == "main_action"
    assert (p.stage["left"].top, p.stage["mid"].top) == (b, a)
    assert a.pos == Pos.REST and a.markers.cards == [marker]
    assert next_after_answer(phase, {"kind": "pass"}) is None


def empty_game():
    new_game()
    gs = GameState(DB, [[], []], seed=7)
    return gs, Engine(gs, None, seed=7), *gs.players


def put(gs, player, zone, card):
    inst = gs.spawn(DB.get(card) if isinstance(card, str) else card, player.idx)
    gs.move(inst, zone)
    return inst


def test_end_discard_uses_original_indices_in_selection_order():
    gs, eng, p, _ = empty_game()
    cards = [put(gs, p, p.hand, cards_db.Card(id=str(i))) for i in range(9)]
    phase = eng.end_phase(p)
    assert next(phase)["amt"] == 2
    assert next_after_answer(phase, [2, 8]) is None
    assert p.wr.cards == [cards[2], cards[8]] and p.hand.size == 7


def test_next_attack_refreshes_stage_condition_after_departure():
    gs, eng, p, _ = empty_game()
    gs.turn, gs.turn_no = p.idx, 3
    source = put(gs, p, p.stage["mid"], "STS/W140-002")
    other = put(gs, p, p.stage["left"], "STS/W140-085")
    put(gs, p, p.stage["leftback"], "STS/W140-085")
    phase = eng.attack_phase(p)
    req = next(phase)
    assert source.power() == 7000
    def depart(player, slot, card):
        gs.move(card, player.wr)
        yield from ()
    eng.perform_attack = depart
    assert phase.send([req["uids"].index(other.uid)])["t"] == "attack_choice"
    assert source.power() == 3000
    phase.close()


def test_simultaneous_reverse_normal_effects_turn_player_first():
    gs, eng, p, o = empty_game()
    gs.turn, gs.turn_no = p.idx, 3
    for side in (p, o):
        put(gs, side, side.stage["mid"], "BRD/W139-027")
        for slot in ("left", "right"):
            put(gs, side, side.stage[slot], "BRD/W139-001")
        for i in range(5):
            put(gs, side, side.deck, cards_db.Card(id=str(i)))
    attack = eng.perform_attack(p, "mid", p.stage["mid"].top)
    assert next(attack)["t"] == "attack_mode"
    first = attack.send("frontal")
    assert first["t"] == "choose" and first["p"] == p.idx + 1
    assert p.stage["mid"].top.pos == o.stage["mid"].top.pos == Pos.REVERSE
    attack.close()


def test_focus_recovers_an_event_or_a_zero_cost_character():
    gs, eng, p, opp = empty_game()
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    focus = put(gs, p, p.deck, cards_db.Card(id="focus", cat="Climax", trigger="Focus"))
    put(gs, p, p.wr, cards_db.Card(id="paid", cost=1))
    event = put(gs, p, p.wr, cards_db.Card(id="event", cat="Event", cost=2))
    put(gs, p, p.wr, cards_db.Card(id="free"))
    trigger = eng.trigger_check(p, None, opp)
    request = next(trigger)
    assert request["opt"] and request["ids"] == ["event", "free"]
    try:
        trigger.send([0])
    except StopIteration:
        pass
    assert p.hand.cards == [event] and p.stock.cards == [focus]


def test_bar_returns_the_climax_and_can_stock_the_top_card():
    gs, eng, p, opp = empty_game()
    reserve = put(gs, p, p.deck, cards_db.Card(id="reserve"))
    stock = put(gs, p, p.deck, cards_db.Card(id="stock"))
    bar = put(gs, p, p.deck, cards_db.Card(id="bar", cat="Climax", trigger="Bar"))
    trigger = eng.trigger_check(p, None, opp)
    assert next(trigger)["t"] == "yesno"
    assert p.hand.cards == [bar]
    try:
        trigger.send(True)
    except StopIteration:
        pass
    assert p.deck.cards == [reserve] and p.stock.cards == [stock]


def test_choice_can_stock_a_character_with_a_double_soul_icon():
    gs, eng, p, opp = empty_game()
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    choice = put(gs, p, p.deck, cards_db.Card(id="choice", cat="Climax", trigger="Choice"))
    soul = put(gs, p, p.wr, cards_db.Card(id="two-soul", trigger="DoubleSoul"))
    put(gs, p, p.wr, cards_db.Card(id="blank"))
    trigger = eng.trigger_check(p, None, opp)
    assert next(trigger)["ids"] == ["two-soul"]
    assert trigger.send([0])["t"] == "yesno"
    try:
        trigger.send(True)
    except StopIteration:
        pass
    assert p.stock.cards == [soul, choice] and not p.hand.size


def test_reorder_visible_subset_and_atomic_swaps():
    for bad in (False, True):
        gs, eng, p, _ = empty_game()
        eng.deck_reorder = True
        hidden, a, b, c = [put(gs, p, p.deck, cards_db.Card(str(i))) for i in range(4)]
        effect = eng.fx.run(["Reorder"], None, p, targets=[a, b, c])
        req = next(effect)
        assert req["uids"] == [a.uid, b.uid, c.uid] and hidden.id not in req["ids"]
        assert req["pairs"] == [[a.uid, b.uid], [a.uid, c.uid], [b.uid, c.uid]]
        try:
            effect.send([[a.uid, b.uid], [a.uid, hidden.uid if bad else c.uid]])
        except StopIteration:
            assert not bad and p.deck.cards == [hidden, b, c, a]
        except ValueError:
            assert bad and p.deck.cards == [hidden, a, b, c]
        else:
            raise AssertionError("unexpected reorder continuation")


def test_marker_leaves_before_payment_body_but_auto_waits():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card("source"))
    host = put(gs, p, p.stage["left"], cards_db.Card("host"))
    auto = cards_db.Block("Auto", "OnSentFromAToB Marker WaitingRoom", ["Question marker"])
    marker = put(gs, p, p.hand, cards_db.Card("marker", blocks=[auto]))
    gs.attach_marker(marker, host, face_up=True)
    action = eng.fx.run(["PayCost Send 1 WaitingRoom Other", "{", "Question body", "}"], source, p)
    assert next(action)["t"] == "yesno"
    assert action.send(True)["meta"] == "body"
    assert p.wr.cards == [marker, host]
    assert action.send(False)["meta"] == "marker"
    assert list(action) == []


def test_main_terminal_and_immovable_destination():
    gs, eng, p, _ = empty_game()
    eng.stage_moves = True
    put(gs, p, p.stage["right"], cards_db.Card("mover"))
    fixed = put(gs, p, p.stage["mid"], cards_db.Card("fixed"))
    eng.recompute_static()
    fixed.static_bonus["cannot_move"] = 1
    moves = [a for a in eng.legal_main_actions(p) if a["kind"] == "move"]
    assert {a["destination"] for a in moves} == {"left", "leftback", "rightback"}
    assert all(a["slot"] == "right" for a in moves)
    eng.end_game(1)
    assert list(eng.main_phase(p)) == []


def test_optional_target_group_preserves_order_and_exposes_deck_reorder():
    for answer in ([], [1], [1, 0], [0, 0], [0, 1, 2], [-1]):
        gs, eng, p, _ = empty_game()
        source = put(gs, p, p.stage["mid"], cards_db.Card(id="source"))
        cards = [put(gs, p, p.deck, cards_db.Card(id=str(n))) for n in range(3)]
        effect = eng.fx.run(["ChooseCardsFromTargets 0 2 Any", "Reorder"],
                            source, p, targets=cards)
        req = next(effect)
        assert req["opt"] and req["amt"] == 2 and req["source_uid"] == source.uid
        assert req["uids"] == [c.uid for c in cards]
        valid = answer in ([], [1], [1, 0])
        try:
            effect.send(answer)
        except StopIteration as end:
            assert valid and end.value.targets == [cards[i] for i in answer]
            assert end.value.unsupported == (["Reorder"] if len(answer) > 1 else [])
        except ValueError as exc:
            assert not valid and "invalid optional target selection" in str(exc)
        else:
            raise AssertionError("one native group must not prompt twice")


def test_peek_at_opponents_bottom_targets_only_those_cards():
    gs, eng, p, opp = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card(id="source"))
    bottom, middle, top = [put(gs, opp, opp.deck, cards_db.Card(id=name))
                           for name in ("bottom", "middle", "top")]
    effect = eng.fx.run(["Peek BottomOfOpponentDeck 2", "ChooseCardsFromTargets 1 1 IsCharacter",
                         "MoveCardToBottom OpponentDeck", "PutTheRestIntoTheWaitingRoom"],
                        source, p, targets=[source])
    assert next(effect)["ids"] == ["bottom", "middle"]
    try:
        effect.send([1])
    except StopIteration:
        pass
    assert opp.deck.cards == [middle, top] and opp.wr.cards == [bottom]
    assert p.stage["mid"].top is source and not gs.effect_zone.size

    effect = eng.fx.run(["PeekTop OpponentDeck", "EndPeek"], source, p)
    assert next(effect, None) is None
    assert opp.deck.cards == [middle, top] and not p.deck.size and not gs.effect_zone.size


def test_played_event_can_move_to_memory():
    gs, eng, p, _ = empty_game()
    event = put(gs, p, p.hand, cards_db.Card(id="event", cat="Event", name="Test Event", blocks=[
        cards_db.Block("Effect", "", ["MoveCard Memory"]),
        cards_db.Block("Auto", "OnAttack", ["MoveCard WaitingRoom"]),
    ]))
    main = eng.main_phase(p)
    request = next(main)
    main.send(next(action for action in request["acts"] if action["kind"] == "play_event"))
    assert p.memory.cards == [event] and not p.wr.size and not gs.effect_zone.size
    assert event.card.name in p.played_names


def test_memory_entry_question_precedes_new_characters_on_play_cost():
    gs, eng, p, _ = empty_game()
    marker = put(gs, p, p.memory, "STS/W140-078")
    p.level = 1
    put(gs, p, p.level_zone, cards_db.Card(id="green", color="G"))
    host = put(gs, p, p.hand, "STS/W140-002")
    put(gs, p, p.hand, cards_db.Card("discard"))
    main = eng.main_phase(p)
    req = next(main)
    play = next(a for a in req["acts"] if a.get("hand") == 0 and a.get("slot") == "mid")
    assert main.send(play)["effect_source"] == marker.uid
    pay = main.send(True)
    assert marker.zone is host.markers and pay["effect_source"] == host.uid
    assert pay["meta"] == "Pay Discard 1 Any?"
    assert main.send(False)["t"] == "main_action"
    main.close()


def test_marker_grants_only_its_host_and_returns_to_memory_after_departure():
    gs, eng, p, _ = empty_game()
    host = put(gs, p, p.stage["mid"], cards_db.Card(id="host", power=3000))
    ally = put(gs, p, p.stage["left"], cards_db.Card(id="ally", power=2000))
    marker = put(gs, p, p.memory, cards_db.Card(id="recall", blocks=[
        cards_db.Block("Auto", "OnCardEntersLocation Stage", [
            "IfOther Not HasMarker && InLocation Stage", "{", "If InLocation Memory", "{",
            "TargetOther", "SaveTargets", "TargetSelf", "MarkerTargetsUnderSavedTarget_FaceUp", "}", "}",
        ]),
        cards_db.Block("Auto", "OnSentFromAToB Marker WaitingRoom", [
            "If InLocation WaitingRoom", "{", "MoveCard Memory", "}",
        ]),
        cards_db.Block("Cont", "MarkerGiveOwner", ["GainPower 1000"]),
    ]))
    assert list(eng.stage_entry_triggers(p, host)) == []
    assert host.marker_count == 1 and marker.zone is host.markers
    assert conservation(gs) == {0: 3, 1: 0}
    eng.recompute_static()
    assert host.power() == 4000 and ally.power() == 2000
    gs.move(host, p.stage["leftback"])
    assert marker.zone is host.markers and host.marker_count == 1
    gs.move(host, p.wr)
    assert list(eng.stage_waiting_triggers(host)) == []
    assert marker.zone is p.memory and host.zone is p.wr and host.marker_count == 0
    assert conservation(gs) == {0: 3, 1: 0}


def test_hand_reduction_checks_memory_hand_and_turn_conditions():
    gs, eng, p, opp = empty_game()
    target = put(gs, p, p.hand, cards_db.Card(id="target", name="Traveler", level=1, cost=1, color="B"))
    opp_target = put(gs, opp, opp.hand, target.card)
    put(gs, p, p.clock, cards_db.Card(id="blue", color="B"))
    statue = put(gs, p, p.memory, cards_db.Card(id="statue", blocks=[
        cards_db.Block("Cont", "MemoryGiveHand", [
            "If Not CardNamePlayedThisTurn Traveler && NameEquals Traveler", "{", "ChangeCost -1", "}",
        ]),
    ]))
    p.level = opp.level = 1
    assert any(a["kind"] == "play_char" for a in eng.legal_main_actions(p))
    assert target.cost() == 0
    eng.hand_continuous(opp)
    assert opp_target.cost() == 1
    p.played_names.add("Traveler")
    assert not any(a["kind"] == "play_char" for a in eng.legal_main_actions(p))
    p.played_names.clear()
    gs.move(statue, p.wr)
    assert not any(a["kind"] == "play_char" for a in eng.legal_main_actions(p))


def test_in_hand_early_play_and_stage_gives_events_color_permission():
    gs, eng, p, _ = empty_game()
    event = put(gs, p, p.hand, cards_db.Card(id="event", cat="Event", color="Y", level=1))
    char = put(gs, p, p.hand, cards_db.Card(id="early", level=2, color="R", blocks=[
        cards_db.Block("Cont", "InHand", ["If Compare ClimaxInWaitingRoom 2 OrLess", "{", "LoseLevel 1", "}"]),
    ]))
    support = put(gs, p, p.stage["leftback"], cards_db.Card(id="support", blocks=[
        cards_db.Block("Cont", "GiveHand", ["If IsEvent", "{", "GainSpecialEffect IgnoreColorRequirement", "}"]),
    ]))
    put(gs, p, p.clock, cards_db.Card(id="red", color="R"))
    p.level = 1
    assert {a["kind"] for a in eng.legal_main_actions(p)} == {"play_char", "play_event", "pass"}
    assert char.level() == 1 and event.bonus("ignore_color")
    gs.move(support, p.wr)
    for n in range(3):
        put(gs, p, p.wr, cards_db.Card(id=f"climax-{n}", cat="Climax"))
    assert eng.legal_main_actions(p) == [{"kind": "pass"}]


def test_search_location_shuffles_only_after_selected_card_leaves_deck():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card(id="source"))
    first = put(gs, p, p.deck, cards_db.Card(id="first"))
    second = put(gs, p, p.deck, cards_db.Card(id="second"))
    shuffles = []
    gs.replay_shuffle = lambda zone: shuffles.append(list(zone.cards))
    effect = eng.fx.run(["SearchLocationForTargets Deck 0 1 Any", "RevealTargets",
                         "MoveCard Hand", "ShuffleLocation Deck"], source, p)
    req = next(effect)
    assert shuffles == []
    try:
        effect.send([req["uids"].index(first.uid)])
    except StopIteration:
        pass
    assert p.hand.cards == [first] and shuffles == [[second]]
    search = eng.fx.run(["SearchDeck Any"], source, p)
    assert next(search)["uids"] == [second.uid]
    try:
        search.send([])
    except StopIteration:
        pass
    assert shuffles == [[second], [second]]


def test_hand_clock_optional_cost_moves_chosen_instance_only():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card(id="source"))
    assert eng.fx.cost_plan("HandClock Any", Ctx(source, p)).status is CostStatus.INSUFFICIENT
    first = put(gs, p, p.hand, cards_db.Card(id="same"))
    second = put(gs, p, p.hand, first.card)
    effect = eng.fx.run(["Repeat 2", "{", "PayCost HandClock Any", "{",
                         "GainPower 500", "}", "}"], source, p, targets=[source])
    assert next(effect)["t"] == "yesno"
    assert effect.send(False)["t"] == "yesno"
    assert not p.clock.size and p.hand.cards == [first, second]
    req = effect.send(True)
    assert req["meta"] == "Pay: HandClock" and req["uids"] == [first.uid, second.uid]
    try:
        effect.send([1])
    except StopIteration:
        pass
    else:
        raise AssertionError("unexpected additional payment")
    assert p.hand.cards == [first] and p.clock.cards == [second]
    assert source.power() == 500


def test_waiting_room_cost_rechecks_after_stock_payment():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card(id="source"))
    paid = put(gs, p, p.stock, cards_db.Card(id="paid", traits=("Music",)))
    other = put(gs, p, p.wr, cards_db.Card(id="other"))
    spec = "1 SendFromWaitingRoomToBottom 1 Clock HasTrait Music"
    ctx = Ctx(source, p)
    assert eng.fx.cost_plan(spec, ctx).status is CostStatus.INSUFFICIENT
    assert p.stock.top is paid
    old = put(gs, p, p.wr, cards_db.Card(id="old", traits=("Music",)))
    clock = put(gs, p, p.clock, cards_db.Card(id="clock"))
    payment = eng.fx._pay_effect_cost(spec, ctx, optional=True)
    assert next(payment)["t"] == "yesno"
    assert payment.send(True)["uids"] == [old.uid, paid.uid]
    assert not p.stock.size
    try:
        payment.send([1])
    except StopIteration as result:
        assert result.value is True
    else:
        raise AssertionError("unexpected additional payment prompt")
    assert p.clock.cards == [paid, clock]
    assert p.wr.cards == [other, old]


def test_choice_waiting_room_override_can_allow_an_event():
    gs, eng, p, opp = empty_game()
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    put(gs, p, p.deck, cards_db.Card(id="choice", cat="Climax", trigger="Choice"))
    put(gs, p, p.wr, cards_db.Card(id="event", name="Spell", cat="Event"))
    put(gs, p, p.stage["leftback"], cards_db.Card(id="support", blocks=[
        cards_db.Block("Cont", "GiveWaitingRoom", [
            "If NameEquals Spell", "{", "SelectableWithTriggerIcon Choice", "}",
        ]),
    ]))
    trigger = eng.trigger_check(p, None, opp)
    assert next(trigger)["ids"] == ["event"]
    target = p.wr.top
    assert trigger.send([0])["t"] == "yesno"
    assert not p.wr.size and gs.effect_zone.cards == [target]
    try:
        trigger.send(False)
    except StopIteration:
        pass
    assert [c.id for c in p.hand.cards] == ["event"]
    assert p.hand.top is target and not gs.effect_zone.size


def test_conditional_else_keeps_next_effects_reachable():
    gs, eng, p, _ = empty_game()
    first = put(gs, p, p.clock, cards_db.Card(id="first"))
    second = put(gs, p, p.clock, cards_db.Card(id="second"))
    body = ["If Compare MyLevel 2 OrMore", "{", "Heal 2", "}", "Else", "{", "Heal 1", "}",
            "TargetTop Clock 1", "MoveCard Hand"]
    assert list(eng.fx.run(body, None, p)) == []
    assert p.wr.cards == [second] and p.hand.cards == [first]


def test_recall_main_act_pays_another_character_and_is_once_per_turn():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], "STS/W140-001")
    miss = put(gs, p, p.stage["leftback"], "STS/W140-055")
    assert eng.supported_main_acts(p, source) == []
    partners = [put(gs, p, p.stage[slot], "STS/W140-024") for slot in ("left", "right")]
    put(gs, p, p.deck, cards_db.Card("reserve"))
    revealed = put(gs, p, p.deck, cards_db.Card("eligible"))
    main = eng.main_phase(p)
    request = next(main)
    action = next(action for action in request["acts"] if action.get("uid") == source.uid)
    assert action["ability"] == 2
    assert main.send(action)["uids"] == [card.uid for card in partners]
    remaining = main.send([1])
    assert p.memory.cards == [partners[1]] and source.zone is p.stage["mid"] and miss.on_stage
    assert p.hand.cards == [revealed] and source.temp_labels["Turn1"] == gs.turn_no
    assert not any(action.get("uid") == source.uid for action in remaining["acts"])
    main.close()
    gs.turn_no += 1
    assert eng.supported_main_act(p, source) is not None
    for label in ("marker-1", "marker-2"):
        card = put(gs, p, p.wr, cards_db.Card(label))
        gs.attach_marker(card, miss, face_up=True)
        if miss.marker_count == 1:
            assert eng.supported_main_act(p, source) is None  # 1 memory + 1 marker
    gs.move(partners[1], p.wr)
    assert eng.supported_main_act(p, source) is None  # 2 markers and no cards in memory


def test_milling_opponents_bottom_preserves_targets_and_zone_ownership():
    gs, eng, p, opp = empty_game()
    bottom = put(gs, opp, opp.deck, cards_db.Card(id="cx", cat="Climax"))
    survivor = put(gs, opp, opp.deck, cards_db.Card(id="top"))
    effect = eng.fx.run(["MillOpponentBottom 1", "NarrowTargets IsClimax", "SetXValue TargetCount"], None, p)
    try:
        next(effect)
        raise AssertionError("Milling should not prompt")
    except StopIteration as outcome:
        assert outcome.value.x == 1 and outcome.value.targets == [bottom]
    assert opp.deck.cards == [survivor] and opp.wr.cards == [bottom] and not p.wr.size


def test_xingta_event_mills_the_opponents_top_eight_before_revealing_own_card():
    gs, eng, p, opp = empty_game()
    event = put(gs, p, gs.effect_zone, "STS/W140-096")
    if not event.card.blocks:
        raise SkipTest("STS/W140-096 is absent from this card library")
    own_reserve = put(gs, p, p.deck, cards_db.Card(id="own_reserve"))
    own_reveal = put(gs, p, p.deck, cards_db.Card(id="own_reveal", traits=("魔王",)))
    opponent_deck = [put(gs, opp, opp.deck, cards_db.Card(id=f"opponent_{i}")) for i in range(10)]
    assert list(eng.fx.run(event.card.blocks[0].body, event, p)) == []
    assert opp.deck.cards == opponent_deck[:2] and opp.wr.cards == opponent_deck[2:][::-1]
    assert p.deck.cards == [own_reserve] and p.hand.cards == [own_reveal] and not p.wr.size
    assert conservation(gs) == {0: 3, 1: 10}


def test_mill_opponent_refreshes_the_opponent_when_the_last_card_leaves_deck():
    gs, eng, p, opp = empty_game()
    own = put(gs, p, p.deck, cards_db.Card(id="own"))
    waiting = put(gs, opp, opp.wr, cards_db.Card(id="waiting"))
    last = put(gs, opp, opp.deck, cards_db.Card(id="last"))
    assert list(eng.fx.run(["SetXValue 1", "MillOpponent X"], None, p)) == []
    assert p.deck.cards == [own] and not p.clock.size
    assert opp.deck.size == opp.clock.size == 1 and set(opp.deck.cards + opp.clock.cards) == {last, waiting}
    assert not opp.wr.size and conservation(gs) == {0: 1, 1: 2}


def test_brd_event_triggers_track_each_limit_and_refund_a_decline():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], "BRD/W139-011")
    for i in range(4):
        put(gs, p, p.deck, cards_db.Card(id=f"deck_{i}"))
    put(gs, p, p.hand, cards_db.Card(id="hand"))
    first = eng.fire("OnUseEvent", p, source=source)
    assert "抽1丢1" in next(first)["meta"]
    assert "指示物" in first.send(False)["meta"]
    assert next_after_answer(first, True) is None and source.marker_count == 1
    second = eng.fire("OnUseEvent", p, source=source)
    assert "抽1丢1" in next(second)["meta"]
    assert second.send(True)["t"] == "choose"
    assert next_after_answer(second, [0]) is None
    assert list(eng.fire("OnUseEvent", p, source=source)) == []
    gs.turn_no += 1
    third = eng.fire("OnUseEvent", p, source=source)
    assert "抽1丢1" in next(third)["meta"]
    assert "费用区" in third.send(False)["meta"]
    assert next_after_answer(third, True) is None and source.marker_count == 0 and p.stock.size == 1


def test_natsuka_granted_trigger_preserves_its_own_turn_limit():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], "STS/W140-004")
    if not source.card.blocks:
        raise SkipTest("STS/W140-004 is absent from this card library")
    parent = next(b for b in source.card.blocks if b.arg == "OnAttack")
    granted, = [b for blocks in parent.grants.values() for b in blocks]
    assert not parent.uses_per_turn and granted.uses_per_turn == 1
    source.timed_grants.append((granted, gs.turn_no))
    normal = put(gs, p, p.stock, cards_db.Card(id="normal"))
    climax = put(gs, p, p.stock, cards_db.Card(id="climax", cat="Climax"))
    assert list(eng.fire("OnThisTriggerCheck", p, source=source, other=normal)) == []
    declined = eng.fire("OnThisTriggerCheck", p, source=source, other=climax)
    assert next(declined)["t"] == "yesno"
    assert next_after_answer(declined, False) is None
    accepted = eng.fire("OnThisTriggerCheck", p, source=source, other=climax)
    assert next(accepted)["t"] == "yesno"
    assert accepted.send(True)["t"] == "multi"
    assert next_after_answer(accepted, [0]) is None
    assert list(eng.fire("OnThisTriggerCheck", p, source=source, other=climax)) == []


def next_after_answer(routine, answer):
    try:
        return routine.send(answer)
    except StopIteration:
        return None


def test_trigger_auto_can_recover_the_card_that_just_entered_stock():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card(id="attacker", blocks=[
        cards_db.Block("Auto", "OnThisTriggerCheck", ["TargetTop Stock 1", "MoveCard Hand"]),
    ]))
    prior = put(gs, p, p.stock, cards_db.Card(id="prior"))
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    revealed = put(gs, p, p.deck, cards_db.Card(id="revealed"))
    assert list(eng.trigger_check(p, attacker, opp)) == []
    assert p.hand.cards == [revealed] and p.stock.cards == [prior]


def test_mandatory_double_trigger_keeps_one_stock_and_counts_both_souls():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card(id="OSK/S107-035", soul=1))
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    second = put(gs, p, p.deck, cards_db.Card(id="second", trigger="Soul"))
    first = put(gs, p, p.deck, cards_db.Card(id="first", trigger="Soul"))
    for index in range(6):
        put(gs, opp, opp.deck, cards_db.Card(id=f"defender-{index}"))
    assert list(eng.perform_attack(p, "mid", attacker)) == []
    assert p.stock.cards == [first] and p.wr.cards == [second]
    assert opp.clock.size == 4
    assert attacker.soul() == 4  # two triggers and direct attack
    assert list(eng.end_phase(p)) == []
    assert attacker.soul() == 1


def test_character_macro_adds_an_active_power_effect():
    gs, eng, p, _ = empty_game()
    card = cards_db.Card(id="test-macro", power=2000, kws=("OnPlayGainPowerForEach(500, Trait)",))
    macros = {"OnPlayGainPowerForEach": (["POWER", "TRAITLIST"], [
        "Auto: OnPlay", "{", "SetXToNumberOfCharacters HasTrait TRAITLIST", "MultiplyXValue POWER",
        "TargetSelf", "GainPower X", "}",
    ])}
    cards_db.expand_card(card, macros)
    source = put(gs, p, p.stage["mid"], card)
    put(gs, p, p.stage["left"], cards_db.Card(id="partner", traits=("Trait",)))
    assert list(eng.fire("OnPlay", p, source=source)) == []
    assert source.power() == 2500


def test_waiting_room_climax_trigger_only_moves_its_own_source():
    gs, eng, p, _ = empty_game()
    effect = cards_db.Block("Auto", "OnClimaxPlay", ["MoveCard Memory"], granted=True)
    cont = cards_db.Block("Cont", "GiveSelfInWaitingRoom", ["GainEffect", "{", "}"])
    cont.grants[0] = [effect]
    support = put(gs, p, p.wr, cards_db.Card(id="waiting", blocks=[cont, effect]))
    climax = put(gs, p, p.climax, cards_db.Card(id="climax", cat="Climax"))
    assert list(eng.waiting_room_climax_triggers(p, climax)) == []
    assert p.memory.cards == [support] and p.climax.cards == [climax]


def test_granted_memory_burn_protection_only_prevents_opposing_auto_damage_in_battle():
    gs, eng, p, opp = empty_game()
    protection = cards_db.Block("Cont", "GiveSelf", [
        "If InBattle && Not Phase Encore", "{", "GainSpecialEffect ReceiveNoDamageFromAutoEffects", "}",
    ], granted=True)
    memory = cards_db.Block("Cont", "Memory", ["If NameEquals Guard", "{", "GainEffect", "{", "}", "}"])
    memory.grants[2] = [protection]
    put(gs, p, p.memory, cards_db.Card(id="memory", blocks=[memory, protection]))
    defender = put(gs, p, p.stage["mid"], cards_db.Card(id="defender", name="Guard"))
    dealer = put(gs, opp, opp.stage["mid"], cards_db.Card(id="dealer", blocks=[
        cards_db.Block("Auto", "OnAttack", ["Burn 1"]),
    ]))
    for i in range(4):
        put(gs, p, p.deck, cards_db.Card(id=f"stock-{i}"))
    gs.phase = "Attack"
    eng.attacking, eng.battle_defender = dealer, defender
    assert list(eng.fire("OnAttack", opp, source=dealer)) == []
    assert p.clock.size == 0
    assert list(eng.take_damage(p, 1, dealer)) == []
    assert p.clock.size == 1
    eng.attacking, eng.battle_defender = None, None
    assert list(eng.fire("OnAttack", opp, source=dealer)) == []
    assert p.clock.size == 2


def test_stage_grant_adds_wind_to_bar_without_adding_a_soul():
    gs, eng, p, opp = empty_game()
    wind = cards_db.Block("Cont", "GiveAllYourCards", [
        "If IsClimax && HasTrigger Bar", "{", "GainTriggerIcon LoneWind", "}",
    ], granted=True)
    give = cards_db.Block("Cont", "GiveSelf", ["GainEffect", "{", "}"])
    give.grants[0] = [wind]
    put(gs, p, p.stage["mid"], cards_db.Card(id="support", blocks=[give, wind]))
    put(gs, p, p.deck, cards_db.Card(id="reserve"))
    climax = put(gs, p, p.deck, cards_db.Card(id="bar", cat="Climax", trigger="Bar"))
    target = put(gs, opp, opp.stage["mid"], cards_db.Card(id="target"))
    trigger = eng.trigger_check(p, None, opp)
    assert next(trigger)["t"] == "yesno"
    assert trigger.send(False)["ids"] == ["target"]
    try:
        trigger.send([0])
        raise AssertionError("No further trigger choice was expected")
    except StopIteration as result:
        assert result.value == 0
    assert p.hand.cards == [climax] and opp.hand.cards == [target]


def test_effect_placement_triggers_on_play_only_for_a_character_from_hand():
    for zone_name in ("hand", "wr"):
        gs, eng, p, _ = empty_game()
        character = cards_db.Card(id="arrival", name="Arrival", blocks=[
            cards_db.Block("Auto", "OnPlay", ["GainPower 1000"]),
        ])
        arrival = put(gs, p, p.zones[zone_name], character)
        effect = eng.fx.run(["PlaceOnStage False True False False"], None, p, targets=[arrival])
        assert next(effect)["t"] == "slot_place"
        try:
            effect.send("mid")
        except StopIteration:
            pass
        assert arrival is p.stage["mid"].top
        assert arrival.power() == (1000 if zone_name == "hand" else 0)
        assert (arrival.card.name in p.played_names) == (zone_name == "hand")


def test_other_frontal_attacked_effect_can_return_the_defender_before_damage():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card(id="attacker", soul=1))
    defender = put(gs, opp, opp.stage["mid"], cards_db.Card(id="defender", power=9999))
    put(gs, opp, opp.stage["leftback"], cards_db.Card(id="support", blocks=[
        cards_db.Block("Auto", "OnOtherFrontalAttacked", ["TargetLocation InBattle", "MoveCard Hand"]),
    ]))
    for index in range(3):
        put(gs, p, p.deck, cards_db.Card(id=f"attack-deck-{index}"))
        put(gs, opp, opp.deck, cards_db.Card(id=f"defend-deck-{index}"))
    attack = eng.perform_attack(p, "mid", attacker)
    assert next(attack)["t"] == "attack_mode"
    try:
        attack.send("frontal")
    except StopIteration:
        pass
    assert opp.hand.cards == [defender] and opp.clock.size == 1
    assert attacker.on_stage and attacker.pos != Pos.REVERSE


def test_counter_event_requires_its_stage_condition_and_obeys_event_lock():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card(id="attacker", power=3000))
    facing = put(gs, opp, opp.stage["mid"], cards_db.Card(id="defender", power=2000, traits=("RPG",)))
    event = put(gs, opp, opp.hand, cards_db.Card(id="event", cat="Event", level=1, color="Y", event_counter=True,
        play_requirement="StageContains 2 HasTrait RPG", blocks=[cards_db.Block("Effect", "", ["MoveCard Memory"])]))
    put(gs, opp, opp.clock, cards_db.Card(id="yellow", color="Y"))
    opp.level = 1
    assert list(eng.counter_step(opp, attacker, facing)) == []
    assert not eng.can_play(opp, event)
    put(gs, opp, opp.stage["left"], cards_db.Card(id="second", traits=("RPG",)))
    backup = put(gs, opp, opp.hand, cards_db.Card(id="backup", level=1, backup_power=1000))
    attacker.static_bonus["no_events"] = 1
    locked = eng.counter_step(opp, attacker, facing)
    assert next(locked)["uids"] == [backup.uid]
    locked.close()
    attacker.static_bonus.clear()
    counter = eng.counter_step(opp, attacker, facing)
    assert next(counter)["uids"] == [event.uid, backup.uid]
    try:
        counter.send([0])
    except StopIteration:
        pass
    assert p.memory.cards == [] and opp.memory.cards == [event]
    assert facing.power() == 2000 and backup.zone is opp.hand


def test_departed_defender_keeps_event_counter_but_not_backup_target():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card(id="attacker", power=3000))
    gone = put(gs, opp, opp.wr, cards_db.Card(id="gone", power=2000))
    backup = put(gs, opp, opp.hand, cards_db.Card(id="backup", backup_power=1000))
    attacker.static_bonus["no_backup"] = 1
    assert list(eng.counter_step(opp, attacker, gone)) == []
    event = put(gs, opp, opp.hand, cards_db.Card(id="event", cat="Event", event_counter=True,
        blocks=[cards_db.Block("Effect", "", ["MoveCard Memory"])]))
    for target in (gone, None):
        counter = eng.counter_step(opp, attacker, target)
        assert next(counter)["uids"] == [event.uid]
        counter.close()
    counter = eng.counter_step(opp, attacker, gone)
    next(counter)
    try:
        counter.send([0])
    except StopIteration:
        pass
    assert event.zone is opp.memory and backup.zone is opp.hand and gone.zone is opp.wr
    assert gs.battle_opponent is None
    attacker.static_bonus.clear()
    window = eng.counter_step(opp, attacker, gone)
    assert next(window)["uids"] == [backup.uid]
    assert list(window) == [] and backup.zone is opp.hand


def test_backup_without_facing_still_pays_and_resolves_independent_auto():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("attacker"))
    departed = put(gs, opp, opp.wr, "STS/W140-024")
    # The separate AUTO still needs a live ally with the required trait.
    ally = put(gs, opp, opp.stage["leftback"], "STS/W140-024")
    backup = put(gs, opp, opp.hand, "STS/W140-011")
    opp.level = 1
    assert list(eng.counter_step(opp, attacker, None)) == []
    stock = put(gs, opp, opp.stock, cards_db.Card("payment"))
    for i in range(5):
        put(gs, opp, opp.deck, cards_db.Card(str(i)))
    window = eng.counter_step(opp, attacker, departed)
    menu = next(window)
    assert menu["uids"] == [backup.uid] and menu["power_needed"] == 0
    assert window.send([0])["t"] == "yesno"
    try:
        window.send(True)
    except StopIteration:
        pass
    assert opp.wr.cards[:3] == [departed, stock, backup] and opp.deck.size == 2
    assert not departed.counter_power and not ally.counter_power and gs.battle_opponent is None


def test_backup_without_facing_or_trait_ally_does_not_mill():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("attacker"))
    stock = put(gs, opp, opp.stock, cards_db.Card("payment"))
    backup = put(gs, opp, opp.hand, "STS/W140-011")
    opp.level = 1
    window = eng.counter_step(opp, attacker, None)
    assert next(window)["uids"] == [backup.uid]
    try:
        window.send([0])
    except StopIteration:
        pass
    else:
        raise AssertionError("no trait ally, mill prompt is illegal")
    assert opp.wr.cards == [stock, backup] and gs.battle_opponent is None


def test_stock_return_event_stocks_back_the_original_amount():
    gs, eng, p, opp = empty_game()
    source = put(gs, p, gs.effect_zone, cards_db.Card(id="event", cat="Event"))
    for i in range(3):
        put(gs, opp, opp.stock, cards_db.Card(id=f"stock-{i}"))
    for i in range(4):
        put(gs, opp, opp.deck, cards_db.Card(id=f"deck-{i}"))
    before = conservation(gs)
    body = ["SetXValue CardsInOpponentsStock", "TargetLocation OpponentStock", "MoveCard OpponentDeck",
            "ShuffleLocation OpponentDeck", "TargetTop OpponentDeck X", "MoveCard OpponentStock"]
    assert list(eng.fx.run(body, source, p)) == []
    assert opp.stock.size == 3 and opp.deck.size == 4 and conservation(gs) == before


def test_memory_trim_lets_each_owner_keep_four_cards():
    gs, eng, p, opp = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card(id="trim"))
    for owner in (p, opp):
        for i in range(5):
            put(gs, owner, owner.memory, cards_db.Card(id=f"memory-{owner.idx}-{i}"))
    body = ["SearchLocationForTargets Memory 4 4 Any", "ReverseTargets Memory", "MoveCard WaitingRoom",
            "OpponentSearchLocationForTargets Memory 4 4 Any", "ReverseTargets OpponentMemory",
            "MoveCard OpponentWaitingRoom"]
    before = conservation(gs)
    effect = eng.fx.run(body, source, p, targets=[source])
    request = next(effect)
    for i in range(8):
        assert request["p"] == (1 if i < 4 else 2)
        assert not request["opt"]
        try:
            request = effect.send([0])
        except StopIteration:
            assert i == 7
            break
    assert p.stage["mid"].top is source
    assert [c.id for c in p.wr.cards] == ["memory-0-4"]
    assert [c.id for c in opp.wr.cards] == ["memory-1-4"]
    assert p.memory.size == opp.memory.size == 4 and conservation(gs) == before


def test_move_to_mismatched_waiting_room_resolves_to_card_owner():
    gs, _, p, opp = empty_game()
    card = put(gs, p, p.hand, cards_db.Card(id="card"))
    actual = gs.move(card, opp.wr)
    assert actual is p.wr and p.wr.cards == [card] and not opp.wr.size


def test_last_card_cancel_refreshes_before_cards_enter_waiting_room():
    gs, eng, _, p = empty_game()
    climax = put(gs, p, p.deck, "RZ/S55-E096")
    old_waiting = [put(gs, p, p.wr, "RZ/S55-E061") for _ in range(2)]
    assert list(eng.take_damage(p, 1, None)) == []
    assert p.wr.cards == [climax]
    assert p.clock.size == 1 and p.deck.size == 1
    assert {card.uid for card in p.clock.cards + p.deck.cards} == {c.uid for c in old_waiting}
    assert not gs.damage_zone.size and not gs.game_over


def test_last_card_cancel_with_empty_waiting_room_does_not_deck_out():
    gs, eng, _, p = empty_game()
    climax = put(gs, p, p.deck, "RZ/S55-E096")
    assert list(eng.take_damage(p, 1, None)) == []
    assert p.wr.cards == [climax] and not p.clock.size and not gs.game_over


def test_last_book_refreshes_before_optional_draw():
    gs, eng, p, opp = empty_game()
    book = put(gs, p, p.deck, "RZ/S55-E096")
    for _ in range(2):
        put(gs, p, p.wr, "RZ/S55-E061")
    trigger = eng.trigger_check(p, None, opp)
    request = next(trigger)
    assert request["t"] == "yesno"
    assert p.clock.size == 1 and p.deck.size == 1
    assert gs.trigger_zone.cards == [book]
    try:
        trigger.send(False)
    except StopIteration:
        pass
    assert p.stock.cards == [book] and not p.hand.size


def test_last_draw_applies_refresh_penalty_before_returning():
    gs, eng, p, _ = empty_game()
    drawn = put(gs, p, p.deck, "RZ/S55-E061")
    old_waiting = [put(gs, p, p.wr, "RZ/SE35-E02") for _ in range(2)]
    assert list(eng.draw(p)) == []
    assert p.hand.cards == [drawn]
    assert {card.uid for card in p.clock.cards + p.deck.cards} == {c.uid for c in old_waiting}


def test_stage_payment_finishes_body_before_leave_auto_and_encore():
    for accept in (True, False):
        gs, eng, p, _ = empty_game()
        source = put(gs, p, p.stage["mid"], cards_db.Card(id="src"))
        victim = put(gs, p, p.stage["left"], cards_db.Card(id="victim", blocks=[
            cards_db.Block("Auto", "OnSentFromStageToWaitingRoom", ["Question left?"])]))
        for _ in range(3):
            put(gs, p, p.stock, cards_db.Card(id="pay"))
        put(gs, p, p.deck, cards_db.Card(id="reserve"))
        drawn = put(gs, p, p.deck, cards_db.Card(id="draw"))
        action = eng.fx.run(["PayCost Send 1 WaitingRoom Other", "{", "DrawCard 1", "}"], source, p)
        assert next(action)["t"] == "yesno"
        assert action.send(True)["meta"] == "left?"
        assert victim.zone is p.wr and p.hand.top is drawn
        ask = action.send(False)
        assert ask["t"] == "encore" and ask["uids"] == [victim.uid]
        try:
            action.send(accept)
        except StopIteration:
            pass
        else:
            raise AssertionError("unexpected second prompt")
        if accept:
            assert victim.zone is p.stage["left"] and victim.pos == Pos.REST and p.stock.size == 0
        else:
            assert victim.zone is p.wr and p.stock.size == 3


def test_resonate_reserves_first_named_instance_and_splits_revealed_cards():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], "OSK/S133-082")
    named = put(gs, p, p.hand, "OSK/S133-095")
    assert not list(eng.fire("OnReverseOpponent", p, source=source))
    duplicate = put(gs, p, p.hand, "OSK/S133-095")
    other = put(gs, p, p.hand, cards_db.Card("other"))
    targets = [put(gs, p, p.wr, cards_db.Card(str(i), traits=("芸能界",))) for i in range(2)]
    effect = eng.fire("OnReverseOpponent", p, source=source)
    assert next(effect)["t"] == "yesno"
    assert effect.send(True)["uids"] == [duplicate.uid, other.uid]
    req = effect.send([1])
    assert p.hand.cards == [duplicate, named] and other.zone is p.wr
    assert req["amt"] == 2 and req["opt"] and req["uids"] == [c.uid for c in targets]
    assert effect.send([1, 0])["uids"] == [c.uid for c in reversed(targets)]
    assert all(c.zone is gs.effect_zone for c in targets)
    try:
        effect.send([0])
    except StopIteration:
        pass
    assert p.hand.top is targets[1] and p.stock.top is targets[0] and not gs.effect_zone.size


def test_act_cost_departures_follow_body_and_preserve_payment_order():
    gs, eng, p, _ = empty_game()
    ability = cards_db.Block("Act", "Send 1 WaitingRoom Other &&& SendSelf WaitingRoom", ["Question body"])
    def leaving(name):
        return cards_db.Block("Auto", "OnSentFromStageToWaitingRoom", ["Question " + name])
    source = put(gs, p, p.stage["mid"], cards_db.Card("src", blocks=[ability, leaving("self")]))
    victim = put(gs, p, p.stage["left"], cards_db.Card("other", blocks=[leaving("other")]))
    eng.main_act_blocks = lambda card: [(0, ability)] if card is source.card else []
    main = eng.main_phase(p)
    act = next(a for a in next(main)["acts"] if a.get("uid") == source.uid)
    assert main.send(act)["meta"] == "body"
    assert victim.zone is source.zone is p.wr
    assert main.send(False)["meta"] == "other"
    assert main.send(False)["meta"] == "self"
    main.close()


def test_nested_question_does_not_change_the_selected_branch():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], "STS/W140-003")
    put(gs, p, p.deck, cards_db.Card("reserve"))
    drawn = put(gs, p, p.deck, cards_db.Card("drawn"))
    clock = put(gs, p, p.clock, cards_db.Card("clock"))
    play = eng.fire("OnPlay", p, source=source)
    assert next(play)["t"] == "multi"
    assert play.send([0])["t"] == "yesno"
    assert play.send(True)["uids"] == [drawn.uid]
    try:
        play.send([])
    except StopIteration:
        pass
    else:
        raise AssertionError("unexpected second option after draw")
    assert clock.zone is p.clock and drawn.zone is p.hand


def test_directed_climax_color_and_backup_affordability():
    gs, eng, p, opp = empty_game()
    climax = put(gs, p, p.hand, "STS/W140-031")
    assert not list(eng.climax_phase(p))
    put(gs, p, p.clock, cards_db.Card("color", color=climax.card.color))
    action = eng.climax_phase(p)
    assert next(action)["uids"] == [climax.uid]
    try:
        action.send([0])
    except StopIteration:
        pass
    assert climax.zone is p.climax
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("atk"))
    facing = put(gs, opp, opp.stage["mid"], cards_db.Card("def"))
    backup = put(gs, opp, opp.hand, "OSK/S133-035")
    opp.level = 3
    assert not list(eng.counter_step(opp, attacker, facing))
    paid = put(gs, opp, opp.stock, cards_db.Card("stock"))
    counter = eng.counter_step(opp, attacker, facing)
    assert next(counter)["uids"] == [backup.uid]
    try:
        counter.send([])
    except StopIteration:
        pass
    assert paid.zone is opp.stock and backup.zone is opp.hand


def test_granted_backstage_move_is_bound_to_recipient():
    gs, eng, p, opp = empty_game()
    grantor = put(gs, p, p.stage["right"], "SFN/S136-078")
    recipient = put(gs, p, p.stage["mid"], "SFN/S108-T13r")
    other = put(gs, p, p.stage["left"], "SFN/S136-006")
    play = eng.fire("OnPlay", p, source=grantor)
    req = next(play)
    req = play.send([req["uids"].index(recipient.uid)])
    try:
        play.send([req["uids"].index(recipient.uid)])
    except StopIteration:
        pass
    assert not list(eng.fire("OnReverseOpponent", p, source=grantor))
    move = eng.fire("OnReverseOpponent", p, source=recipient)
    choose = next(move)
    assert set(choose["uids"]) == {other.uid, grantor.uid}
    slot = move.send([choose["uids"].index(other.uid)])
    assert set(slot["slots"]) == {"leftback", "rightback"}
    try:
        move.send("rightback")
    except StopIteration:
        pass
    assert other.zone is p.stage["rightback"] and other.pos == Pos.REST


def test_clock_refreshes_both_instances_and_retains_non_v6_choice():
    gs, eng, p, _ = empty_game()
    p.level = 3
    for _ in range(5):
        put(gs, p, p.clock, cards_db.Card(id="clock"))
    for _ in range(4):
        put(gs, p, p.deck, cards_db.Card(id="deck"))
    twins = [put(gs, p, p.hand, "OSK/S133-063") for _ in range(2)]
    assert next(eng.clock_phase(p))["uids"] == [card.uid for card in twins]
    assert [card.level() for card in twins] == [2, 2]


def test_both_players_handle_reversed_characters_during_encore():
    gs, eng, p, opp = empty_game()
    for _ in range(2):
        put(gs, p, p.deck, "RZ/S55-E061")
    own = put(gs, p, p.stage["mid"], "RZ/S55-E061")
    defending = put(gs, opp, opp.stage["mid"], "RZ/S55-E061")
    defending.pos = Pos.REVERSE
    for _ in range(3):
        put(gs, opp, opp.stock, "RZ/SE35-E02")
    turn = eng.play_turn(p)
    assert next(turn)["t"] == "clock"
    assert turn.send([])["t"] == "main_action"
    own.pos = Pos.REVERSE
    request = turn.send({"kind": "pass"})
    assert request["t"] == "encore" and request["p"] == opp.idx + 1
    assert own in p.wr.cards and defending in opp.wr.cards
    try:
        turn.send(True)
    except StopIteration:
        pass
    assert opp.stage["mid"].top is defending and defending.pos == Pos.REST
    assert not opp.stock.size and opp.wr.size == 3


def test_puck_cannot_stand_without_another_emilia_or_puck():
    gs, eng, p, _ = empty_game()
    puck = put(gs, p, p.stage["mid"], "RZ/SE35-E08")
    puck.pos = Pos.REST
    eng.stand_phase(p)
    assert puck.pos == Pos.REST
    put(gs, p, p.stage["leftback"], "RZ/S55-E061")
    eng.stand_phase(p)
    assert puck.pos == Pos.STAND


def test_attack_grant_already_pending_precedes_new_encore():
    gs, eng, p, _ = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card("src", blocks=[
        cards_db.Block("Auto", "OnAttack", ["PayCost Send 1 WaitingRoom Other", "{", "Question paid", "}"])]))
    victim = put(gs, p, p.stage["left"], cards_db.Card("grantor"))
    for i in range(3):
        put(gs, p, p.stock, cards_db.Card(str(i)))
    eng.recompute_static()
    source.static_grants.append(cards_db.Block("Auto", "OnAttack", ["Question granted"], granted=True))
    action = eng.fire("OnAttack", p, source=source)
    assert next(action)["t"] == "yesno"
    assert action.send(True)["meta"] == "paid"
    assert action.send(False)["meta"] == "granted" and victim.zone is p.wr
    prompt = action.send(False)
    assert prompt["t"] == "encore" and prompt["uids"] == [victim.uid]
    assert list(action) == [] and p.stock.size == 3


def test_sts_block_backup_decline_before_encore_and_payment():
    for accept in (False, True):
        gs, eng, p, opp = empty_game()
        attacker = put(gs, p, p.stage["mid"], cards_db.Card("attacker"))
        facing = put(gs, opp, opp.stage["mid"], "STS/W140-024")
        backup = put(gs, opp, opp.hand, "STS/W140-011")
        opp.level = 1
        assert list(eng.counter_step(opp, attacker, facing)) == []
        stock = put(gs, opp, opp.stock, cards_db.Card("payment"))
        for i in range(5):
            put(gs, opp, opp.deck, cards_db.Card(str(i)))
        window = eng.counter_step(opp, attacker, facing)
        assert next(window)["uids"] == [backup.uid]
        if accept:
            assert window.send([0])["t"] == "yesno"
            try:
                window.send(True)
            except StopIteration:
                pass
            assert opp.wr.cards[:2] == [stock, backup] and opp.deck.size == 2
            assert facing.counter_power == 2000
        else:
            assert list(window) == []
            assert stock.zone is opp.stock and backup.zone is opp.hand and facing.counter_power == 0


def test_puck_backup_targets_the_defender_and_expires_this_turn():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("attacker", power=5500))
    facing = put(gs, opp, opp.stage["mid"], cards_db.Card("defender", name="エミリア", power=4000))
    backup = put(gs, opp, opp.hand, "RZ/SE35-E20")
    opp.level = 1
    for _ in range(2):
        put(gs, p, p.deck, "RZ/S55-E061")
    attack = eng.perform_attack(p, "mid", attacker)
    assert next(attack)["t"] == "attack_mode"
    request = attack.send("frontal")
    assert request["t"] == "counter" and request["p"] == opp.idx + 1
    assert request["uids"] == [backup.uid]
    try:
        attack.send([0])
    except StopIteration:
        pass
    assert backup in opp.wr.cards and facing.power() == 6000 and attacker.power() == 5500
    assert attacker.pos == Pos.REVERSE and facing.pos != Pos.REVERSE
    assert list(eng.end_phase(p)) == []
    assert facing.power() == 4000


def test_emilia_backup_can_remove_the_attacker_before_damage():
    gs, eng, p, opp = empty_game()
    p.level, opp.level = 1, 2
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("early", level=3, power=7000, soul=2))
    normal = put(gs, p, p.stage["left"], cards_db.Card("normal", level=1))
    facing = put(gs, opp, opp.stage["mid"], cards_db.Card("defender", power=4000))
    stage_cost = put(gs, opp, opp.stage["leftback"], "RZ/S55-E061")
    backup = put(gs, opp, opp.hand, "RZ/S46-E078")
    discard = put(gs, opp, opp.hand, "RZ/S55-E062")
    for _ in range(2):
        put(gs, p, p.deck, "RZ/S55-E061")
        put(gs, opp, opp.stock, "RZ/SE35-E02")
    attack = eng.perform_attack(p, "mid", attacker)
    assert next(attack)["t"] == "attack_mode"
    assert attack.send("frontal")["uids"] == [backup.uid]
    assert attack.send([0])["t"] == "yesno"
    stage_choice = attack.send(True)
    assert discard in opp.wr.cards
    assert stage_choice["uids"] == [facing.uid, stage_cost.uid]
    try:
        attack.send([1])
    except StopIteration:
        pass
    assert p.deck.bottom is attacker and normal.on_stage and not opp.clock.size
    assert facing.power() == 6500 and not opp.stock.size
    assert all(card in opp.wr.cards for card in (backup, discard, stage_cost))


def test_emilia_memory_effect_requires_support_and_only_moves_the_battle_opponent():
    gs, eng, p, opp = empty_game()
    emilia = put(gs, p, p.stage["mid"], "RZ/S46-E061")
    facing = put(gs, opp, opp.stage["mid"], "RZ/S55-E061")
    bystander = put(gs, opp, opp.stage["left"], "RZ/SE35-E02")
    facing.pos = Pos.REVERSE
    for slot in ("left", "right"):
        put(gs, p, p.stage[slot], "RZ/S55-E061")
    eng.recompute_static()
    assert list(eng.fire("OnReverseOpponent", p, [facing], emilia)) == []
    support = put(gs, p, p.stage["leftback"], "RZ/S55-E061")
    eng.recompute_static()
    effect = eng.fire("OnReverseOpponent", p, [facing], emilia)
    assert next(effect)["t"] == "yesno"
    try:
        effect.send(True)
    except StopIteration:
        pass
    assert opp.memory.cards == [facing] and bystander.on_stage
    gs.move(support, p.wr)
    eng.recompute_static()
    assert list(eng.fire("OnReverseOpponent", p, [bystander], emilia)) == []


def test_emilia_revives_puck_once_on_hand_play_turn_and_can_place_in_backstage():
    gs, eng, p, opp = empty_game()
    gs.turn_no = 3
    emilia = put(gs, p, p.hand, "RZ/S46-E061")
    gs.move(emilia, p.stage["mid"])
    put(gs, p, p.stage["right"], "RZ/S55-E061")
    occupied = put(gs, p, p.stage["leftback"], "RZ/S55-E061")
    discard = put(gs, p, p.hand, "RZ/S55-E062")
    puck = put(gs, p, p.wr, "RZ/S46-E075")
    for _ in range(2):
        put(gs, p, p.stock, "RZ/SE35-E02")
    opponent = put(gs, opp, opp.stage["mid"], "RZ/S55-E061")
    effect = eng.fire("OnReverseOpponent", p, [opponent], emilia)
    assert next(effect)["t"] == "yesno"
    cost_choice = effect.send(True)
    assert cost_choice["t"] == "choose"
    request = effect.send([0])
    assert request["t"] == "slot_place" and "leftback" in request["slots"]
    try:
        effect.send("leftback")
    except StopIteration:
        pass
    assert p.stage["leftback"].cards == [puck] and puck.pos == Pos.STAND
    assert occupied in p.wr.cards and discard in p.wr.cards and not p.stock.size
    for _ in range(2):
        put(gs, p, p.stock, "RZ/SE35-E02")
    put(gs, p, p.hand, "RZ/S55-E062")
    assert list(eng.fire("OnReverseOpponent", p, [opponent], emilia)) == []
    gs.turn_no += 2
    assert list(eng.fire("OnReverseOpponent", p, [opponent], emilia)) == []


def test_sliding_emilia_revives_the_departed_character_rested_in_its_original_slot():
    gs, eng, p, _ = empty_game()
    earlier = put(gs, p, p.wr, "RZ/S55-E067")
    departed = put(gs, p, p.stage["right"], "RZ/S55-E061")
    rescuer = put(gs, p, p.stage["leftback"], "RZ/SE35-E07")
    departed.pos = Pos.REVERSE
    encore = eng.encore_phase(p)
    assert next(encore)["t"] == "yesno"
    assert gs.zone_of(departed) is p.wr and departed.previous_stage_slot == "right"
    try:
        encore.send(True)
    except StopIteration:
        pass
    assert p.stage["right"].cards == [departed] and departed.pos == Pos.REST
    assert p.wr.cards == [earlier, rescuer]
    assert gs.zone_of(departed) is p.stage["right"]


def test_sliding_emilia_in_front_row_cannot_revive():
    gs, eng, p, _ = empty_game()
    rescuer = put(gs, p, p.stage["mid"], "RZ/SE35-E07")
    departed = put(gs, p, p.stage["right"], "RZ/S55-E061")
    departed.pos = Pos.REVERSE
    assert list(eng.encore_phase(p)) == []
    assert rescuer.on_stage and p.wr.cards == [departed]


def test_revival_after_overplay_does_not_stack_cards_in_the_original_slot():
    gs, eng, p, _ = empty_game()
    rescuer = put(gs, p, p.stage["leftback"], "RZ/SE35-E07")
    original = put(gs, p, p.stage["right"], "RZ/S55-E061")
    replacement = put(gs, p, p.hand, cards_db.Card("replacement"))
    main = eng.main_phase(p)
    action = next(a for a in next(main)["acts"] if a.get("slot") == "right")
    assert main.send(action)["t"] == "yesno"
    assert replacement.on_stage and original in p.wr.cards
    assert main.send(True)["acts"] == [{"kind": "pass"}]
    assert p.stage["right"].cards == [original] and original.pos == Pos.REST
    assert p.wr.cards == [rescuer, replacement]
    main.close()


def test_continuous_support_excludes_source_and_filters_each_target():
    gs, eng, p, _ = empty_game()
    support = put(gs, p, p.stage["left"], "RZ/S55-E061")
    ally = put(gs, p, p.stage["mid"], cards_db.Card("ally", power=1500, traits=("魔法",)))
    unrelated = put(gs, p, p.stage["right"], cards_db.Card("unrelated", power=1500))
    eng.recompute_static()
    eng.recompute_static()
    assert support.power() == support.card.power
    assert ally.power() == 2000 and unrelated.power() == 1500
    gs.move(support, p.wr)
    eng.recompute_static()
    assert ally.power() == 1500 and unrelated.power() == 1500


def test_emilia_book_combo_grants_soul_reduction_only_for_the_next_opponent_turn():
    gs, eng, p, opp = empty_game()
    gs.turn_no = 5
    emilia = put(gs, p, p.stage["mid"], "RZ/S55-E059")
    for slot in ("left", "right", "leftback", "rightback"):
        put(gs, p, p.stage[slot], cards_db.Card("support", traits=("魔法",)))
    enemies = [put(gs, opp, opp.stage[slot], cards_db.Card(slot, soul=2))
               for slot in ("left", "mid", "right")]
    assert list(eng.fire("OnAttack", p, source=emilia)) == []
    assert not emilia.timed_grants and emilia.power() == 9500
    put(gs, p, p.climax, "RZ/S55-E096")
    assert list(eng.fire("OnAttack", p, source=emilia)) == []
    assert len(emilia.timed_grants) == 1
    assert list(eng.end_phase(p)) == []
    assert emilia.power() == 10500
    gs.turn, gs.turn_no = opp.idx, 6
    phase = eng.attack_phase(opp)
    request = next(phase)
    assert request["t"] == "choose" and request["p"] == p.idx + 1
    assert phase.send([0])["t"] == "choose"
    assert phase.send([0])["t"] == "attack_choice"
    assert [c.soul() for c in enemies] == [1, 1, 2]
    try:
        phase.send([])
    except StopIteration:
        pass
    assert list(eng.end_phase(opp)) == []
    assert emilia.power() == 9500 and not emilia.timed_grants
    assert [c.soul() for c in enemies] == [2, 2, 2]


def test_effect_reverse_fires_other_allies_once_only_for_opposing_target():
    gs, eng, p, opp = empty_game()
    source = put(gs, p, p.stage["mid"], cards_db.Card("source", blocks=[
        cards_db.Block("Auto", "OnReverseOpponent", ["TargetSelf", "GainPower 500"]),
        cards_db.Block("Auto", "OnOtherOpponentReversed", ["TargetSelf", "GainPower 1000"]),
    ], power=1000))
    ally = put(gs, p, p.stage["left"], cards_db.Card("ally", blocks=[
        cards_db.Block("Auto", "OnOtherOpponentReversed", ["TargetSelf", "GainPower 500"]),
    ], power=1000))
    enemy = put(gs, opp, opp.stage["mid"], cards_db.Card("enemy"))
    for target in (enemy, enemy, ally):
        assert list(eng.fx.run(["Reverse"], source, p, targets=[target])) == []
    assert enemy.pos == ally.pos == Pos.REVERSE
    assert source.power() == ally.power() == 1500


def test_defender_can_reverse_the_attacker_and_trigger_its_own_ability():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("attacker", power=1000))
    defender_card = cards_db.Card("defender", power=3500, blocks=[
        cards_db.Block("Auto", "OnReverseOpponent", ["TargetSelf", "GainPower 500"]),
    ])
    defender = put(gs, opp, opp.stage["mid"], defender_card)
    for _ in range(2):
        put(gs, p, p.deck, "RZ/S55-E061")
    attack = eng.perform_attack(p, "mid", attacker)
    assert next(attack)["t"] == "attack_mode"
    try:
        attack.send("frontal")
    except StopIteration:
        pass
    assert attacker.pos == Pos.REVERSE and defender.power() == 4000


def test_already_reversed_defender_does_not_trigger_a_second_reverse():
    gs, eng, p, opp = empty_game()
    attacker_card = cards_db.Card("attacker", power=4000, blocks=[
        cards_db.Block("Auto", "OnReverseOpponent", ["TargetSelf", "GainPower 500"]),
    ])
    attacker = put(gs, p, p.stage["mid"], attacker_card)
    defender = put(gs, opp, opp.stage["mid"], cards_db.Card("defender", power=1000))
    defender.pos = Pos.REVERSE
    for _ in range(2):
        put(gs, p, p.deck, "RZ/S55-E061")
    attack = eng.perform_attack(p, "mid", attacker)
    assert next(attack)["t"] == "attack_mode"
    try:
        attack.send("frontal")
    except StopIteration:
        pass
    assert attacker.power() == 4000 and defender.pos == Pos.REVERSE


def test_terminal_refresh_plain_trigger_vs_deck_out():
    for wr_size in (2, 0):
        gs, eng, p, other = empty_game()
        p.level = 3
        for zone, count in ((p.level_zone, 3), (p.clock, 6), (p.wr, wr_size)):
            for _ in range(count):
                put(gs, p, zone, cards_db.Card(id="filler"))
        tc = put(gs, p, p.deck, cards_db.Card(id="last", trigger="Soul"))
        assert list(eng.trigger_check(p, None, other)) == []
        assert gs.game_over and gs.winner == other.idx
        if wr_size:
            assert p.level == 4 and p.stock.top is tc and p.clock.size == 0
        else:
            assert p.level == 3 and p.stock.size == 0 and tc.zone is gs.trigger_zone


def test_refresh_penalty():
    gs, eng = new_game()
    p = gs.players[0]
    # move deck to wr, leave 1 card in deck
    while p.deck.size > 1:
        gs.move(p.deck.top, p.wr)
    wr_before = p.wr.size
    clock_before = p.clock.size
    list(eng.refresh(p))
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
    assert p.level_zone.size == 1
    assert p.clock.size == 0
    assert p.wr.size == 6


def test_experience_and_give_self_in_level():
    gs, eng, p, _ = empty_game()
    boost = cards_db.Card("lv_boost", name="Boost", level=1, blocks=[
        cards_db.Block("Cont", "GiveSelfInLevel", [
            "TargetLocation Level", "NarrowTargets NameEquals KeyCard", "If HasTarget", "{",
            "TargetLocation Memory", "NarrowTargets NameEquals KeyCard", "If HasTarget", "{",
            "GainLevel 8000", "}", "}",
        ]),
    ])
    key_lv = cards_db.Card("key_lv", name="KeyCard", level=2)
    key_mem = cards_db.Card("key_mem", name="KeyCard", level=2)
    put(gs, p, p.level_zone, boost)
    put(gs, p, p.level_zone, key_lv)
    # Without Memory copy, experience = 1 + 2 = 3
    assert eng.experience_total(p) == 3
    put(gs, p, p.memory, key_mem)
    # With Memory copy, experience = (1 + 8000) + 2 = 8003
    assert eng.experience_total(p) == 8003
    from effects import Ctx
    ctx = Ctx(source=None, owner=p)
    assert eng.fx.cond("Compare Experience 8000 OrMore", ctx) is True
    assert eng.fx.cond("Compare Experience 9000 OrMore", ctx) is False


def test_pay_cost_send_self_hand():
    gs, eng, p, _ = empty_game()
    card = put(gs, p, p.stage["left"], cards_db.Card("bounce_cost", blocks=[
        cards_db.Block("Auto", "OnClimaxPlay", [
            "PayCost SendSelf Hand", "{", "DrawCard 1", "}",
        ]),
    ]))
    put(gs, p, p.deck, cards_db.Card("top_draw"))
    gen = eng.fire("OnClimaxPlay", p, source=card)
    req = next(gen)
    assert req["t"] == "yesno"
    try:
        gen.send(True)
    except StopIteration:
        pass
    assert card.zone is p.hand
    assert p.hand.size == 2


def test_has_specific_marker_condition():
    from effects import Ctx
    gs, eng, p, _ = empty_game()
    host = put(gs, p, p.stage["mid"], cards_db.Card("host"))
    m1 = put(gs, p, p.wr, cards_db.Card("m1", name="AlphaMarker"))
    gs.attach_marker(m1, host, face_up=True)
    ctx = Ctx(source=host, owner=p)
    assert eng.fx.cond("HasSpecificMarker AlphaMarker", ctx, host) is True
    assert eng.fx.cond("HasSpecificMarker BetaMarker", ctx, host) is False
    assert eng.fx.cond("HasSpecificMarker BetaMarker | AlphaMarker", ctx, host) is True


def test_pseudo_refresh_command_moves_wr_to_deck_without_penalty():
    gs, eng, p, _ = empty_game()
    for i in range(4):
        put(gs, p, p.wr, cards_db.Card(f"wr_{i}"))
    put(gs, p, p.deck, cards_db.Card("dk_0"))
    src = put(gs, p, p.stage["left"], cards_db.Card("refresher", blocks=[
        cards_db.Block("Auto", "OnPlay", ["Refresh"]),
    ]))
    list(eng.fire("OnPlay", p, source=src))
    assert p.wr.size == 0
    assert p.deck.size == 5
    assert p.clock.size == 0


def test_target_facing_and_schedule_sunder():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["left"], cards_db.Card("att", blocks=[
        cards_db.Block("Auto", "OnOpponentReverse", ["TargetFacing", "MoveCard OpponentDeck"]),
    ]))
    defender = put(gs, opp, opp.stage["right"], cards_db.Card("def"))
    list(eng.fire("OnOpponentReverse", p, source=attacker))
    assert defender.zone is opp.deck

    host = put(gs, p, p.stage["mid"], cards_db.Card("host", name="HostCard", blocks=[
        cards_db.Block("Auto", "OnPlay", [
            "TargetSelf", "SaveTargets", "LoadTargets",
            "ScheduleEffectForTargets EndOfMyTurn", "{", "Sunder InnerCard", "}",
        ]),
    ]))
    inner = put(gs, p, p.wr, cards_db.Card("inner", name="InnerCard"))
    gs.attach_marker(inner, host, face_up=True)
    list(eng.fire("OnPlay", p, source=host))
    assert p.stage["mid"].top is host
    list(eng.end_phase(p))
    assert p.stage["mid"].top is inner
    assert host.zone is inner.markers


def test_stock_swap_replaces_opponent_stock_from_deck():
    gs, eng, p, opp = empty_game()
    old_stock = [put(gs, opp, opp.stock, cards_db.Card(f"old{i}")) for i in range(3)]
    for i in range(6):
        put(gs, opp, opp.deck, cards_db.Card(f"dk{i}"))
    src = put(gs, p, p.stage["mid"], cards_db.Card("swapper", blocks=[
        cards_db.Block("Auto", "OnPlay", ["StockSwap"]),
    ]))
    list(eng.fire("OnPlay", p, source=src))
    assert opp.stock.size == 3
    assert all(c.zone is opp.wr for c in old_stock)
    assert opp.deck.size == 3


def test_free_side_attack_preserves_soul():
    gs, eng, p, opp = empty_game()
    attacker = put(gs, p, p.stage["mid"], cards_db.Card("fsa", level=2, soul=2, power=500, blocks=[
        cards_db.Block("Cont", "GiveSelf", ["GainSpecialEffect FreeSideAttack"]),
    ]))
    put(gs, opp, opp.stage["mid"], cards_db.Card("big", level=3, power=10000))
    for _ in range(5):
        put(gs, p, p.deck, "RZ/S55-E061")
        put(gs, opp, opp.deck, "RZ/S55-E061")
    eng.recompute_static()
    assert attacker.bonus("free_side_attack")
    atk = eng.perform_attack(p, "mid", attacker)
    req = next(atk)
    assert req["t"] == "attack_mode"
    try:
        atk.send("side")
    except StopIteration:
        pass
    assert attacker.soul() == 2


def test_targets_contain_in_saved_and_comments():
    gs, eng, p, opp = empty_game()
    cx = put(gs, p, p.wr, cards_db.Card("cx1", cat="Climax"))
    ch = put(gs, p, p.wr, cards_db.Card("ch1", cat="Character"))
    src = put(gs, p, p.stage["mid"], cards_db.Card("checker", power=1000, blocks=[
        cards_db.Block("Auto", "OnPlay", [
            "//PushTargets",
            "TargetLocation WaitingRoom",
            "SaveTargets",
            "If TargetsContain 1 IsClimax", "{",
            "TargetTop WaitingRoom 2",
            "IfTarget InSavedTargets", "{",
            "TargetSelf", "GainPower 2000",
            "}", "}",
            "//PopTargets",
        ]),
    ]))
    list(eng.fire("OnPlay", p, source=src))
    assert src.power() == 3000


def test_send_self_bottom_of_stock_change_and_peek_bottom_stock():
    gs, eng, p, opp = empty_game()
    put(gs, p, p.stock, cards_db.Card("stk_bot"))
    put(gs, p, p.stock, cards_db.Card("stk_top"))
    mem_c = put(gs, p, p.memory, cards_db.Card("mem_target", name="TargetHero"))
    src = put(gs, p, p.stage["left"], cards_db.Card("changer", blocks=[
        cards_db.Block("Auto", "OnPlay", [
            "PayCost SendSelf BottomOfStock", "{",
            "SearchLocationForTargets Memory 1 1 NameEquals TargetHero",
            "Change", "}",
        ]),
    ]))
    gen = eng.fire("OnPlay", p, source=src)
    req = next(gen)
    assert req["t"] == "yesno"
    prompts = []
    try:
        req = gen.send(True)
        while req is not None:
            prompts.append(req["t"])
            req = gen.send([0])
    except StopIteration:
        pass
    assert "slot_place" not in prompts
    assert src.zone is p.stock and p.stock.cards[0] is src
    assert p.stage["left"].top is mem_c and mem_c.pos == Pos.STAND

    peeker = put(gs, p, p.stage["right"], cards_db.Card("peeker", blocks=[
        cards_db.Block("Auto", "OnPlay", ["Peek BottomOfStock 1", "MoveCard Hand"]),
    ]))
    list(eng.fire("OnPlay", p, source=peeker))
    assert src.zone is p.hand


def test_mill_up_to_for_each_target_add_x_and_bottom_reorder():
    gs, eng, p, opp = empty_game()
    eng.deck_reorder = True
    for i in range(4):
        put(gs, p, p.deck, cards_db.Card(f"s{i}", trigger="Soul"))
    src = put(gs, p, p.stage["mid"], cards_db.Card("miller", power=1000, blocks=[
        cards_db.Block("Auto", "OnPlay", [
            "MillUpTo Deck 3",
            "SetXValue 0",
            "ForEachTarget", "{",
            "IfTarget HasTrigger Soul", "{", "AddToXValue 1", "}",
            "}",
            "If Compare X 3 OrMore", "{", "TargetSelf", "GainPower 3000", "}",
        ]),
    ]))
    list(eng.fire("OnPlay", p, source=src))
    assert src.power() == 4000 and p.wr.size == 3

    # Bottom-of-deck reorder
    c1 = put(gs, p, p.wr, cards_db.Card("b1"))
    c2 = put(gs, p, p.wr, cards_db.Card("b2"))
    ro = put(gs, p, p.stage["left"], cards_db.Card("reord", blocks=[
        cards_db.Block("Auto", "OnPlay", [
            "TargetTop WaitingRoom 2",
            "MoveCardToBottom Deck",
            "Reorder",
        ]),
    ]))
    gen = eng.fire("OnPlay", p, source=ro)
    req = next(gen)
    assert req["t"] == "deck_reorder"
    try:
        gen.send([[c1.uid, c2.uid]])
    except StopIteration:
        pass
    assert {p.deck.cards[0], p.deck.cards[1]} == {c1, c2}


def test_can_be_chosen_condition():
    from effects import Ctx
    gs, eng, p, opp = empty_game()
    protected = put(gs, opp, opp.stage["left"], cards_db.Card("hexproof"))
    protected.static_bonus["cannot_be_chosen"] = True
    normal = put(gs, opp, opp.stage["right"], cards_db.Card("normal"))
    src = put(gs, p, p.stage["mid"], cards_db.Card("checker"))
    ctx = Ctx(owner=p, source=src)
    assert eng.fx.cond("CanBeChosen", ctx, normal) is True
    assert eng.fx.cond("CanBeChosen", ctx, protected) is False
    # Owner can always choose own card even if it has CannotBeChosen
    assert eng.fx.cond("CanBeChosen", Ctx(owner=opp, source=protected), protected) is True


def test_cannot_side_attack_cannot_use_own_act_and_bounce():
    gs, eng, p, opp = empty_game()
    att = put(gs, p, p.stage["left"], cards_db.Card("noside", blocks=[
        cards_db.Block("Cont", "GiveSelf", ["GainSpecialEffect CannotSideAttack"]),
    ]))
    defe = put(gs, opp, opp.stage["left"], cards_db.Card("def"))
    eng.recompute_static()
    assert att.bonus("cannot_side_attack") is True
    modes = eng.attack_modes(defe)
    assert modes == ["frontal", "side"]
    # Verify CannotUseOwnAct blocks supported_main_acts
    act_card = put(gs, p, p.stage["right"], cards_db.Card("acter", blocks=[
        cards_db.Block("Act", "RestSelf", ["TargetSelf", "GainPower 1000"]),
    ]))
    eng.recompute_static()
    assert eng.supported_main_acts(p, act_card) == [] or len(eng.supported_main_acts(p, act_card)) == 1
    act_card.static_bonus["cannot_use_own_act"] = True
    assert eng.supported_main_acts(p, act_card) == []
    # Verify Bounce returns target stage card to owner's hand
    bouncer = put(gs, p, p.stage["mid"], cards_db.Card("bouncer", blocks=[
        cards_db.Block("Auto", "OnPlay", ["TargetLocation OpponentStage", "Bounce"]),
    ]))
    list(eng.fire("OnPlay", p, source=bouncer))
    assert defe.zone is opp.hand


def test_rest_other_send_to_bottom_and_opponent_wr_search():
    gs, eng, p, opp = empty_game()
    ally = put(gs, p, p.stage["left"], cards_db.Card("ally"))
    src = put(gs, p, p.stage["mid"], cards_db.Card("rester", power=1000, blocks=[
        cards_db.Block("Auto", "OnPlay", ["PayCost Rest 1 Other", "{", "TargetSelf", "GainPower 2000", "}"]),
    ]))
    gen = eng.fire("OnPlay", p, source=src)
    req = next(gen)
    assert req["t"] == "yesno"
    try:
        gen.send(True)
    except StopIteration:
        pass
    assert ally.pos == Pos.REST and src.power() == 3000

    # SendToBottom 1 Deck Other
    put(gs, p, p.deck, cards_db.Card("dk_top"))
    src2 = put(gs, p, p.stage["right"], cards_db.Card("sender", power=1000, blocks=[
        cards_db.Block("Auto", "OnPlay", ["PayCost SendToBottom 1 Deck Other", "{", "TargetSelf", "GainPower 1000", "}"]),
    ]))
    gen2 = eng.fire("OnPlay", p, source=src2)
    req2 = next(gen2)
    assert req2["t"] == "yesno"
    try:
        req2 = gen2.send(True)
        while req2 is not None:
            req2 = gen2.send([0])
    except StopIteration:
        pass
    assert p.deck.cards[0] in (ally, src) and src2.power() == 2000

    # OpponentWaitingRoom search -> OpponentDeck
    owr = put(gs, opp, opp.wr, cards_db.Card("opp_wr_card"))
    put(gs, opp, opp.deck, cards_db.Card("opp_dk"))
    s3 = put(gs, p, p.stage["leftback"], cards_db.Card("wr_mover", blocks=[
        cards_db.Block("Auto", "OnPlay", [
            "SearchLocationForTargets OpponentWaitingRoom 0 1 Any",
            "MoveCard OpponentDeck",
        ]),
    ]))
    gen3 = eng.fire("OnPlay", p, source=s3)
    req3 = next(gen3)
    assert req3["t"] == "choose"
    try:
        gen3.send([0])
    except StopIteration:
        pass
    assert owr.zone is opp.deck


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-root", type=Path)
    GAME_ROOT = parser.parse_args().game_root
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    skipped = 0
    for t in tests:
        try:
            t()
        except SkipTest as exc:
            skipped += 1
            print("skip", t.__name__, str(exc))
        else:
            print("ok", t.__name__)
    print(f"{len(tests) - skipped} tests passed, {skipped} skipped")
