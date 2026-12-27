"""Probe-only search to the end of a supported native effect, never the enclosing turn."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
import arena
import effects
import live_search as ls
from r174_native_windows import Cursor, require
import r174_battle_context as battle_context

PROGRAMS = json.loads(Path(__file__).with_name("r174_effect_programs.json").read_text("utf8"))


OBSERVED = [['OSK/S133-043', 6, 'target', ['{', 'If Climax 持ち込み企画 &&& StageContains 1 Other && HasTrait 芸能界', '{', 'TargetTop Deck 1', 'Reveal', 'SetXValue TargetCardsLevel', 'SearchWaitingRoom HasTrait 芸能界 && Compare ThatCardsLevel X OrLower', 'TargetSelf', 'GainPower 1000', '}', '}']], ['OSK/S107-035', 3, 'payment', ['{', 'IfOther HasTrait 芸能界', '{', 'PayCost 1 SendSelf Memory', '{', 'TargetLocation InBattle', 'MoveCard Hand', '}', '}', '}']]]


@dataclass(frozen=True)
class Pending:
    trigger: tuple
    peek: tuple
    revealed: str | None = None


class UnsupportedProgram(ValueError):
    """The only case where the isolated probe may keep its policy prior."""


def restore(frame):
    cursor = Cursor.restore(frame)
    e = frame["sync"]["effect"]
    me, op = frame["me"], frame["op"]
    spec = [e["source"], cursor.pc, cursor.route, list(cursor.program)]
    reveal = spec == OBSERVED[0]
    battle = spec == OBSERVED[1]
    if spec not in PROGRAMS and not (reveal and "revealed" in e or battle and "defender" in e):
        raise UnsupportedProgram("unsupported program")
    require(reveal == ("revealed" in e) == ("reveal_token" in e)
            and battle == ("defender" in e), "out of scope observation")
    if reveal:
        require(frame["phase"] == "Attack" and frame["arena"]["ownTurn"] == 1
                and type(e["revealed"]) is str and e["revealed"] and me["dk"] > 0
                and type(e["reveal_token"]) is int and e["reveal_token"] > 0, "public reveal")
    if battle:
        if "battle" in e:
            battle_context.bind(frame)
        require(frame["phase"] == "Attack" and frame["arena"]["ownTurn"] == 0
                and type(e["defender"]) is int and e["defender"] != e["uid"]
                and e["defender"] in me["stage_uids"][:3], "invalid defender")
    require(frame["p"] == 2 and not op.get("trigger_cards") and not op.get("scry_count")
            and not e.get("identity") and e.get("zone", "other") == "other", "pending scope")
    peek = tuple(e.get("peek_ids", []))
    require(len(peek) == me["scry_count"] == (4 if e["command"] == "ChooseCardsFromTargets" else 0),
            "missing observed peek")
    require(len(me["trigger_cards"]) <= 1, "nested trigger")
    return cursor, Pending(tuple(me["trigger_cards"]), peek, e.get("revealed"))


def multi_answer(eng, model, req, cursor):
    from r174_probe_bridge import encode_options, option_keys
    require(cursor.source[1] == "OSK/S133-063" and req["p"] == 2 and len(req["choices"]) == 2,
            "unsupported nested multi")
    acts = [arena.Action([i], None, kind="choose", amount=i, target=i+1) for i in range(2)]
    keys = option_keys(dict(t="multi", actions=[dict(target=i+1) for i in range(2)],
                            option_data=dict(lines=cursor.program, uid=cursor.source[0])))
    state, candidates = arena.observe(eng, dict(req, t="choose", meta="multi", opt=0), acts,
                                      action_encoding=2, feature_schema_version=arena.FEATURE_SCHEMA_V3)
    encode_options(candidates, keys)
    logits, *_ = model.policy_distribution(state[None], candidates[None], torch.zeros(1, 2, dtype=torch.long),
            categories=torch.tensor([arena.action_categories("choose", acts)]),
            mask=torch.ones(1, 2, dtype=torch.bool), yesno_v1=arena.yn.batch([None]))
    require(torch.isfinite(logits).all().item(), "nested multi logits")
    return [min(range(2), key=lambda i: (-float(logits[0, i]), keys[i]))]


def branch(search, frame, cursor, pending, idx, seed):
    gs, eng, seat = ls._restore_world(search.db, frame, search.me_deck_ids, search.op_deck_ids, seed, pending)
    gs.turn = seat if frame["arena"]["ownTurn"] else 1-seat
    gs.phase = frame["phase"]
    p = gs.players[seat]
    me, e = frame["me"], frame["sync"]["effect"]
    bound = {}

    def bind(uids, cards):
        for uid, card in zip(uids, cards, strict=True):
            if card is None:
                require(uid is None, "empty slot")
                continue
            require(type(uid) is int and uid >= 0 and uid not in bound, "duplicate instance")
            bound[uid] = card

    bind(me["stage_uids"], [p.stage[s].top for s in ls.STAGE_ORDER])
    bind(me["hand_uids"], p.hand.cards)
    if "clk_uids" in me:
        bind(me["clk_uids"], p.clock.cards)
    bind(me["wr_uids"], p.wr.cards)
    bind(me["trigger_uids"], gs.trigger_zone.cards)
    bind(me["clx_uids"], p.climax.cards)
    bind(e.get("peek_uids", []), gs.effect_zone.cards)
    source = bound.get(cursor.source[0])
    require(source and source.id == cursor.source[1], "unbound source")
    cmd = e["command"]
    clock = cursor.program[cursor.pc].startswith("SearchLocationForTargets Clock ")
    expected = {"ChooseCharacterFromTargets": me["stage_uids"],
                "ChooseCardsFromTargets": e.get("peek_uids"), "SearchLocationForTargets": me.get("clk_uids", []) if clock else me["wr_uids"]}
    if "defender" in e:
        defender = bound[e["defender"]]
        require("芸能界" in defender.card.traits, "defender trait")
        eng.battle_defender = gs.battle_opponent = defender
        slot = ls.STAGE_ORDER[me["stage_uids"].index(e["defender"])]
        eng.attacking = (gs.players[1-seat].stage[ls.STAGE_ORDER[battle_context.bind(frame)]].top
                         if "battle" in e else gs.players[1-seat].facing(slot))
        require(eng.attacking is not None, "missing frontal attacker")
    if pending.revealed:
        require(p.deck.top.id == pending.revealed, "revealed card binding")
        gs.remember_position(p.deck.top, -1, None)
        expected["SearchWaitingRoom"] = me["wr_uids"]
    if cursor.route == "target":
        require(e["min"] == int(clock or cmd == "ChooseCharacterFromTargets"), "target minimum")
        require(type(e["min"]) is int and type(e["max"]) is int and e["max"] == 1
                and frame["amt"] == 1 and frame["opt"] == 1-e["min"]
                and all(a["skip"] is (a["kind"] == "skip") for a in frame["actions"]), "target bounds")
        ctx = effects.Ctx(source, p)
        ctx.x = p.level + 1
        line = cursor.program[cursor.pc]
        if cmd == "SearchWaitingRoom":
            ctx.x = p.deck.top.level()
            clause = line.split(" ", 1)[1]
        elif cmd == "ChooseCharacterFromTargets":
            clause = cursor.program[cursor.pc-1].removeprefix("NarrowTargets ")
        elif cmd == "ChooseCardsFromTargets":
            clause = line.split(" ", 3)[3]
        else:
            clause = line.split(" ", 4)[4]
        legal = {uid for uid in expected[cmd] if uid is not None and eng.fx.cond(clause, ctx, bound[uid])}
        require(not ctx.unknown_conditions and not ctx.unsupported and legal == set(e["pool"])
                and len(legal) == len(e["pool"]), "illegal or incomplete target set")
        for uid, cid in zip(e["pool"], e["ids"], strict=True):
            require(uid in expected[cmd] and bound[uid].id == cid, "unbound target")
    if pending.trigger:
        require(source.zone is gs.trigger_zone and cmd == "SearchLocationForTargets", "trigger source")
    elif cursor.source[1] in ("OSK/S133-059", "OSK/S133-060"):
        require(source.zone is p.climax, "climax source")
    elif cursor.source[1] == "OSK/S121-027" and cursor.route != "question":
        require(source.zone is p.wr, "departed source")
    else:
        require(source.on_stage, "missing stage source")
    answer = cursor.answer(idx)
    lines = list(cursor.program)
    pc = cursor.pc
    targets = []
    if cursor.route == "target":
        if answer is not None:
            targets.append(bound[answer])
        pc += 1
    elif cursor.route == "payment":
        # The two attack AUTO costs start with self as the default recipient.
        # A later GainPower must not silently target the empty set.
        if cursor.source[1] in ("OSK/S133-063", "OSK/S133-061"):
            targets = [source]
    elif cursor.route == "question":
        slot = next((s for s in ls.STAGE_ORDER[:3] if p.stage[s].top is source), None)
        require(slot is not None, "missing battle slot")
        facing = gs.players[1-seat].facing(slot)
        require(facing and facing.level() <= 0 and facing.pos != ls.Pos.REVERSE, "battle opponent")
        targets = [facing]
    # Only the active suffix belongs here. Outer blocks were already entered.
    body = []
    depth = 0
    for line in lines[pc:]:
        if line == "}" and not depth:
            break
        depth += (line == "{") - (line == "}")
        body.append(line)
    require(depth == 0 and body, "incomplete suffix")
    if cmd == "SearchWaitingRoom":
        # The native instruction also transfers the chosen card before advancing.
        body.insert(0, "MoveCard Hand")
    if pending.peek:
        ctx = effects.Ctx(source, p)
        ctx.targets = targets
        ctx.revealed = list(gs.effect_zone.cards)
        gen = eng.fx._exec(body, 0, len(body), ctx, "active")
    else:
        gen = eng.fx.run(body, source, p, targets=targets,
                         other=eng.battle_defender if "defender" in e else None)
    driver = arena.ArenaDriver(eng, search.model, torch.Generator().manual_seed(seed),
                               greedy=True, model_decisions=arena.ZERO_TEACHER_SCOPE)
    first = cursor.route != "target"
    try:
        req = next(gen)
        for _ in range(40):
            if first:
                require(req["t"] == "yesno" and req["p"] == seat+1 and req["effect_source"] == source.uid,
                        "wrong continuation")
                first = False
                value = answer
            elif req["t"] == "multi":
                value = multi_answer(eng, search.model, req, cursor)
            else:
                value = driver.answer(req)
            req = gen.send(value)
        raise ValueError("continuation budget")
    except StopIteration:
        pass
    require(not first and all(key.startswith(("unverified program: ", "unverified cost: "))
                              for key in eng.rule_audit) and not gs.effect_zone.size
            and (not pending.peek or not (ctx.unsupported or ctx.unknown_conditions or ctx.unknown_control_flows))
            and all(src in ("model", "forced") for _, src in driver.decision_sources), "unverified effect")
    state = [p.level, p.clock.size, p.hand.size, p.stock.size, p.deck.size, p.wr.size]
    if gs.game_over:
        return (1. if gs.winner == seat else -1.), state, sorted(eng.rule_audit)
    # Value at the effect boundary. Preserve the actual turn and phase.
    obs = dict(t="main_action", p=seat+1, acts=[dict(kind="pass")], cards=[None])
    s, _ = arena.observe(eng, obs, arena.enumerate_actions(eng, obs), action_encoding=2,
                         feature_schema_version=arena.FEATURE_SCHEMA_V3)
    v = search.model.critic(search.model.critic_encoder(s[None])).item()
    require(math.isfinite(v), "invalid value")
    return v, state, sorted(eng.rule_audit)


@torch.inference_mode()
def select(search, frame, prior, k=3):
    cursor, pending = restore(frame)
    require(type(k) is int and k >= 2 and 2 <= len(cursor.menu) <= 64, "branch count")
    seeds = [100003 * cursor.decision + n for n in range(k)]
    results = [[branch(search, frame, cursor, pending, i, seed) for seed in seeds]
               for i in range(len(cursor.menu))]
    scores = [sum(v for v, state, audit in group)/k for group in results]
    best = max(range(len(scores)), key=lambda i: (scores[i], i == prior))
    return best, dict(searched=True, changed=best != prior, horizon="effect", prior=prior,
                      unverified=sorted({x for group in results for _, _, tags in group for x in tags}),
                      seeds=seeds, scores=scores, states=[[s for v, s, audit in group] for group in results])
