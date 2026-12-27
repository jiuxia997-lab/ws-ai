"""Offline only. Strict Python observations are never optimizer credentials."""
from collections import Counter
from hashlib import sha256
import json
import math
import random
from pathlib import Path
import zlib

import torch
import yesno_policy as yn

import arena
import effects
import rules
import effect_contracts as ec
import continuous_gate as cg


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(x):
    return sha256(canonical(x)).hexdigest()


def weights(model):
    h = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        require(torch.isfinite(tensor).all().item(), "nonfinite parameters")
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def snapshot(gs, capture=None):
    zones = [gs.damage_zone, gs.trigger_zone, gs.effect_zone]
    for p in gs.players:
        zones.extend(z for n, z in p.zones.items() if n not in ("damage","trigger","resolve"))
        zones.extend(p.stage.values())
        zones.extend(c.markers for c in p.all_stage_cards() if c.markers is not None)
    seen = set()
    layout = []
    for z in zones:
        cards = []
        for card in z.cards:
            require(card.uid not in seen and gs.cards_by_uid.get(card.uid) is card
                    and card.zone is z, "object identity")
            seen.add(card.uid)
            cards.append([card.uid, card.pos, card.face_up])
        layout.append([z.name, cards])
    require(seen == set(gs.cards_by_uid) and len(seen) == 100
            and arena.selfplay.conservation(gs) == {0:50, 1:50}, "object conservation")
    fields = [layout, gs.turn, gs.turn_no, gs.phase, gs.winner]
    if capture is not None:
        capture["layout"] = fields
        capture["cards"] = [[uid, c.card.id, c.owner] for uid,c in gs.cards_by_uid.items()]
    return digest(fields)


class ObservedState(arena.GameState):
    def move(self, card, dst, face_up=None):
        start = card.zone.name if card.zone else None
        result = super().move(card, dst, face_up)
        self.moves.append([card.uid, start, card.zone.name])
        return result


def search_risk(level, clock, deck, minimum, maximum, available):
    """Public pre-choice assessment. Automatic outcomes have no actor options."""
    require(all(type(n) is int for n in (level, clock, deck, minimum, maximum, available))
            and 0 <= minimum <= maximum == 1 and 0 <= available <= deck, "invalid search counts")
    if (level, clock, deck) != (3, 6, 1):
        return None
    if not available:
        return dict(automatic="no_target", options={})
    if minimum:
        return dict(automatic="forced_last", options={})
    return dict(automatic=None, options={"choose": "take_last", "skip": "skip_last"})


def _heuristic_search_receipt(tx, event, row, window, seat):
    """A replayed heuristic answer is bound to the engine request, not a policy tensor."""
    seq = event["seq"]
    require(type(seat) is int and seat in (1, 2) and row["source"] == "opponent"
            and row["receipt"] is True and row["t"] == "choose"
            and row["episode"] == tx["episode"] and row["seq"] == seq
            and row["seat"] == tx["owner"] == seat and row["parent"] == tx["id"]
            and not any(k in row for k in ("choose_request", "categories", "mask", "menu", "log_prob")),
            "heuristic search ownership")
    windows = _validate_cmd_windows(tx)
    deck, shuffled = _deck_before_at(tx, windows, window["start"])
    require(not shuffled and len(deck) == 1 and event["counts"] == [3, 6, 1, 0, 1, 1],
            "heuristic search deck")
    # Reconstruct the public counts after any earlier payment, before the search.
    zones = {k: list(tx["before"][k]) for k in ("clock", "level")}
    for uid, src, dst in tx["moves"][:window["start"]]:
        if src in zones:
            require(uid in zones[src], "search prefix source")
            zones[src].remove(uid)
        if dst in zones:
            require(uid not in zones[dst], "search prefix duplicate")
            zones[dst].append(uid)
    require(len(zones["level"]) == 3 and len(zones["clock"]) == 6, "search prefix counts")
    answer = [0] if event["selected"] else []
    inp = dict(t="choose", meta="SearchDeck", uids=deck, amt=1, opt=True, pc=window["pc"],
               source=None, seat=seat)
    req = dict(inp, episode=tx["episode"], seq=seq, tx=tx["id"], answer=answer)
    matches = [q for q in tx["requests"] if q["seq"] == seq]
    require(canonical(matches) == canonical([req])
            and canonical(row["effect_input"]) == canonical(dict(inp, parent=tx["id"], source_uid=tx["source"]))
            and canonical(row["answer"]) == canonical(answer)
            and canonical(event["selected"]) == canonical(deck if answer else []),
            "heuristic search identity")
    moves = tx["moves"][window["start"]:window["end"]]
    require(canonical(row["moves"][:len(moves)]) == canonical(moves)
            and canonical([m for m in row["moves"] if m[1:] == ["deck", "hand"]])
            == canonical([[deck[0], "deck", "hand"]] if answer else []), "heuristic search moves")


def verify_search_risk(tx, rows, *, heuristic_seat=None):
    """Check observed choices against their own menu and command-local moves."""
    seen = set()
    for event in tx.get("search_risk_v1", []):
        idx = event["window"]
        require(type(idx) is int and 0 <= idx < len(tx["cmd_windows"]) and idx not in seen,
                "search window")
        seen.add(idx)
        w = tx["cmd_windows"][idx]
        require(w["pc"] == event["pc"] and tx["body"][w["pc"]].split()[0] == "SearchDeck",
                "search command")
        picked = event["selected"]
        counts = event["counts"]
        pre = search_risk(*counts)
        require(pre and pre == event["pre"], "search pre-choice evidence")
        tag = pre["automatic"] or pre["options"]["choose" if picked else "skip"]
        require(tag == event["result"] and len(picked) == int(tag in ("take_last", "forced_last")),
                "search risk")
        if tag in ("take_last", "skip_last"):
            seq = event["seq"]
            require(type(seq) is int and 0 <= seq < len(rows), "search sequence")
            row = rows[seq]
            if row.get("source") == "opponent":
                _heuristic_search_receipt(tx, event, row, w, heuristic_seat)
            else:
                require("choose_request" in row, "missing model search request")
                req = row["choose_request"]
                require(row["parent"] == tx["id"] and row["effect_input"]["pc"] == w["pc"]
                        and row["seat"] == tx["owner"] and req["meta"] == "SearchDeck"
                        and req["opt"] is True and len(req["uids"]) == 1 and _choose_receipt(row)
                        and [a[0] for a in row["menu"]] == list(pre["options"])
                        and row["picked_uids"] == picked and row["mask"] == [True, True]
                        and row["state"][:2] == [.75, .75] and abs(row["state"][4] - .02) < 1e-6,
                        "search choice evidence")
        else:
            require(event["seq"] is None, "automatic search cannot carry a decision")
        moves = tx["moves"][w["start"]:w["end"]]
        require((moves[:1] == [[picked[0], "deck", "hand"]] if picked else not moves),
                "search move evidence")


class StrictEffects(ec.Observer, effects.EffectRuntime):
    # No generic effect return is a semantic proof. Keep the executed
    # program identity distinct from actual unsupported-command findings.
    program_digests = None

    def program_digest(self, body):
        # Per-engine immutable command text only. Mutations produce a new key.
        cache = self.program_digests
        if cache is None:
            return digest(body)
        key = tuple(body)
        if key not in cache:
            cache[key] = digest(body)
        return cache[key]

    def run(self, body, source, owner, *args, **kwargs):
        key = source.id if source else "?"
        obligation = f"unverified program: {key} {kwargs.get('mode','active')} {self.program_digest(body)}"
        self.eng.rule_audit[obligation] += 1
        e = self.eng
        tx = self.begin(body,source,owner,kwargs,obligation)
        sweep = e.sweep if kwargs.get("mode")=="static" else None
        if sweep:
            sweep.start(body,source,owner,kwargs.get("targets") or [],obligation)
        e.stack.append(tx)
        start = len(getattr(self.gs,"moves",()))
        if tx is not None:
            tx["_move_start"] = start
            tx["_owner"] = owner
            tx["cmd_windows"] = []
        try:
            ctx = yield from super().run(body, source, owner, *args, **kwargs)
            if sweep:
                sweep.finish(ctx)
            if tx:
                if tx.get("cmd_windows"):
                    tx["cmd_windows"][-1]["end"] = len(self.gs.moves) - start
                tx.update(after=ec.area(owner),end_stats=ec.attributes(owner),returned=not self.gs.game_over,
                          unsupported=ctx.unsupported,unknown_conditions=list(ctx.unknown_conditions),
                          unknown_control_flows=list(ctx.unknown_control_flows),
                          moves=self.gs.moves[start:],targets=[c.uid for c in ctx.targets])
            return ctx
        finally:
            if tx:
                tx.pop("_move_start", None)
                tx.pop("_owner", None)
            e.stack.pop()

    def command(self,i):
        super().command(i)
        tx = self.eng.stack[-1] if self.eng.stack else None
        if tx is not None and "cmd_windows" in tx:
            pos = len(getattr(self.gs, "moves", ())) - tx["_move_start"]
            if tx["cmd_windows"]:
                tx["cmd_windows"][-1]["end"] = pos
            entry = dict(pc=i, start=pos, end=pos)
            body = tx.get("body", [])
            if 0 <= i < len(body) and body[i].strip().split()[:1] == ["RevealUpTo"]:
                entry["deck_before"] = [c.uid for c in tx["_owner"].deck.cards]
            tx["cmd_windows"].append(entry)
        sweep=self.eng.sweep
        if sweep and sweep.group:
            sweep.group["actual_path"].append(i)

    def cond(self,clause,ctx,target=None):
        sweep=self.eng.sweep
        if not sweep or not sweep.group or getattr(self,"nested",False):
            return super().cond(clause,ctx,target)
        self.nested=True
        try:
            result=super().cond(clause,ctx,target)
            if not getattr(self, "_last_cond_unknown", False):
                sweep.group["actual_conditions"].append([clause,result])
            return result
        finally:
            self.nested=False

    def _choose(self, ctx, options, minimum, maximum, label, **kwargs):
        def _selectable(cards):
            return [
                card for card in cards
                if card.owner == ctx.owner.idx or not card.on_stage or not card.bonus("cannot_be_chosen")
            ]

        initial_pool = _selectable(options)
        risk = None
        if getattr(self.eng, "clock_audit", False) and label == "SearchDeck" and maximum == 1:
            tx = self.eng.stack[-1] if self.eng.stack else None
            if tx and tx["path"]:
                pc = tx["path"][-1]
                parts = tx["body"][pc].split()
                if (parts[0] == "SearchDeck" and len(parts)>1
                        and effects.LOCATIONS.get(parts[1].lower(), "deck") == "deck"):
                    player = kwargs.get("chooser") or ctx.owner
                    require(all(c.zone is player.deck for c in initial_pool), "search zone")
                    counts = (player.level, player.clock.size, player.deck.size, minimum, maximum, len(initial_pool))
                    risk = search_risk(*counts)
        # amt=1 is also used for each question in a multi-pick loop.
        previous = self.eng.choice_window
        start = len(getattr(self.eng, "rows", ()))
        self.eng.optional_last = bool(risk and risk["options"] and
                                      player.idx + 1 in getattr(self.eng, "protected_seats", ()))
        self.eng.choice_window = (minimum, maximum, initial_pool)
        try:
            picked = yield from super()._choose(ctx, options, minimum, maximum, label, **kwargs)
        finally:
            self.eng.optional_last = False
            self.eng.choice_window = previous
        if start < len(getattr(self.eng, "rows", ())) and "choose_request" in self.eng.rows[start]:
            require(len(self.eng.rows) == start + 1, "choose retried after sampling")
            self.eng.rows[start]["picked_uids"] = [c.uid for c in picked]
        refresh_options = kwargs.get("refresh_options")
        if refresh_options is not None:
            live_after = _selectable(refresh_options())
            remaining = [card for card in live_after if card not in picked]
            valid_min = len(picked) >= minimum or not remaining
            in_pool = True
        else:
            expected_min = min(minimum, len(initial_pool))
            valid_min = len(picked) >= expected_min
            initial_uids = {card.uid for card in initial_pool}
            in_pool = all(card.uid in initial_uids for card in picked)
        valid_max = len(picked) <= maximum
        unique_valid = len({card.uid for card in picked}) == len(picked)
        if not (valid_min and valid_max and unique_valid and in_pool):
            self.eng.rule_audit[f"unverified target count: {label}"] += 1
        if risk is not None:
            tag = risk["automatic"] or risk["options"]["choose" if picked else "skip"]
            asked = len(self.eng.rows) != start
            require(asked == bool(risk["options"]), "search prompt mismatch")
            tx.setdefault("search_risk_v1", []).append(dict(
                pc=pc, window=len(tx["cmd_windows"])-1, counts=list(counts), seq=start if asked else None,
                pre=risk, selected=[c.uid for c in picked], result=tag))
        return picked

    def cost_plan(self, spec, ctx):
        result = super().cost_plan(spec, ctx)
        if spec and not spec.isdecimal():
            key = ctx.source.id if ctx.source else "?"
            self.eng.rule_audit[f"unverified cost: {key} {spec}"] += 1
        return result


class StrictEngine(arena.Engine):
    def __init__(self, gs, seed, *, deck_reorder=False):
        super().__init__(gs, None, seed=seed, stage_moves=True, deck_reorder=deck_reorder)
        self.rule_audit = Counter()
        self.fx = StrictEffects(self)
        self.fx.program_digests = {}
        self.attacks = []
        self.sweep_count = 0
        self.continuous = []
        self.sweep = None
        self.cache_proof = None
        self.pending_act = None
        self.programs, self.stack = [], []
        self.choice_window = None

    def clock_phase(self, p):
        # Witness an actual silent Clock return. Never infer it from Main alone.
        row = self.rows[-1] if getattr(self, "rows", None) else {}
        proof = row.get("turn_draw")
        watch = (proof and proof["turn"] == self.gs.turn_no
                 and self.gs.phase == "Clock" and not self.stack
                 and proof["clock"] == snapshot(self.gs))
        count = len(self.gs.moves) if watch else None
        yield from super().clock_phase(p)
        if (watch and self.rows[-1] is row and not self.stack and not self.gs.game_over
                and len(self.gs.moves) == count and snapshot(self.gs) == proof["clock"]):
            state = {}
            snapshot(self.gs, state)
            proof["silent_clock"] = state["layout"]

    def draw_phase(self, p):
        # Audit only. Never expose later card identities to the model.
        row = self.rows[-1] if self.rows else {}
        answer = row.get("yesno_return", {}).get("answer")
        if answer is None and row.get("t") == "yesno":
            answer = row.get("answer")
        meta = (row.get("yesno_request") or row.get("effect_input") or {}).get("meta")
        cross = (answer is True and row.get("phase") in ("Encore", "Attack") and row["seat"] != p.idx + 1)
        watch = (hasattr(self, "row_move_start") and (answer is False or cross)
                 and meta == _REVEAL_PROMPT
                 and self.gs.phase == "Draw" and not self.stack and p.deck.size > 0)
        refresh = watch and p.deck.size == 1
        if refresh:
            version, state, gauss = self.rng.getstate()
            rng = [version, list(state), gauss]
        if watch:
            start = len(self.gs.moves)
            if cross:
                prior_deck = [c.uid for c in p.deck.cards]
            top = p.deck.top.uid
            hand = [c.uid for c in p.hand.cards]
        yield from super().draw_phase(p)
        if watch and self.rows[-1] is row and not self.stack and not self.gs.game_over:
            state = {}
            snapshot(self.gs, state)
            layout, turn, number, phase, winner = state["layout"]
            require(phase == "Draw" and turn == p.idx, "draw phase identity")
            row["turn_draw"] = dict(
                start=start - self.row_move_start, seat=p.idx + 1, turn=number, top=top, before=hand,
                after=[c.uid for c in p.hand.cards], moves=self.gs.moves[start:],
                clock=digest([layout, turn, number, "Clock", winner]))
            if cross:
                row["turn_draw"].update(prior_deck=prior_deck, draw_layout=layout)
            if refresh:
                row["turn_draw"]["refresh"] = dict(
                    rng=rng, deck=[c.uid for c in p.deck.cards],
                    clock=[c.uid for c in p.clock.cards], wr=[c.uid for c in p.wr.cards])

    def recompute_static(self):
        # A reverse-triggered defeat ends play before any new static sweep.
        if self.gs.game_over:
            return
        stamp=(self.gs.turn,self.gs.turn_no,self.gs.stage_revision)
        if self._static_stamp==stamp:
            cg.check(self.cache_proof==(cg.dependencies(self.gs),cg.cached_result(self.gs)),"cache")
            return
        self.sweep=cg.Sweep(self)
        try:
            super().recompute_static()
            self.sweep.close()
            self.cache_proof = ((cg.dependencies(self.gs),cg.cached_result(self.gs))
                                if self._static_stamp is not None else None)
        finally:
            self.sweep=None

    def hand_continuous(self,p):
        self.sweep=cg.Sweep(self,p)
        try:
            super().hand_continuous(p)
            self.sweep.close()
        finally:
            self.sweep=None

    def ask(self, req):
        tx = self.stack[-1] if self.stack else None
        if tx and req["t"] in ("choose","yesno"):
            raw = dict(parent=tx["id"],source_uid=tx["source"],pc=tx["path"][-1] if tx["path"] else -1,
                       seat=req["p"],t=req["t"],uids=list(req.get("uids",[])),amt=req.get("amt"),
                       opt=req.get("opt"),meta=req.get("meta"),source=req.get("effect_source"))
        answer = yield from super().ask(req)
        if req["t"] == "choose" and self.rows and "choose_request" in self.rows[-1]:
            self.rows[-1]["choose_return"] = dict(request=dict(req), answer=answer, parent=tx["id"])
        if req["t"] == "yesno" and self.rows and self.rows[-1].get("source") == "model":
            # Captured on resume, independently of the sampled index.
            self.rows[-1]["yesno_return"] = dict(request=dict(req), answer=answer,
                                                 parent=tx["id"] if tx else None)
        if tx and req["t"] in ("choose","yesno"):
            self.rows[-1]["effect_input"] = raw
        if tx:
            row = self.rows[-1]
            row["parent"] = tx["id"]
            tx["requests"].append(dict(tx=tx["id"],episode=self.episode,seq=row["seq"],seat=req["p"],
                                       pc=tx["path"][-1] if tx["path"] else -1,t=req["t"],
                                       meta=req.get("meta"),source=req.get("effect_source"),
                                       uids=list(req.get("uids",[])),amt=req.get("amt"),opt=req.get("opt"),
                                       answer=answer))
        return answer

    def legal_main_actions(self, p):
        actions = super().legal_main_actions(p)
        for c in p.hand.cards:
            if any(b.label == "Act" for b in c.static_grants):
                self.rule_audit[f"unrepresented hand grant: {c.id}"] += 1
        for c in p.all_stage_cards():
            bound = {id(b) for _, b in self.main_act_blocks(c.card)}
            if any(b.label == "Act" and not b.granted and id(b) not in bound for b in c.card.blocks):
                self.rule_audit[f"unverified menu: {c.id}"] += 1
            if c.static_grants or c.timed_grants:
                self.rule_audit[f"unverified grants: {c.id}"] += 1
                active_grants = (
                    *c.static_grants,
                    *(b for b, expiry in c.timed_grants if self.gs.turn_no <= expiry),
                )
                for granted_block in active_grants:
                    if granted_block.label != "Act":
                        continue
                    is_bound = id(granted_block) in bound or any(
                        instance is granted_block and id(template) in bound
                        for _, _, template, instance in c.static_grant_instances
                    )
                    if not is_bound:
                        self.rule_audit[f"unverified dynamic act grant: {c.id} {granted_block.arg}"] += 1
        return actions

    def resolve_trigger_icon(self, p, tc, icon):
        start = len(self.programs)
        prior = getattr(self,"icon",None)
        self.icon = tc, icon
        try:
            result = yield from super().resolve_trigger_icon(p,tc,icon)
            if len(self.programs)==start+1 and self.programs[start]["kind"]=="Trigger":
                self.programs[start]["trigger_return"] = tc.zone is self.gs.trigger_zone
            return result
        finally:
            self.icon = prior

    def perform_attack(self, p, slot, card):
        self.attacks.append([card.uid, slot])
        return (yield from super().perform_attack(p, slot, card))


def validate_teacher(req, answer):
    require(req["t"] in ("mulligan", "end_discard"), "unauthorized teacher")
    require(type(answer) is list and all(type(i) is int and 0 <= i < len(req["uids"]) for i in answer)
            and len(set(answer)) == len(answer)
            and (req["t"] == "mulligan" or len(answer) == req["amt"]), "illegal teacher")


def _yesno_request(req, seat):
    require(req["t"] == "yesno" and type(req["p"]) is int and req["p"] == seat
            and seat in (1, 2) and type(req["opt"]) is int and req["opt"] == 1
            and type(req.get("amt", 1)) is int and req.get("amt", 1) == 1
            and isinstance(req.get("meta"), str)
            and set(req) <= {"t", "p", "opt", "meta", "amt", "effect_source"}, "yesno request")


def choose_teacher_reason(eng, req):
    """Route before sampling. Never truncate an option list or retry via the teacher."""
    if type(req.get("amt")) is not int or req["amt"] != 1:
        return "group"
    if not eng.choice_window or not eng.stack or not eng.stack[-1]:
        return "no_single_contract"
    minimum, maximum, pool = eng.choice_window
    if maximum != 1 or minimum not in (0, 1):
        return "multi_step"
    if (not pool or type(req.get("opt")) is not bool or req["opt"] != (minimum == 0)
            or set(req) - {"t", "p", "amt", "opt", "meta", "uids", "ids", "source_uid"}):
        return "unrepresented"
    uids = [c.uid for c in pool]
    require(len(set(uids)) == len(pool) and canonical(req["uids"]) == canonical(uids)
            and req["ids"] == [c.id for c in pool]
            and all(eng.gs.cards_by_uid.get(c.uid) is c for c in pool), "choose instance mismatch")
    return None


def _choose_receipt(row):
    req = row["choose_request"]
    ret = row["choose_return"]
    uids = req["uids"]
    require(req["t"] == "choose" and req["p"] == row["seat"]
            and type(req["amt"]) is int and req["amt"] == 1 and type(req["opt"]) is bool
            and uids and all(type(uid) is int for uid in uids)
            and len(uids) == len(set(uids)) == len(req["ids"])
            and canonical(req) == canonical(ret["request"])
            and type(ret["parent"]) is int and ret["parent"] == row["parent"], "choose request")
    menu = [["choose", None, None, None, None, None, uid, 1] for uid in uids]
    cats = [arena.CATEGORY_INDEX["choose_select"]] * len(menu)
    if req["opt"]:
        menu.append(["skip", None, None, None, None, None, None, 0])
        cats.append(arena.CATEGORY_INDEX["choose_skip"])
    i = row["index"]
    require(type(i) is int and 0 <= i < len(menu) and canonical(menu) == canonical(row["menu"])
            and canonical(cats) == canonical(row["categories"]), "choose menu")
    answer = [] if i == len(uids) else [i]
    picked = [uids[j] for j in answer]
    require(canonical(row["answer"]) == canonical(ret["answer"]) == canonical(answer)
            and canonical(row["picked_uids"]) == canonical(picked), "choose selection")
    return True


def _yesno_receipt(row):
    ret = row["yesno_return"]
    _yesno_request(ret["request"], row["seat"])
    actions = arena.enumerate_actions(None, ret["request"])
    i = row["index"]
    require(type(i) is int and i in (0, 1) and row["source"] == "model"
            and canonical(row["menu"]) == canonical([list(a.semantic_key) for a in actions])
            and canonical(row["categories"]) == canonical(arena.action_categories("yesno", actions))
            and row["answer"] is actions[i].answer and ret["answer"] is row["answer"]
            and canonical(ret["request"]) == canonical(row["yesno_request"])
            and canonical(ret["parent"]) == canonical(row.get("parent")), "yesno return")
    return True


def validate_row(r, episode, n, *, feature_schema_version=arena.FEATURE_SCHEMA_V1,
                 model_decisions=arena.LIVE_DECISIONS):
    require(r["episode"] == episode and r["seq"] == n, "episode identity")
    require(r.get("receipt") is True and r.get("after"), "missing successor")
    if r["source"] == "effect_teacher":
        require(r["t"] in ("choose","yesno") and r.get("parent"), "teacher parent")
        return
    if r["source"] == "teacher":
        validate_teacher(r, r["answer"])
        return
    require(r["t"] in model_decisions, "unsupported decision")
    if r["t"] == "choose":
        _choose_receipt(r)
    if r["t"] == "yesno":
        _yesno_receipt(r)
    width = len(r["menu"])
    require(width > 0, "empty menu")
    require(r["source"] == ("forced" if width == 1 else "model"), "action source")
    i = r["index"]
    require(type(i) is int and 0 <= i < width, "illegal index")
    require(r["selected"] == r["menu"][i], "action identity")
    require(len(r["mask"]) == width and all(v is True for v in r["mask"]), "mask")
    exp_sdim = arena.STATE_DIM_V2 if feature_schema_version >= arena.FEATURE_SCHEMA_V2 else arena.STATE_DIM
    exp_adim = arena.ACTION_DIM_V2 if feature_schema_version >= arena.FEATURE_SCHEMA_V2 else arena.ACTION_DIM
    require(len(r["state"]) == exp_sdim and len(r["candidates"]) == len(r["ids"]) == width
            and all(len(a) == exp_adim for a in r["candidates"]), "shape")
    require(all(math.isfinite(x) for a in [r["state"], *r["candidates"]] for x in a), "nonfinite tensor")
    if width > 1:
        require(0 < r["prob"] <= 1 and math.isclose(math.log(r["prob"]), r["log_prob"])
                and r["before_rng"] != r["after_rng"], "sampling")


def check_results(records, expected):
    require(len(records) == len(expected) and len({x["episode"] for x in expected}) == len(expected),
            "worker count")
    for record, job in zip(records, expected):
        require(record["job"] == job, "worker identity")
        require(record["training_eligible"] is False and "reasons" in record, "missing verdict")
        require(record["seal"] == digest({k:v for k,v in record.items() if k != "seal"}), "worker seal")


# A caller can never grant itself natural-sample authority.
APPROVED_PLANS = frozenset()
FIXTURE = "fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e"


def synthetic_inputs():
    # No playable cards, effects or attacks. Exercise real draw, clock,
    # level, compulsory main passes, hand limit and terminal resolution.
    cid = "SYNTHETIC/UNPLAYABLE"
    return {cid: arena.cards.Card(id=cid,name="Synthetic",level=4)}, {"fixture":[cid]*50}


def synthetic_job(model, checkpoint):
    import platform
    import subprocess
    from pathlib import Path
    root = arena.SIM.parents[1]
    def git(*args):
        return subprocess.check_output(["git","-C",root,*args]).decode().strip()
    def fingerprint(path):
        return sha256(Path(path).read_bytes()).hexdigest()
    db,decks = synthetic_inputs()
    require(fingerprint(checkpoint)==FIXTURE, "fixture file")
    policy = arena.load_checkpoint(checkpoint)
    require(tuple(policy["card_vocab"])==model.card_vocab and len(model.card_vocab)==79
            and all(torch.equal(t,policy["model"][k]) for k,t in model.state_dict().items()), "fixture model")
    job = dict(kind="synthetic",frozen=False,episode="R28-synthetic-1",first=1,seat=1,
               decks=["fixture","fixture"],seed=280001,teacher=["mulligan","end_discard"],
               decisions=sorted(arena.LIVE_DECISIONS),policy_mode="CPU multinomial selfplay",
               policy=FIXTURE,weights=weights(model),vocab=digest(model.card_vocab),
               encoding=arena.ACTION_ENCODING_VERSION,engine=arena.engine_fingerprint(),
               effects=arena.effect_fingerprint(db,decks),decks_sha=digest(decks),
               gate=fingerprint(__file__),contracts=fingerprint(ec.__file__),continuous=fingerprint(cg.__file__),
               runner=fingerprint(root/"tools/synthetic_round28.py"),
               version=git("rev-parse","HEAD"),python=platform.python_version(),torch=str(torch.__version__),
               criteria="no gaps, complete replay, synthetic preview only")
    return dict(job,plan=digest(job))


def check_plan(job, db, decks, model, checkpoint):
    if job.get("kind") != "synthetic":
        require(job.get("plan") in APPROVED_PLANS, "no approved natural plan")
        raise ValueError("natural plan verification not enabled")
    require(job.get("frozen") is False, "synthetic freeze")
    require(checkpoint is not None, "fixture required")
    expected = synthetic_job(model,checkpoint)
    require(db == synthetic_inputs()[0] and decks == synthetic_inputs()[1], "synthetic inputs")
    for k,v in expected.items():
        require(job.get(k)==v, "plan mismatch: "+k)
    require(job==expected, "plan fields")


def review(record, job, model, db, decks, *, checkpoint=None):
    """Recheck the untouched report before any prospective tensor preview."""
    check_results([record], [job])
    ec.review_teachers(record)
    require(job["weights"] == weights(model) and job["vocab"] == digest(model.card_vocab), "wrong model")
    require(job["encoding"] == model.action_encoding == arena.ACTION_ENCODING_VERSION, "wrong encoding")
    require(job.get("feature_schema_version", arena.FEATURE_SCHEMA_V1)
            == getattr(model, "feature_schema_version", arena.FEATURE_SCHEMA_V1), "wrong feature schema")
    require(job.get("policy_arch_version", arena.POLICY_ARCH_FLAT_V1)
            == getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1), "wrong policy arch")
    require((job["frozen"] or job.get("kind")=="synthetic") and record["status"] in ("candidate_only","synthetic_only") and not record["reasons"] and not record["rules"]
            and not record.get("exception") and not record["truncated"], "quarantine")
    require(record["winner"] in (1,2) and record["terminated"] and
            record["reward"] == (1 if record["winner"] == job["seat"] else -1), "terminal")
    selected = []
    previous = record["initial"]
    for i, r in enumerate(record["rows"]):
        validate_row(r, job["episode"], i)
        require(previous == r["before"], "broken chain")
        previous = r["after"]
        if r["source"] == "model" and r["seat"] == job["seat"]:
            selected.append(i)
    require(previous == record["final"] and selected and selected == record["actor_rows"], "actor ownership")
    check_plan(job,db,decks,model,checkpoint)
    # Seals check transport only. Never trust a worker-supplied verdict.
    require(record == collect(job, db, decks, model), "replay mismatch")
    return selected


def rng_hash(rng):
    return sha256(rng.get_state().numpy().tobytes()).hexdigest()


def choose(driver, req, r, reasons):
    t = req["t"]
    if t == "yesno" and t in (getattr(driver, "model_decisions", None) or ()):
        _yesno_request(req, r["seat"])
        r["yesno_request"] = dict(req)
        offer = yn.live(driver.model, driver.eng, req)
        if offer is not None:
            r["yesno_v1"] = list(offer)
    elif t == "choose" and t in (getattr(driver, "model_decisions", None) or ()):
        require(choose_teacher_reason(driver.eng, req) is None, "choose outside single contract")
        r["choose_request"] = dict(req)
    elif t == "slot_place" and t in driver.model_decisions:
        r["placement"] = dict(req)
    elif t not in arena.LIVE_DECISIONS:
        r["source"] = "fallback"
        if t not in ("mulligan","end_discard"):
            reasons["unauthorized teacher: " + t] += 1
        answer = driver.answer(req)
        if t in ("mulligan","end_discard"):
            validate_teacher(req,answer)
            require(req["uids"] == [c.uid for c in driver.eng.gs.players[req["p"]-1].hand.cards],
                    "teacher hand")
            r.update(source="teacher", uids=req["uids"], amt=req["amt"])
        return answer
    actions = arena.enumerate_actions(driver.eng,req)
    if not actions:
        reasons["empty menu: " + t] += 1
        r["source"] = "fallback"
        return driver.answer(req)
    menu = [list(a.semantic_key) for a in actions]
    require(len(set(map(tuple,menu))) == len(actions), "duplicate candidate")
    schema_v = getattr(driver, "feature_schema_version", arena.FEATURE_SCHEMA_V1)
    arch_v = getattr(driver.model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1) if driver.model is not None else arena.POLICY_ARCH_FLAT_V1
    state, candidates = arena.observe(driver.eng, req, actions, feature_schema_version=schema_v)
    ids = [driver.card_lookup.get((a.card or {}).get("id"),0) for a in actions]
    r.update(state=state.tolist(), candidates=candidates.tolist(), ids=ids,
             menu=menu, mask=[True]*len(menu), before_rng=rng_hash(driver.rng))
    if arch_v == arena.POLICY_ARCH_HIERARCHICAL_V1:
        r["categories"] = arena.action_categories(t, actions)
    saved = driver.rng.get_state()
    answer = driver.answer(req)
    if len(actions) == 1:
        i = 0
        require(torch.equal(saved,driver.rng.get_state()), "forced RNG")
        r["source"] = "forced"
    else:
        d = driver.trajectory[-1]
        require(torch.equal(d.state,state) and torch.equal(d.candidates,candidates)
                and d.card_ids.tolist() == ids, "encoder mismatch")
        if arch_v == arena.POLICY_ARCH_HIERARCHICAL_V1:
            cats_t = torch.tensor([r["categories"]], dtype=torch.long)
            mask_t = torch.ones((1, len(actions)), dtype=torch.bool)
            mix_eps = float(getattr(driver, "category_mix_eps", 0.0))
            logp, cat_lp, within_lp, val = driver.model.policy_distribution(
                state[None], candidates[None], d.card_ids[None],
                categories=cats_t, mask=mask_t, category_mix_eps=mix_eps,
                yesno_v1=yn.batch([r.get("yesno_v1")]),
            )
            if (getattr(driver.model, "direct_clock_version", 0) and t == "yesno"
                    and yn.direct_clock(r["yesno_v1"])):
                r["direct_clock_v1"] = "decline_level3_clock6_cost1"
            probs = logp[0].exp()
            replay = torch.Generator().set_state(saved)
            i = int(torch.multinomial(probs, 1, generator=replay))
            require(i == d.index and rng_hash(replay) == rng_hash(driver.rng), "sampling mismatch")
            cat_id = r["categories"][i]
            p_val = float(probs[i])
            r.update(
                source="model",
                category=cat_id,
                cat_prob=float(cat_lp[0, cat_id].exp()),
                within_prob=float(within_lp[0, i].exp()),
                prob=p_val,
                log_prob=math.log(p_val),
                value=float(val[0]),
                category_mix_eps=mix_eps,
                after_rng=rng_hash(replay),
            )
        else:
            logits, _ = driver.model(state[None], candidates[None], d.card_ids[None])
            probs = logits[0].softmax(0)
            replay = torch.Generator().set_state(saved)
            i = int(torch.multinomial(probs,1,generator=replay))
            require(i == d.index and rng_hash(replay) == rng_hash(driver.rng), "sampling mismatch")
            r.update(source="model", prob=float(probs[i]), log_prob=math.log(float(probs[i])),
                     after_rng=rng_hash(replay))
    require(answer == actions[i].answer, "answer mismatch")
    r.update(index=i, selected=menu[i])
    return answer

def expected(eng, r):
    """Exact leading moves only. Never infer a complex effect from its return."""
    t, a = r["t"], r["answer"]
    p = eng.gs.players[r["seat"]-1]
    if r["source"] == "fallback":
        return None
    if t in ("mulligan","end_discard"):
        moves = [[r["uids"][j],"hand","wr"] for j in a]
        if t == "mulligan":
            moves.extend([c.uid,"deck","hand"] for c in reversed(p.deck.cards[len(p.deck.cards)-len(a):]))
        return moves
    kind, uid, _, slot, dst, _, target, _ = r["selected"]
    if t == "slot_place":
        require(kind == t and slot == dst == a and uid == r["placement"]["uid"], "slot answer")
        other = p.stage[a].top
        moves = []
        if other:
            if other.markers:
                moves.extend([m.uid, "marker", "wr"] for m in reversed(other.markers.cards))
            moves.append([other.uid, a, "wr"])
        return moves + [[uid, eng.gs.cards_by_uid[uid].zone.name, a]]
    if t == "choose":
        require(type(a) is list and canonical(a) == canonical([] if kind == "skip" else [r["index"]]),
                "choose answer")
        return []
    if t == "yesno":
        require(type(a) is bool and a is bool(r["index"]), "yesno answer")
        return []
    if kind in ("pass","skip","attack_choice","frontal","side"):
        return []
    if t == "level":
        return [[target,"clock","level"]]
    if t == "clock":
        return [[target,"hand","clock"]]
    if kind == "move":
        other = p.stage[dst].top
        return [[uid,slot,dst]] + ([[other.uid,dst,slot]] if other else [])
    if kind in ("play_char","play_event","climax_play"):
        card = eng.gs.cards_by_uid[uid or target]
        cost = card.cost()
        require(card.zone is p.hand and p.stock.size >= cost, "unpayable")
        moves = [[c.uid,"stock","wr"] for c in list(reversed(p.stock.cards))[:cost]]
        if kind == "play_char" and p.stage[slot].top:
            incumbent = p.stage[slot].top
            if incumbent.markers:
                moves.extend([m.uid,"marker","wr"] for m in reversed(incumbent.markers.cards))
            moves.append([incumbent.uid,slot,"wr"])
        moves.append([card.uid,"hand",{"play_char":slot,"play_event":"effect","climax_play":"climax"}[kind]])
        return moves
    return None


def receipt(r, eng, next_req, planned):
    if planned is None:
        return False
    if r["moves"][:len(planned)] != planned:
        return False
    if r["t"] == "slot_place":
        return bool(planned and r.get("parent") and planned[-1][2] == r["answer"])
    if r["t"] == "choose":
        return _choose_receipt(r)
    if r["t"] == "yesno":
        return _yesno_receipt(r)
    if r["source"] == "teacher":
        return True
    kind, uid, _, slot, dst, _, target, _ = r["selected"]
    if kind == "move":
        p = eng.gs.players[r["seat"]-1]
        return (p.stage[dst].top.uid == uid and
                (p.stage[slot].top.uid if p.stage[slot].top else None) ==
                (planned[1][0] if len(planned)>1 else None))
    if kind == "attack_choice":
        return r["attacks"] == [[uid,slot]]
    if r["t"] == "attack_mode":
        return r["modes"] == [[uid,slot,kind,"Rest"]]
    if kind in ("pass","skip"):
        return next_req is None or next_req["t"] != r["t"] or next_req["p"] != r["seat"]
    return True


@torch.inference_mode()
def collect(job, db, decks, model, *, capture=False):
    """One fresh generator, rule ledger and RNG per job. Both seats use the same policy."""
    seed = job["seed"]
    rows, reasons, rules = [], Counter(), Counter()
    record = dict(job=job, rows=rows, rules=rules, reasons=reasons, training_eligible=False,
                  terminated=False, truncated=False, winner=None, reward=None, actor_rows=[])
    try:
        require(weights(model) == job["weights"] and not model.training
                and digest(model.card_vocab) == job["vocab"], "model identity")
        require(job["seat"] in (1,2) and job["first"] in (1,2) and digest(decks) == job["decks_sha"]
                and job["decisions"] == sorted(arena.LIVE_DECISIONS)
                and job["teacher"] == ["mulligan","end_discard"], "job identity")
        require(job["encoding"] == model.action_encoding == arena.ACTION_ENCODING_VERSION, "encoding")
        require(job.get("feature_schema_version", arena.FEATURE_SCHEMA_V1)
                == getattr(model, "feature_schema_version", arena.FEATURE_SCHEMA_V1), "feature schema")
        require(job.get("policy_arch_version", arena.POLICY_ARCH_FLAT_V1)
                == getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1), "policy arch")
        require(job["engine"] == arena.engine_fingerprint() and job["effects"] ==
                arena.effect_fingerprint(db,decks), "engine identity")
        gs = ObservedState(db,[decks[k] for k in job["decks"]],seed=seed)
        gs.moves = []
        eng = StrictEngine(gs,seed)
        eng.rule_audit = rules
        eng.episode,eng.rows = job["episode"], rows
        record["programs"] = eng.programs
        record["continuous"] = eng.continuous
        modes = []
        eng.attack_observer = lambda *row: modes.append(list(row))
        rng = torch.Generator().manual_seed(seed)
        driver = arena.ArenaDriver(eng,model,rng,record=True,model_decisions=arena.LIVE_DECISIONS)
        game = eng.play_game(first_player=job["first"]-1)
        req = next(game)
        record["initial"] = before = snapshot(gs, record if capture else None)
        record["setup"] = gs.moves[:]
        while req is not None:
            if len(rows) >= 2048:
                reasons["decision limit"] += 1
                break
            r = dict(seq=len(rows), episode=job["episode"], seat=req["p"], t=req["t"], before=before,
                     turn=gs.turn_no, phase=gs.phase)
            rows.append(r)
            if req["t"]=="main_action":
                p = gs.players[req["p"]-1]
                r.update(zones=ec.area(p),stats=ec.attributes(p),
                         attackers=[c.uid for _,c in eng.attackers(p)])
            if capture:
                r["request"] = json.loads(json.dumps(req, default=str))
            r["answer"] = choose(driver,req,r,reasons)
            if req["t"]=="main_action":
                eng.pending_act = None
                a = r["answer"]
                if a["kind"]=="use_act":
                    c = p.stage[a["slot"]].top
                    block = eng.supported_main_act(p,c,a["ability"])
                    require(block is not None and c.uid==a["uid"],"act eligibility")
                    eng.pending_act = dict(offset=r["seq"],index=a["ability"],source=c.uid,
                        ability=next((i for i,b in enumerate(c.card.blocks) if b is block),None),
                        cost=block.arg,activation=block.activation_requirement,limit=block.uses_per_turn,
                        slot=a["slot"],pos=c.pos,markers=c.marker_count,before=ec.area(p),start=len(gs.moves))
            planned = expected(eng,r)
            start, attacks, mode = len(gs.moves), len(eng.attacks), len(modes)
            try:
                req = game.send(r["answer"])
            except StopIteration as stop:
                require(stop.value == gs.winner, "winner mismatch")
                req = None
            before = snapshot(gs)
            r.update(after=before,moves=gs.moves[start:],attacks=eng.attacks[attacks:],modes=modes[mode:])
            r["receipt"] = receipt(r,eng,req,planned)
            if not r["receipt"]:
                reasons["unverified successor: "+r["t"]] += 1
            else:
                validate_row(r,job["episode"],r["seq"])
        ec.settle(eng,rows,reasons)
        ec.review_teachers(record)
        if capture:
            import return_contract
            record["return_diagnostics"] = return_contract.receipts(record, db.get)
        record["final"] = before
        record["terminated"] = bool(req is None and gs.game_over and gs.winner in (0,1))
        record["truncated"] = not record["terminated"] or any("safety limit" in key for key in rules)
        if record["terminated"]:
            record.update(winner=gs.winner+1, reward=1 if gs.winner+1 == job["seat"] else -1)
        if record["truncated"]:
            reasons["truncated"] += 1
        require(weights(model) == job["weights"], "parameter change")
    except Exception as exc:
        record["exception"] = [type(exc).__name__,str(exc)]
        reasons["exception"] += 1
    if rules:
        reasons["unverified rules"] += 1
    actor = [i for i,r in enumerate(rows) if r.get("source") == "model" and r["seat"] == job["seat"]]
    if not actor:
        reasons["empty actor"] += 1
    if record["terminated"] and gs.players[gs.winner].level >= 4:
        reasons["invalid winner"] += 1
    if job.get("kind") != "synthetic":
        reasons["no approved natural plan" if job["frozen"] else "diagnostic only"] += 1
    record.update(status="rejected" if reasons else "synthetic_only",
                  actor_rows=[] if reasons else actor)
    record["seal"] = digest(record)
    return record


def pack(record):
    data = canonical(record)
    return sha256(data).hexdigest(), zlib.compress(data,1)


def unpack(packet):
    expected, payload = packet
    data = zlib.decompress(payload)
    require(sha256(data).hexdigest() == expected, "transport")
    return json.loads(data)


@torch.inference_mode()
def preview(record, job, model, db, decks, entropy_coef, *, checkpoint=None):
    """Only reviewed learner decisions. No optimizer argument or gradient path."""
    indices = review(record, job, model, db, decks, checkpoint=checkpoint)
    decisions = []
    for i in indices:
        row = record["rows"][i]
        decisions.append(arena.Decision(torch.tensor(row["state"]),torch.tensor(row["candidates"]),
                                        row["index"],torch.tensor(row["ids"],dtype=torch.long)))
    episodes = [(record["reward"],decisions)]
    states, candidates, ids, mask, actions, returns = arena.prepare_update_batch(model,episodes)
    logits, values = model(states,candidates,ids)
    require(torch.isfinite(logits).all() and torch.isfinite(values).all(), "nonfinite output")
    categorical = torch.distributions.Categorical(logits=logits.masked_fill(~mask,-torch.inf))
    lp = categorical.log_prob(actions)
    require(torch.allclose(lp, torch.tensor([record["rows"][i]["log_prob"] for i in indices]),
                           atol=1e-5,rtol=1e-5), "batch probability")
    actor = -((returns-values).clamp(-2,2)*lp).mean()
    critic = torch.nn.functional.smooth_l1_loss(values,returns)
    entropy = categorical.entropy().mean()
    total = float(actor + 0.5*critic - entropy_coef*entropy)
    require(math.isfinite(total) and math.isclose(total,arena.diagnostic_loss(model,episodes,False,entropy_coef),
                                                 abs_tol=1e-5), "loss disagreement")
    return dict(actor=float(actor),critic=float(critic),entropy=float(entropy),total=total,
                training_eligible=False)


# ----------------------------------------------------------------------
# Layered-v2 admission (L0 integrity, L1 zero-tolerance unknown rules,
# L2 frozen deterministic auxiliary teacher isolation).
# Never unlocks arena.update() or performs parameter updates.
# ----------------------------------------------------------------------
LAYERED_V2_VERSION = "layered-v2.1"
AUX_TEACHER_DECISIONS = frozenset((
    "mulligan", "end_discard", "yesno", "choose", "slot_place",
    "encore", "multi", "counter", "number", "deck_reorder",
))


def validate_aux_teacher(req, answer, eng=None):
    """Strictly verify non-policy auxiliary teacher legality against engine request."""
    t = req.get("t")
    require(t in AUX_TEACHER_DECISIONS and t not in arena.LIVE_DECISIONS, f"unauthorized aux teacher: {t}")
    if t in ("mulligan", "end_discard"):
        uids = req.get("uids") or []
        require(type(answer) is list and all(type(i) is int and 0 <= i < len(uids) for i in answer)
                and len(set(answer)) == len(answer), f"illegal aux teacher: {t}")
        if t == "end_discard":
            require(len(answer) == req.get("amt"), f"illegal aux teacher: {t}")
        if eng is not None:
            p = eng.gs.players[req["p"] - 1]
            require(uids == [c.uid for c in p.hand.cards], f"aux teacher hand mismatch: {t}")
        return
    if t in ("yesno", "encore"):
        require(type(answer) is bool, f"illegal aux teacher: {t}")
        return
    if t == "choose":
        uids = req.get("uids") or []
        amt = int(req.get("amt") or 1)
        opt = bool(req.get("opt"))
        require(type(answer) is list and all(type(i) is int and 0 <= i < len(uids) for i in answer)
                and len(set(answer)) == len(answer) and len(answer) <= amt, "illegal aux teacher: choose")
        if not opt and uids:
            require(len(answer) == min(amt, len(uids)), "illegal aux teacher: mandatory choose")
        return
    if t == "slot_place":
        slots = req.get("slots") or []
        require(isinstance(answer, str) and answer in slots, "illegal aux teacher: slot_place")
        return
    if t == "multi":
        choices = req.get("choices") or []
        require(type(answer) is list and len(answer) == 1 and type(answer[0]) is int
                and 0 <= answer[0] < len(choices), "illegal aux teacher: multi")
        return
    if t == "counter":
        uids = req.get("uids") or []
        require(type(answer) is list and len(answer) <= 1
                and all(type(i) is int and 0 <= i < len(uids) for i in answer), "illegal aux teacher: counter")
        return
    if t == "number":
        require(type(answer) is int and req["minimum"] <= answer <= req["maximum"], "illegal aux teacher: number")
        return
    if t == "deck_reorder":
        uids = set(req.get("uids") or [])
        require(type(answer) is list, "illegal aux teacher: deck_reorder")
        for pair in answer:
            require(type(pair) is list and len(pair) == 2 and pair[0] != pair[1]
                    and all(type(u) is int and u in uids for u in pair), "illegal aux teacher: deck_reorder")
        return


_REVEAL_PROMPT = "Reveal one more card from the deck?"
_DECK_EFFECT_COMMANDS = frozenset(("RevealUpTo", "RevealExactly", "Brainstorm", "Peek", "PeekTop", "Reveal", "RevealTop"))
_HEX64 = frozenset("0123456789abcdef")


def _is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX64 for c in value)


def admission_fingerprint(db=None, decks=None):
    """Compute the L1/engine/gate audit fingerprint bound to LAYERED_V2_VERSION."""
    payload = {
        "gate_version": LAYERED_V2_VERSION,
        "engine": arena.engine_fingerprint(),
        "training_gate_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "effects_sha256": sha256(Path(effects.__file__).read_bytes()).hexdigest(),
        "rules_sha256": sha256(Path(rules.__file__).read_bytes()).hexdigest(),
        "reveal_window_protocol": "cmd_windows_v2",
    }
    if db is not None and decks is not None:
        payload["effects"] = arena.effect_fingerprint(db, decks)
    return digest(payload)


def trajectory_digest(traj):
    """Compute canonical SHA256 digest over an RLTrajectory's meta and all transitions."""
    m = traj.meta
    h = sha256()
    header = [
        m.episode_id, m.seat, m.model_sha256, m.policy_arch_version,
        m.feature_schema_version, m.seed, m.opponent_id, m.game_result,
        m.category_mix_eps, traj.gamma, traj.lam, traj.use_env_step_discount,
        len(traj.transitions),
    ]
    h.update(canonical(header))
    for tr in traj.transitions:
        require(tr.episode_id == m.episode_id and tr.seat == m.seat
                and tr.feature_schema_version == m.feature_schema_version
                and tr.policy_arch_version == m.policy_arch_version,
                "transition identity mismatch with trajectory meta")
        h.update(canonical([
            tr.episode_id, tr.seat, tr.feature_schema_version, tr.policy_arch_version, tr.to_dict(m)
        ]))
    return h.hexdigest()


def trajectories_digest(trajectories):
    """Compute order-independent canonical SHA256 over a batch of RLTrajectory objects.

    Rejects duplicate episode_id or duplicate seed across trajectories.
    """
    seen_ids = set()
    seen_seeds = set()
    items = []
    for traj in trajectories:
        eid = traj.meta.episode_id
        seed = traj.meta.seed
        require(isinstance(eid, str) and bool(eid) and eid not in seen_ids,
                "duplicate or invalid trajectory episode_id")
        require(type(seed) is int and seed not in seen_seeds,
                "duplicate or invalid trajectory seed")
        seen_ids.add(eid)
        seen_seeds.add(seed)
        items.append([eid, seed, trajectory_digest(traj)])
    items.sort()
    return digest(items)


def validate_ppo_admission_binding(
    *,
    manifest_path,
    audit_manifest_path,
    expected_audit_sha256,
    expected_gate_version=LAYERED_V2_VERSION,
    expected_audit_fingerprint=None,
    expected_episodes=None,
    expected_transitions=None,
    expected_policy_version=None,
    expected_checkpoint_sha256=None,
    expected_trajectories_digest=None,
    model_yesno=False,
    model_choose=False,
    require_identity_fields=False,
):
    """Verify PPO rollout manifest strictly against an independently verified on-disk audit manifest.

    Rejects in-memory dicts, missing audit files, unverified-replay audits, self-certified hashes,
    or trajectory identity/content mismatches.
    """
    require(isinstance(manifest_path, (str, Path)) and Path(manifest_path).is_file(),
            "rollout manifest_path required")
    require(isinstance(audit_manifest_path, (str, Path)) and Path(audit_manifest_path).is_file(),
            "independent audit_manifest_path required")
    require(_is_hex64(expected_audit_sha256), "expected_audit_sha256 required")

    audit_bytes = Path(audit_manifest_path).read_bytes()
    actual_audit_sha = sha256(audit_bytes).hexdigest()
    require(actual_audit_sha == expected_audit_sha256, "independent audit sha256 mismatch")
    audit_manifest = json.loads(audit_bytes.decode("utf-8"))
    require(isinstance(audit_manifest, dict), "invalid audit manifest")
    require(audit_manifest.get("admitted") is True, "audit manifest not admitted")
    require(audit_manifest.get("replay_verified") is True, "audit manifest replay_verified must be True")
    require(audit_manifest.get("gate_version") == expected_gate_version,
            "audit manifest gate_version mismatch")

    exp_afp = admission_fingerprint() if expected_audit_fingerprint is None else expected_audit_fingerprint
    require(_is_hex64(exp_afp) and audit_manifest.get("audit_fingerprint") == exp_afp,
            "audit manifest fingerprint mismatch")
    trusted_manifest_sha = audit_manifest.get("manifest_sha256")
    require(_is_hex64(trusted_manifest_sha), "audit manifest missing manifest_sha256")
    aud_traj_digest = audit_manifest.get("trajectories_digest")
    require(_is_hex64(aud_traj_digest), "audit manifest missing trajectories_digest")
    if expected_trajectories_digest is not None:
        require(_is_hex64(expected_trajectories_digest) and aud_traj_digest == expected_trajectories_digest,
                "trajectories_digest mismatch")

    raw_bytes = Path(manifest_path).read_bytes()
    actual_sha = sha256(raw_bytes).hexdigest()
    require(actual_sha == trusted_manifest_sha, "rollout manifest sha256 mismatch")
    manifest = json.loads(raw_bytes.decode("utf-8"))
    require(isinstance(manifest, dict), "invalid rollout manifest")
    require(type(model_choose) is bool and manifest.get("model_choose", False) is model_choose
            and audit_manifest.get("model_choose", False) is model_choose, "choose admission scope mismatch")
    require(type(model_yesno) is bool and manifest.get("model_yesno", False) is model_yesno
            and audit_manifest.get("model_yesno", False) is model_yesno, "yesno admission scope mismatch")
    require(manifest.get("ppo_admissible") is True, "rollout manifest not ppo_admissible")
    require(manifest.get("gate_version") == expected_gate_version,
            f"admission gate_version mismatch: {manifest.get('gate_version')!r} != {expected_gate_version!r}")
    require(manifest.get("audit_fingerprint") == exp_afp, "admission audit_fingerprint mismatch")
    if "manifest_sha256" in manifest:
        require(manifest["manifest_sha256"] == actual_sha, "embedded manifest_sha256 mismatch")

    aud_eps = audit_manifest.get("episodes")
    aud_trs = audit_manifest.get("transitions")
    man_eps = manifest.get("total_episodes")
    man_trs = manifest.get("total_transitions")
    require(type(aud_eps) is int and aud_eps > 0, "invalid audit episode count")
    require(type(aud_trs) is int and aud_trs > 0, "invalid audit transition count")
    require(type(man_eps) is int and man_eps == aud_eps, "audit episode count mismatch")
    require(type(man_trs) is int and man_trs == aud_trs, "audit transition count mismatch")
    if expected_episodes is not None:
        require(type(expected_episodes) is int and man_eps == expected_episodes,
                "trajectory episode count mismatch")
    if expected_transitions is not None:
        require(type(expected_transitions) is int and man_trs == expected_transitions,
                "trajectory transition count mismatch")
    require(audit_manifest.get("self_certified", False) is False, "self-certified audit manifest rejected")
    if require_identity_fields:
        require(isinstance(expected_policy_version, str) and bool(expected_policy_version),
                "expected_policy_version required")
        require(_is_hex64(expected_checkpoint_sha256), "expected_checkpoint_sha256 required")
        require(audit_manifest.get("self_certified") is False, "explicit self_certified=False required")
    if expected_policy_version is not None:
        require(isinstance(expected_policy_version, str) and bool(expected_policy_version),
                "invalid expected_policy_version")
        require("policy_version" in audit_manifest
                and audit_manifest["policy_version"] == expected_policy_version,
                "audit policy_version mismatch")
        require("policy_version" in manifest
                and manifest["policy_version"] == expected_policy_version,
                "manifest policy_version mismatch")
    if expected_checkpoint_sha256 is not None:
        require(_is_hex64(expected_checkpoint_sha256), "invalid expected_checkpoint_sha256")
        aud_sha = audit_manifest.get("checkpoint_sha256")
        require(_is_hex64(aud_sha) and aud_sha == expected_checkpoint_sha256,
                "audit checkpoint_sha256 mismatch")
        if "parent_checkpoint_sha256" in audit_manifest:
            require(audit_manifest["parent_checkpoint_sha256"] == expected_checkpoint_sha256,
                    "audit parent_checkpoint_sha256 mismatch")
        man_sha = manifest.get("model_sha256")
        require(_is_hex64(man_sha) and man_sha == expected_checkpoint_sha256,
                "manifest model_sha256 mismatch")
        if "checkpoint_sha256" in manifest:
            require(manifest["checkpoint_sha256"] == expected_checkpoint_sha256,
                    "manifest checkpoint_sha256 mismatch")
        if "parent_checkpoint_sha256" in manifest:
            require(manifest["parent_checkpoint_sha256"] == expected_checkpoint_sha256,
                    "manifest parent_checkpoint_sha256 mismatch")
    return {
        "manifest": manifest,
        "audit_manifest": audit_manifest,
        "manifest_sha256": actual_sha,
        "audit_sha256": actual_audit_sha,
    }


def _validate_cmd_windows(tx):
    """Verify contiguous command execution windows match tx['path'] and partition tx['moves']."""
    windows = tx.get("cmd_windows")
    require(isinstance(windows, list), "missing command windows")
    path = tx.get("path", [])
    body = tx.get("body", [])
    require(isinstance(path, list) and isinstance(body, list) and len(windows) == len(path),
            "window path length")
    tx_moves = tx.get("moves", [])
    require(isinstance(tx_moves, list), "invalid tx moves")
    prev_end = 0
    for idx, (w, pc) in enumerate(zip(windows, path)):
        require(type(pc) is int and 0 <= pc < len(body), f"invalid path pc[{idx}]")
        require(isinstance(w, dict) and type(w.get("pc")) is int and w["pc"] == pc, f"window pc[{idx}]")
        start, end = w.get("start"), w.get("end")
        require(type(start) is int and type(end) is int
                and start == prev_end and start <= end <= len(tx_moves), f"window bounds[{idx}]")
        prev_end = end
    if windows:
        require(prev_end == len(tx_moves), "trailing unwindowed moves")
    return windows


def _deck_before_at(tx, windows, start):
    """Replay ordered tx['before']['deck'] through tx['moves'][:start]."""
    init_deck = tx["before"]["deck"]
    require(isinstance(init_deck, list) and all(type(u) is int for u in init_deck)
            and len(set(init_deck)) == len(init_deck), "initial deck")
    deck = list(init_deck)
    shuffled = False
    body = tx["body"]
    for idx, m in enumerate(tx["moves"][:start]):
        require(isinstance(m, list) and len(m) == 3, "move format")
        uid, src, dst = m
        require(type(uid) is int, "move uid")
        if src == "deck":
            require(uid in deck, "prior deck underflow")
            deck.remove(uid)
        elif src is None and dst == "deck":
            owner_pcs = [w["pc"] for w in windows if w["start"] <= idx < w["end"]]
            require(owner_pcs and all(
                body[pc].strip().split()[:1][0] in ("SearchDeck", "Refresh", "PutTheRestIntoTheWaitingRoom", "RevealUpTo")
                for pc in owner_pcs
            ), "unexpected prior deck shuffle")
            shuffled = True
        if dst == "deck" and src is not None:
            require(uid not in deck, "prior deck duplicate")
            deck.append(uid)
    return deck, shuffled


def _verified_post_reveal_draws(tx, windows, w_idx, next_reveal_start, after_seq):
    """Verify and collect exact deck->hand moves from DrawCard/Draw windows immediately following w_idx
    before any subsequent ask request or next RevealUpTo window."""
    body = tx["body"]
    tx_moves = tx["moves"]
    subsequent_reqs = [q for q in tx.get("requests", []) if type(q.get("seq")) is int and q["seq"] > after_seq]
    next_req_pc = subsequent_reqs[0].get("pc") if subsequent_reqs else None

    allowed_draws = []
    for sw in windows[w_idx + 1 :]:
        if sw["start"] >= next_reveal_start:
            break
        sw_pc = sw["pc"]
        if next_req_pc is not None and sw_pc == next_req_pc:
            break
        sw_parts = body[sw_pc].strip().split()
        sw_cmd = sw_parts[0] if sw_parts else ""
        if sw_cmd not in ("DrawCard", "Draw"):
            continue
        max_draw = None
        if len(sw_parts) == 1:
            max_draw = 1
        elif len(sw_parts) >= 2 and sw_parts[1].isdecimal():
            max_draw = int(sw_parts[1])
        sw_deck, sw_shuffled = _deck_before_at(tx, windows, sw["start"])
        sw_draws = []
        for m in tx_moves[sw["start"]:sw["end"]]:
            require(isinstance(m, list) and len(m) == 3 and type(m[0]) is int, "draw move format")
            uid, src, dst = m
            if src == "deck" and dst == "hand":
                if sw_shuffled:
                    require(uid in sw_deck, "draw membership mismatch")
                    sw_deck.remove(uid)
                else:
                    require(sw_deck and sw_deck[-1] == uid, "draw order mismatch")
                    sw_deck.pop()
                sw_draws.append(m)
            elif src == "wr" and dst == "deck":
                sw_shuffled = True
                sw_deck.append(uid)
            elif src is None and dst == "deck":
                sw_shuffled = True
            elif src == "deck":
                if sw_shuffled:
                    require(uid in sw_deck, "draw deck mismatch")
                    sw_deck.remove(uid)
                else:
                    require(sw_deck and sw_deck[-1] == uid, "draw deck mismatch")
                    sw_deck.pop()
        if max_draw is not None:
            require(len(sw_draws) <= max_draw, "draw count exceeded")
        allowed_draws.extend(sw_draws)
    return allowed_draws


def _settled_reveal_cleanup(tx, rows, seq):
    """One confirmed reveal, no target, discard last hand card, then opponent cleanup."""
    row, prev, nxt = rows[seq], rows[seq - 1], rows[seq + 1]
    proof = row["turn_draw"]
    require(seq > 0 and row["phase"] == prev["phase"] == "Encore"
            and prev["turn"] == row["turn"] and prev["after"] == row["before"]
            and prev["episode"] == row["episode"] == tx["episode"]
            and prev["seat"] == row["seat"] == tx["owner"] == tx["source_owner"] == proof["seat"]
            and prev["parent"] == row["parent"] == tx["id"]
            and prev["receipt"] is True and prev["answer"] is True and _yesno_receipt(prev)
            and tx["kind"] == "Auto" and tx["from_auto"] is True and tx["parent"] is None
            and not tx["payment_moves"] and not tx["paid"] and len(tx["requests"]) == 2
            and [q["seq"] for q in tx["requests"]] == [seq - 1, seq],
            "settled reveal origin")
    before = tx["before"]
    deck = before["deck"]
    require(len(deck) >= 3 and len(before["hand"]) == 1, "settled reveal zones")
    reveal, draw, discard = deck[-1], deck[-2], before["hand"][0]
    require(len({reveal, draw, discard}) == 3 and proof["before"] == [] and proof["top"] == draw
            and canonical(tx["after"]) == canonical(dict(before, deck=deck[:-1], hand=[],
                                                        wr=before["wr"] + [reveal, discard])),
            "settled reveal result")
    moves = [[reveal, "deck", "effect"], [reveal, "effect", "wr"], [discard, "hand", "wr"]]
    require(canonical(tx["moves"]) == canonical(moves) and canonical(prev["moves"]) == canonical(moves[:1]),
            "settled reveal moves")
    owners = [(tx["body"][w["pc"]].split()[0], w["start"], w["end"])
              for w in _validate_cmd_windows(tx) if w["end"] > w["start"]]
    require(owners == [("RevealUpTo", 0, 1), ("PutTheRestIntoTheWaitingRoom", 1, 2), ("Discard", 2, 3)],
            "settled reveal commands")
    plays = [(w, m) for w in rows[:seq] if w["turn"] == row["turn"]
             for m in w["moves"] if "climax" in m[1:]]
    require(len(plays) == 1, "settled reveal cleanup count")
    play, move = plays[0]
    uid = move[0]
    if play["source"] == "model":
        # Self-play uses the same policy on both seats. Bind the exact
        # selected climax instance to the prior hand -> climax receipt.
        idx, menu, mask = play.get("index"), play.get("menu"), play.get("mask")
        expected = ["climax_play", None, None, None, None, None, uid, 1]
        require((play.get("seat_role"), row.get("seat_role")) in
                (("opponent_model", "learner"), ("learner", "opponent_model"))
                and type(idx) is int and isinstance(menu, list) and isinstance(mask, list)
                and 0 <= idx < len(menu) == len(mask) and mask[idx] is True
                and canonical(menu[idx]) == canonical(play.get("selected")) == canonical(expected)
                and canonical(play.get("answer")) == canonical([idx]),
                "settled reveal selfplay climax")
    else:
        require(play["source"] == "opponent", "settled reveal opponent")
    require(play["episode"] == row["episode"] and play["seat"] == 3 - row["seat"]
            and play["phase"] == "Climax" and play["t"] == "climax_play"
            and play["receipt"] is True
            and type(uid) is int and uid not in deck and uid != discard and move == [uid, "hand", "climax"]
            and canonical(row["moves"]) == canonical(moves[1:] + [[uid, "climax", "wr"], [draw, "deck", "hand"]])
            and canonical(nxt["menu"]) == canonical([["clock", None, None, None, None, None, draw, 1],
                                                     ["skip", None, None, None, None, None, None, 0]])
            and canonical(nxt["mask"]) == canonical([True, True]), "settled reveal draw")


def _last_card_refresh(tx, rows, seq):
    """Declined root Auto, own Encore exits, opponent climax cleanup, draw and one refresh."""
    row, nxt = rows[seq], rows[seq + 1]
    proof = row["turn_draw"]
    refresh = proof["refresh"]
    before = tx["after"]
    hand, wr, clock = before["hand"], before["wr"], before["clock"]
    top = proof["top"]
    require(row["phase"] == "Encore" and row["seat"] == tx["owner"] == tx["source_owner"] == proof["seat"]
            and tx["episode"] == row["episode"] and row["parent"] == tx["id"]
            and tx["kind"] == "Auto" and tx["from_auto"] is True and tx["parent"] is None
            and not tx["moves"] and not tx["paid"] and not tx["payment_moves"]
            and tx["requests"][0]["seq"] == seq and tx["before"] == before,
            "refresh root")
    ids = hand + wr + clock + [top]
    require(all(type(i) is int for i in ids) and len(set(ids)) == len(ids)
            and before["deck"] == [top] and len(wr) > 1 and len(clock) < 6
            and proof["before"] == hand and proof["after"] == hand + [top], "refresh zones")
    plays = [(p, m) for p in rows[:seq] if p["turn"] == row["turn"]
             for m in p["moves"] if "climax" in m[1:]]
    require(len(plays) == 1, "refresh cleanup count")
    play, move = plays[0]
    uid = move[0]
    require(type(uid) is int and uid not in ids and move == [uid, "hand", "climax"]
            and play["seat"] == 3 - row["seat"] and play["episode"] == row["episode"]
            and play["phase"] == "Climax" and play["t"] == "climax_play"
            and play["receipt"] is True and play["source"] in ("opponent", "model")
            and (play["source"] == "opponent" or play["selected"][6] == uid), "refresh origin")
    # Reconstruct shuffle on a private RNG. The full replay binds its state to the game seed.
    rng = random.Random(0)
    version, state, gauss = refresh["rng"]
    require(version == 3 and len(state) == 625 and gauss is None
            and all(type(i) is int and 0 <= i < 2**32 for i in state)
            and state[-1] <= 624, "refresh rng")
    rng.setstate((version, tuple(state), gauss))
    # Encore withdraws reversed characters in stage order before End clears
    # the opposing climax. Bind each instance to our stage and the refresh
    # input. Full replay additionally verifies the reverse state and triggers.
    start = proof["start"]
    require(type(start) is int and 1 <= start <= 1 + len(arena.STAGE_ORDER), "refresh prefix")
    exits = row["moves"][:start - 1]
    retired, previous = [], -1
    for card, slot, dst in exits:
        require(type(card) is int and card not in ids and card not in retired and card != uid
                and slot in arena.STAGE_ORDER and arena.STAGE_ORDER.index(slot) > previous
                and before.get(slot) == [card] and dst == "wr", "refresh encore exit")
        previous = arena.STAGE_ORDER.index(slot)
        retired.append(card)
    wr = wr + retired
    shuffled = wr.copy()
    rng.shuffle(shuffled)
    penalty = shuffled.pop()
    moves = [[top, "deck", "hand"]] + [[i, None, "deck"] for i in wr] + [[penalty, "deck", "clock"]]
    require(len(exits) == start - 1 and canonical(proof["moves"]) == canonical(moves)
            and canonical(row["moves"]) == canonical(exits + [[uid, "climax", "wr"]] + moves)
            and canonical(refresh["deck"]) == canonical(shuffled) and refresh["wr"] == []
            and canonical(refresh["clock"]) == canonical(clock + [penalty]), "refresh result")
    menu = [["clock", None, None, None, None, None, i, 1] for i in hand + [top]]
    menu.append(["skip", None, None, None, None, None, None, 0])
    require(canonical(nxt["menu"]) == canonical(menu)
            and canonical(nxt["mask"]) == canonical([True] * len(menu)), "refresh clock options")


def _silent_clock_main(tx, rows, seq):
    """Narrow non-refresh Encore decline followed by a lethal Clock skip."""
    row, nxt = rows[seq:seq + 2]
    proof, zones = row["turn_draw"], tx["after"]
    seat = proof["seat"]
    require(row["phase"] == "Encore" and tx["kind"] == "Auto" and tx["from_auto"] is True
            and tx["parent"] is None and not tx["moves"] and not tx["paid"] and not tx["payment_moves"]
            and tx["before"] == zones and tx["owner"] == tx["source_owner"] == row["seat"] == seat
            and tx["requests"][0]["seq"] == seq and tx["episode"] == row["episode"]
            and tx["id"] == row["parent"] and "refresh" not in proof, "silent clock origin")
    level, clock, remaining = len(zones["level"]), len(zones["clock"]), len(zones["deck"]) - 1
    require(level == rules.MAX_LEVEL and remaining > 0 and (clock == 6 or (clock == 5 and remaining <= 2))
            and zones["deck"][-1] == proof["top"] and zones["hand"] == proof["before"],
            "silent clock lethal boundary")
    # Only withdrawals of own characters and witnessed opposing climax cleanup
    # may precede the single draw. Do not allow mutations of the checked zones.
    exited, retired, climax = set(), [], []
    for uid, src, dst in row["moves"][:-1]:
        require(type(uid) is int and uid not in exited and dst == "wr", "silent clock cleanup")
        exited.add(uid)
        if src == "climax":
            plays = [w for w in rows[:seq] if w["turn"] == row["turn"]
                     and w["t"] == "climax_play" and w["seat"] == 3 - seat and w["receipt"] is True
                     and [uid, "hand", "climax"] in w["moves"]]
            require(len(plays) == 1 and not climax, "silent clock climax")
            climax.append(uid)
        else:
            require(src in arena.STAGE_ORDER and zones[src] == [uid], "silent clock exit")
            retired.append(uid)
    evidence = proof["silent_clock"]
    layout, turn, number, phase, winner = evidence
    require(phase == "Clock" and turn == seat - 1 and number == proof["turn"] and winner is None
            and digest(evidence) == proof["clock"]
            and digest([layout, turn, number, "Main", winner]) == row["after"]
            and nxt["phase"] == "Main" and nxt["t"] == "main_action", "silent clock phase")
    waiting = [[c[0] for c in cards] for name, cards in layout if name == "wr"]
    require(len(waiting) == 2 and waiting[seat - 1] == zones["wr"] + retired
            and (not climax or waiting[2 - seat][-1:] == climax), "silent clock cleanup zones")
    for zone, expected in (("deck", zones["deck"][:-1]), ("hand", proof["after"]),
                           ("level", zones["level"]), ("clock", zones["clock"])):
        copies = [cards for name, cards in layout if name == zone]
        require(len(copies) == 2 and [card[0] for card in copies[seat - 1]] == expected,
                "silent clock zones")


def _verify_encore_climax_cleanup(rows, seq, row, forbidden_uids):
    """Return proven end-of-turn Climax cleanup moves ([] if proven empty, [[uid, 'climax', 'wr']] if played)."""
    plays = [(w, m) for w in rows[:seq] if w["turn"] == row["turn"]
             for m in w["moves"] if "climax" in m[1:]]
    if not plays:
        _empty_climax_before_encore(rows, seq)
        return []
    require(len(plays) in (1, 2), "encore cleanup count")
    play, move = plays[0]
    uid = move[0]
    if play["source"] == "model":
        idx, menu, mask = play.get("index"), play.get("menu"), play.get("mask")
        expected = ["climax_play", None, None, None, None, None, uid, 1]
        pair_roles = (play.get("seat_role"), row.get("seat_role"))
        allowed_role = (
            pair_roles in (("opponent_model", "learner"), ("learner", "opponent_model"))
            or (pair_roles == ("learner", None) and row.get("source") == "opponent")
        )
        require(allowed_role
                and type(idx) is int and isinstance(menu, list) and isinstance(mask, list)
                and 0 <= idx < len(menu) == len(mask) and mask[idx] is True
                and canonical(menu[idx]) == canonical(play.get("selected")) == canonical(expected)
                and canonical(play.get("answer")) == canonical([idx]),
                "encore selfplay climax")
    else:
        require(play["source"] == "opponent", "encore opponent climax")
    require(play["episode"] == row["episode"] and play["seat"] == 3 - row["seat"]
            and play["phase"] == "Climax" and play["t"] == "climax_play"
            and play["receipt"] is True
            and type(uid) is int and uid not in forbidden_uids
            and move == [uid, "hand", "climax"],
            "encore cleanup origin")
    if len(plays) == 2:
        clear_row, clear_move = plays[1]
        require(clear_row["episode"] == row["episode"]
                and clear_row["turn"] == row["turn"]
                and type(clear_row["seq"]) is int
                and clear_row["seq"] > play["seq"]
                and clear_row["seat"] == play["seat"]
                and clear_row["receipt"] is True
                and isinstance(clear_move, list) and len(clear_move) == 3
                and clear_move[0] == uid
                and clear_move[1] == "climax"
                and clear_move[2] in ("wr", "hand", "stock", "memory", "deck"),
                "encore cleanup early exit")
        return []
    return [[uid, "climax", "wr"]]


def _verify_paid_discard_cost(tx, q_pay, prev, pay_moves):
    """Strictly bind PayCost Discard <N> <filter> command, request identity, bool paid flag, and move count."""
    paid = tx.get("paid")
    require(type(paid) is list and len(paid) == 1 and paid[0] is True, "paid cost bool flag")
    cmd = tx["body"][q_pay["pc"]].strip()
    parts = cmd.split()
    require(len(parts) >= 4 and parts[0] == "PayCost" and parts[1] == "Discard"
            and parts[2].isdecimal() and int(parts[2]) >= 1,
            "paid discard command")
    req_count = int(parts[2])
    expected_meta = "Pay " + " ".join(parts[1:]) + "?"
    require(len(pay_moves) == req_count, "paid discard count")
    require(q_pay.get("source") == tx["source"] and q_pay.get("meta") == expected_meta,
            "paid discard request identity")
    prev_inp = prev.get("effect_input") or {}
    require(prev_inp.get("parent") == tx["id"]
            and prev_inp.get("source_uid") == tx["source"]
            and prev_inp.get("pc") == q_pay["pc"]
            and prev_inp.get("meta") == expected_meta
            and prev_inp.get("seat") == tx["owner"]
            and prev_inp.get("t") == "yesno",
            "paid discard effect_input")
    prev_req = prev.get("yesno_request") or {}
    require(prev_req.get("meta") == expected_meta, "paid discard prompt meta")


def _verify_owner_uid_space(seat, before, after):
    """Verify before/after zone UIDs are distinct strict ints within the owner's 50-card UID range."""
    lo = 1 if seat == 1 else 51
    hi = lo + 50
    b_ids = [uid for zone in before.values() for uid in zone]
    a_ids = [uid for zone in after.values() for uid in zone]
    require(all(type(u) is int and lo <= u < hi for u in b_ids) and len(b_ids) == len(set(b_ids))
            and all(type(u) is int and lo <= u < hi for u in a_ids) and len(a_ids) == len(set(a_ids))
            and set(b_ids) == set(a_ids),
            "owner card identity")
    return b_ids


def _paid_decline_encore_cleanup(tx, rows, seq):
    """Paid root Auto in Encore where PayCost succeeded and RevealUpTo was declined before next-turn draw."""
    require(seq > 0 and seq + 1 < len(rows), "paid decline bounds")
    row, prev, nxt = rows[seq], rows[seq - 1], rows[seq + 1]
    require("turn_draw" in row, "paid decline missing turn_draw")
    proof = row["turn_draw"]
    seat, turn = row["seat"], row["turn"]
    require(type(seat) is int and seat in (1, 2) and type(turn) is int
            and prev["phase"] == row["phase"] == "Encore" and prev["turn"] == turn
            and prev["seq"] == seq - 1 and row["seq"] == seq and nxt["seq"] == seq + 1
            and prev["episode"] == row["episode"] == nxt["episode"] == tx["episode"]
            and prev["seat"] == seat == tx["owner"] == tx["source_owner"] == proof["seat"]
            and prev["after"] == row["before"] and row["after"] and row["after"] == nxt["before"]
            and prev["parent"] == row["parent"] == tx["id"]
            and prev["receipt"] is True and prev["answer"] is True and _yesno_receipt(prev)
            and row["receipt"] is True and row["answer"] is False and _yesno_receipt(row)
            and tx["kind"] == "Auto" and tx["from_auto"] is True and tx["parent"] is None
            and not tx["children"] and tx["returned"] is True
            and not tx["payment_moves"]
            and len(tx["requests"]) == 2 and [q["seq"] for q in tx["requests"]] == [seq - 1, seq],
            "paid decline origin")
    q_pay, q_rev = tx["requests"]
    require(q_pay["t"] == "yesno" and q_pay["answer"] is True
            and q_pay["seat"] == seat and q_pay["tx"] == tx["id"]
            and q_rev["t"] == "yesno" and q_rev["answer"] is False
            and q_rev["meta"] == _REVEAL_PROMPT and q_rev["seat"] == seat and q_rev["tx"] == tx["id"]
            and tx["body"][q_rev["pc"]].strip().startswith("RevealUpTo Deck "),
            "paid decline requests")
    windows = _validate_cmd_windows(tx)
    moved = [(w["pc"], tx["moves"][w["start"]:w["end"]]) for w in windows if w["end"] > w["start"]]
    require(len(moved) == 1 and moved[0][0] == q_pay["pc"], "paid decline windows")
    pay_moves = moved[0][1]
    _verify_paid_discard_cost(tx, q_pay, prev, pay_moves)
    require(pay_moves and canonical(tx["moves"]) == canonical(pay_moves)
            and canonical(prev["moves"]) == canonical(pay_moves),
            "paid decline payment moves")
    before, after = tx["before"], tx["after"]
    b_ids = _verify_owner_uid_space(seat, before, after)
    pay_uids = [m[0] for m in pay_moves]
    require(all(m[1:] == ["hand", "wr"] and type(m[0]) is int and m[0] in before["hand"] for m in pay_moves)
            and len(set(pay_uids)) == len(pay_uids),
            "paid decline payment zone")
    expected_hand = [u for u in before["hand"] if u not in pay_uids]
    require(canonical(after) == canonical(dict(before, hand=expected_hand, wr=before["wr"] + pay_uids)),
            "paid decline zones")
    deck = after["deck"]
    require(len(deck) >= 2 and type(deck[-1]) is int and deck[-1] not in expected_hand,
            "paid decline deck")
    draw_uid = deck[-1]
    require(canonical(proof["before"]) == canonical(expected_hand) and proof["top"] == draw_uid,
            "paid decline proof")
    cx_moves = _verify_encore_climax_cleanup(rows, seq, row, set(b_ids))
    require(canonical(row["moves"]) == canonical(cx_moves + [[draw_uid, "deck", "hand"]]),
            "paid decline row moves")
    clock_hand = expected_hand + [draw_uid]
    menu = [["clock", None, None, None, None, None, u, 1] for u in clock_hand]
    menu.append(["skip", None, None, None, None, None, None, 0])
    require(canonical(nxt["menu"]) == canonical(menu)
            and canonical(nxt["mask"]) == canonical([True] * len(menu)),
            "paid decline clock menu")


def _decline_draw_suffix(tx, rows, seq):
    """Verify the next Draw phase separately from the declined prompt."""
    row, nxt = rows[seq], rows[seq + 1]
    require("turn_draw" in row, "declined reveal missing turn_draw")
    proof = row["turn_draw"]
    require(row["phase"] in ("Attack", "Encore") and row["answer"] is False
            and row["receipt"] is True and _yesno_receipt(row)
            and tx["returned"] is True and not tx["children"], "declined reveal boundary")
    if tx["moves"] and len(tx["requests"]) == 2:
        paid = tx.get("paid")
        if type(paid) is list and len(paid) == 1 and paid[0] is True:
            _paid_decline_encore_cleanup(tx, rows, seq)
        else:
            _settled_reveal_cleanup(tx, rows, seq)
    else:
        require(tx["moves"] == [] and len(tx["requests"]) == 1, "declined reveal boundary")
    require(nxt["episode"] == row["episode"] and nxt["seq"] == seq + 1
            and nxt["turn"] == row["turn"] + 1 == proof["turn"]
            and nxt["seat"] == proof["seat"] and row["after"] == nxt["before"]
            and nxt["receipt"] is True, "declined reveal successor")
    if "silent_clock" in proof:
        _silent_clock_main(tx, rows, seq)
    else:
        require(nxt["phase"] == "Clock" and nxt["t"] == "clock" and row["after"] == proof["clock"],
                "declined reveal successor")
    if "refresh" in proof or (tx.get("after", {}).get("deck") == [proof["top"]]):
        require("refresh" in proof, "missing refresh")
        _last_card_refresh(tx, rows, seq)
        return
    uid = proof["top"]
    draw = [[uid, "deck", "hand"]]
    require(type(uid) is int and uid not in proof["before"] and proof["after"] == proof["before"] + [uid]
            and canonical(proof["moves"]) == canonical(draw)
            and canonical(row["moves"][-1:]) == canonical(draw)
            and sum(m[1:] == ["deck", "hand"] for m in row["moves"]) == 1
            and proof["start"] == len(row["moves"]) - 1,
            "declined reveal draw")


def _attack_cross_turn_draw(tx, rows, seq):
    """Accepted Attack-phase final RevealUpTo with zero post-reveal draws that advances directly to opponent Draw."""
    row, nxt = rows[seq:seq + 2]
    proof = row["turn_draw"]
    owner, seat = tx["owner"], proof["seat"]
    meta = (row.get("yesno_request") or row.get("effect_input") or {}).get("meta")
    require(type(owner) is int and owner in (1, 2) and type(seat) is int and seat == 3 - owner
            and row["phase"] == "Attack" and row["seat"] == owner == tx["source_owner"]
            and tx["kind"] == "Auto" and tx["from_auto"] is True and tx["parent"] is None
            and tx["returned"] is True and not tx["children"]
            and not any(m[1:] == ["deck", "hand"] for m in tx["moves"])
            and row["episode"] == tx["episode"] == nxt["episode"] and row["parent"] == tx["id"]
            and row["answer"] is True and row["receipt"] is True
            and (row.get("yesno_request") is None or _yesno_receipt(row))
            and meta == _REVEAL_PROMPT and row["seq"] == seq
            and any(r.get("seq") == seq and r.get("answer") is True and r.get("seat") == owner
                    for r in tx["requests"]),
            "attack cross draw origin")
    turn = row["turn"] + 1
    top = proof["top"]
    draw = [[top, "deck", "hand"]]
    require(type(top) is int and type(proof["start"]) is int
            and proof["start"] == len(row["moves"]) - 1
            and len(proof["prior_deck"]) > 1 and "refresh" not in proof
            and isinstance(proof["before"], list)
            and top not in proof["before"]
            and canonical(proof["after"]) == canonical(proof["before"] + [top])
            and canonical(proof["moves"]) == canonical(draw)
            and canonical(row["moves"][-1:]) == canonical(draw)
            and sum(m[1:] == ["deck", "hand"] for m in row["moves"]) == 1,
            "attack cross draw moves")
    layout = proof["draw_layout"]
    require(proof["turn"] == turn == nxt["turn"] and nxt["seat"] == seat and nxt["seq"] == seq + 1
            and nxt["receipt"] is True and row["after"] == nxt["before"]
            and "silent_clock" not in proof
            and nxt["t"] == "clock" and nxt["phase"] == "Clock"
            and digest([layout, seat - 1, turn, "Clock", None]) == proof["clock"] == row["after"],
            "attack cross draw clock")
    cards = [c[0] for _, zone in layout for c in zone]
    require(len(cards) == len(set(cards)) == 100 and all(type(i) is int for i in cards),
            "attack cross draw identity")
    for zone in ("deck", "hand"):
        copies = [[c[0] for c in items] for name, items in layout if name == zone]
        require(len(copies) == 2, "attack cross draw zones")
        if zone == "deck":
            require(copies[seat - 1] + [top] == proof["prior_deck"], "attack cross draw deck")
        if zone == "hand":
            require(canonical(copies[seat - 1]) == canonical(proof["after"]), "attack cross draw hand")
    menu = [["clock", None, None, None, None, None, uid, 1] for uid in proof["after"]]
    menu.append(["skip", None, None, None, None, None, None, 0])
    require(canonical(nxt["menu"]) == canonical(menu)
            and canonical(nxt["mask"]) == canonical([True] * len(menu)), "attack cross draw menu")


def _is_opponent_row(row) -> bool:
    """True only for pure non-model heuristic opponent rows without model receipt fields."""
    return (
        isinstance(row, dict)
        and row.get("source") == "opponent"
        and row.get("seat_role") is None
        and not any(k in row for k in ("yesno_request", "yesno_return", "menu", "mask", "selected", "index"))
    )


def _cross_seat_draw(tx, rows, seq):
    """Accepted last reveal refreshes its owner. Only the other player draws."""
    row, nxt = rows[seq:seq + 2]
    proof = row["turn_draw"]
    owner, seat = tx["owner"], proof["seat"]
    reqs = tx.get("requests") or []
    is_opp_row = _is_opponent_row(row)
    require(type(owner) is int and owner in (1, 2) and type(seat) is int and seat == 3 - owner
            and row["phase"] == "Encore" and row["seat"] == owner == tx["source_owner"]
            and tx["kind"] == "Auto" and tx["from_auto"] is True and tx["parent"] is None
            and tx["returned"] is True and not tx["children"] and not tx["paid"] and not tx["payment_moves"]
            and row["episode"] == tx["episode"] == nxt["episode"] and row["parent"] == tx["id"]
            and len(reqs) >= 1 and reqs[-1].get("seq") == seq
            and all(type(q.get("seq")) is int and q.get("t") == "yesno"
                    and q.get("meta") == _REVEAL_PROMPT and q.get("answer") is True
                    and q.get("seat") == owner for q in reqs)
            and [q["seq"] for q in reqs] == list(range(seq - len(reqs) + 1, seq + 1))
            and row["answer"] is True and row["receipt"] is True
            and (is_opp_row or _yesno_receipt(row)),
            "cross draw origin")
    before, after = tx["before"], tx["after"]
    deck_b = before["deck"]
    require(isinstance(deck_b, list) and len(deck_b) >= len(reqs)
            and all(type(u) is int for u in deck_b) and len(set(deck_b)) == len(deck_b),
            "cross reveal answer")
    if not is_opp_row:
        require(row["yesno_request"]["meta"] == _REVEAL_PROMPT and row["seq"] == seq,
                "cross reveal answer")
    rev_uids = list(reversed(deck_b[-len(reqs):]))
    expected_rev = [[u, "deck", "effect"] for u in rev_uids]
    expected_wr = [[u, "effect", "wr"] for u in reversed(rev_uids)]
    if len(deck_b) == len(reqs):
        pool = before["wr"] + list(reversed(rev_uids))
        require(len(pool) > 1 and len(before["clock"]) < 6
                and len(set(pool)) == len(pool)
                and all(type(i) is int for i in pool), "cross refresh pool")
        penalty = after["clock"][-1]
        expected = expected_rev + expected_wr + [[i, None, "deck"] for i in pool] + [[penalty, "deck", "clock"]]
        expected_hand = list(before["hand"])
        expected_after_wr = []
        if len(tx["moves"]) == len(expected) + 1 and tx["moves"][-1][1:] == ["hand", "wr"]:
            # A singleton mandatory discard has no intervening prompt. Bind both windows.
            discarded = before["hand"]
            windows = _validate_cmd_windows(tx)
            require(len(discarded) == 1 and type(discarded[0]) is int and discarded[0] not in pool
                    and len(windows) >= 2 and tx["body"][windows[-2]["pc"]] == "PutTheRestIntoTheWaitingRoom"
                    and windows[-2]["start"] == len(rev_uids) and windows[-2]["end"] == len(expected)
                    and tx["body"][windows[-1]["pc"]] == "Discard 1 Any"
                    and windows[-1]["pc"] == windows[-2]["pc"] + 1
                    and windows[-1]["end"] == len(expected) + 1, "cross forced discard")
            expected.append([discarded[0], "hand", "wr"])
            expected_hand = []
            expected_after_wr = list(discarded)
        require(canonical(tx["moves"]) == canonical(expected)
                and sorted(after["deck"] + [penalty]) == sorted(pool)
                and canonical(after) == canonical(dict(before, deck=after["deck"], wr=expected_after_wr,
                                                       hand=expected_hand, clock=before["clock"] + [penalty])),
                "cross refresh")
        owner_uids = set(pool)
    else:
        expected = expected_rev + expected_wr
        expected_after_wr = list(before["wr"]) + list(reversed(rev_uids))
        require(canonical(tx["moves"]) == canonical(expected)
                and canonical(after) == canonical(dict(before, deck=deck_b[:-len(reqs)], wr=expected_after_wr)),
                "cross refresh")
        owner_uids = set(deck_b) | set(before["wr"])
    turn = row["turn"] + 1
    top = proof["top"]
    draw = [[top, "deck", "hand"]]
    row_tx_tail = expected[len(rev_uids) - 1:]
    # Check active-player Climax cleanup (if owner played a Climax on this turn)
    cx_plays = [(w, m) for w in rows[:seq] if w["turn"] == row["turn"]
                for m in w["moves"] if "climax" in m[1:]]
    cx_moves = []
    if cx_plays:
        require(len(cx_plays) in (1, 2), "cross climax count")
        cp, cm = cx_plays[0]
        cuid = cm[0]
        require(cp["episode"] == row["episode"] and cp["seat"] == owner and cp["phase"] == "Climax"
                and cp["t"] == "climax_play" and cp["receipt"] is True
                and type(cuid) is int and cuid not in owner_uids and cm == [cuid, "hand", "climax"],
                "cross climax origin")
        if len(cx_plays) == 2:
            clear_row, clear_move = cx_plays[1]
            require(clear_row["episode"] == row["episode"] and clear_row["turn"] == row["turn"]
                    and type(clear_row["seq"]) is int and clear_row["seq"] > cp["seq"]
                    and clear_row["seat"] == owner and clear_row["receipt"] is True
                    and isinstance(clear_move, list) and len(clear_move) == 3
                    and clear_move[0] == cuid and clear_move[1] == "climax"
                    and clear_move[2] in ("wr", "hand", "stock", "memory", "deck"),
                    "cross climax early exit")
        else:
            cx_moves = [[cuid, "climax", "wr"]]
    rmoves = row["moves"]
    end_suffix = cx_moves + draw
    require(len(rmoves) >= len(row_tx_tail) + len(end_suffix)
            and canonical(rmoves[:len(row_tx_tail)]) == canonical(row_tx_tail)
            and canonical(rmoves[-len(end_suffix):]) == canonical(end_suffix),
            "cross draw moves")
    mid_cleanups = rmoves[len(row_tx_tail):-len(end_suffix)]
    owner_stage_wr = []
    seat_stage_wr = []
    seen_stage = set()
    for m in mid_cleanups:
        require(isinstance(m, list) and len(m) == 3 and type(m[0]) is int
                and m[1] in ("left", "mid", "right") and m[2] == "wr",
                "cross draw moves")
        u, slot = m[0], m[1]
        if after.get(slot) == [u]:
            require((owner, slot) not in seen_stage, "cross draw moves")
            seen_stage.add((owner, slot))
            owner_stage_wr.append(u)
        else:
            require((seat, slot) not in seen_stage, "cross draw moves")
            seen_stage.add((seat, slot))
            seat_stage_wr.append((u, slot))
    require(type(top) is int and type(proof["start"]) is int
            and proof["start"] == len(rmoves) - 1
            and top not in owner_uids and len(proof["prior_deck"]) > 1 and "refresh" not in proof
            and isinstance(proof["before"], list)
            and canonical(proof["after"]) == canonical(proof["before"] + [top])
            and canonical(proof["moves"]) == canonical(draw), "cross draw moves")
    layout = proof["draw_layout"]
    require(proof["turn"] == turn == nxt["turn"] and nxt["seat"] == seat and nxt["seq"] == seq + 1
            and nxt["t"] == "clock" and nxt["phase"] == "Clock" and nxt["receipt"] is True
            and digest([layout, seat - 1, turn, "Clock", None]) == proof["clock"] == row["after"] == nxt["before"],
            "cross draw successor")
    cards = [c[0] for _, zone in layout for c in zone]
    require(len(cards) == len(set(cards)) == 100 and all(type(i) is int for i in cards),
            "cross draw identity")
    for zone in ("deck", "hand", "wr", "clock", "level", "stock"):
        copies = [[c[0] for c in items] for name, items in layout if name == zone]
        expected_owner = after[zone] + (owner_stage_wr + [m[0] for m in cx_moves] if zone == "wr" else [])
        require(len(copies) == 2 and copies[owner - 1] == expected_owner, "cross owner zones")
        if zone == "wr" and seat_stage_wr:
            for su, sslot in seat_stage_wr:
                last_zone = None
                for prior in rows[:seq]:
                    for pm in prior.get("moves") or ():
                        if isinstance(pm, list) and len(pm) == 3 and pm[0] == su:
                            last_zone = pm[2]
                slot_copies = [[c[0] for c in items] for name, items in layout if name == sslot]
                require(su in copies[seat - 1] and last_zone == sslot
                        and (not slot_copies or (len(slot_copies) == 2 and slot_copies[seat - 1] == [])),
                        "cross owner zones")
        if zone == "deck":
            require(copies[seat - 1] + [top] == proof["prior_deck"], "cross draw deck")
        if zone == "hand":
            require(canonical(copies[seat - 1]) == canonical(proof["after"]), "cross draw hand")
    menu = [["clock", None, None, None, None, None, uid, 1] for uid in proof["after"]]
    menu.append(["skip", None, None, None, None, None, None, 0])
    require(canonical(nxt["menu"]) == canonical(menu)
            and canonical(nxt["mask"]) == canonical([True] * len(menu)), "cross draw menu")


def _empty_climax_before_encore(rows, seq):
    """Prove an empty zone across a main pass -> attack without a Climax prompt."""
    row = rows[seq]
    turn, active = row["turn"], 3 - row["seat"]
    pending = set()
    for i, prior in enumerate(rows[:seq]):
        require(type(prior.get("seq")) is int and prior["seq"] == i
                and prior["episode"] == row["episode"]
                and prior["receipt"] is True and prior["after"]
                and prior["after"] == rows[i + 1]["before"]
                and type(prior["turn"]) is int and prior["turn"] <= turn
                and (not i or rows[i - 1]["turn"] <= prior["turn"]),
                "decision cleanup history")
        for uid, src, dst in prior["moves"]:
            if "climax" not in (src, dst):
                continue
            require(type(uid) is int and src != dst and prior["turn"] < turn,
                    "decision cleanup history")
            if dst == "climax":
                require(uid not in pending, "duplicate climax entry")
                pending.add(uid)
            else:
                require(uid in pending, "unmatched climax exit")
                pending.remove(uid)
    require(not pending and row["seq"] == seq, "unclosed climax")
    current = [r for r in rows[:seq] if r["turn"] == turn]
    main = [r for r in current if r["phase"] == "Main" and r["t"] == "main_action"]
    cx_rows = [r for r in current if r["phase"] == "Climax" or r["t"] == "climax_play"]
    require(bool(main), "decision cleanup count")
    last = main[-1]
    if cx_rows:
        require([r["seq"] for r in cx_rows] == list(range(last["seq"] + 1, last["seq"] + 1 + len(cx_rows)))
                and all(r["phase"] == "Climax" and r["receipt"] is True
                        and not any("climax" in m[1:] for m in r["moves"]) for r in cx_rows),
                "decision cleanup count")
        for cr in cx_rows:
            if cr["t"] == "climax_play":
                require(cr["seat"] == active and cr["moves"] == [], "decision cleanup count")
                if cr.get("source") == "model":
                    ci = cr["index"]
                    require(type(ci) is int and 0 <= ci < len(cr["menu"])
                            and cr["mask"][ci] is True and cr["selected"][0] == "skip",
                            "decision cleanup count")
                else:
                    require(cr.get("source") == "opponent" and cr.get("answer") == [],
                            "decision cleanup count")
        attack = rows[cx_rows[-1]["seq"] + 1]
    else:
        attack = rows[last["seq"] + 1]
    if last.get("source") == "opponent" and last.get("seat_role") is None and "index" not in last:
        require(canonical(last.get("answer")) == canonical({"kind": "pass"}),
                "decision cleanup transition")
    else:
        i = last["index"]
        require(type(i) is int and 0 <= i < len(last["menu"])
                and last["mask"][i] is True and last["selected"][0] == "pass"
                and canonical(last["selected"]) == canonical(last["menu"][i]),
                "decision cleanup transition")
    require(last["seat"] == active
            and attack["turn"] == turn and attack["seat"] == active
            and attack["phase"] == "Attack" and attack["t"] == "attack_choice",
            "decision cleanup transition")


def _paid_encore_draw_suffix(tx, rows, seq):
    """Paid root Auto in Encore where 1-card RevealUpTo triggers deck refresh + penalty before next-turn draw."""
    reqs = tx.get("requests") or []
    n_reqs = len(reqs)
    require(n_reqs in (2, 3) and seq >= n_reqs - 1 and seq + 1 < len(rows), "paid encore bounds")
    row, nxt = rows[seq], rows[seq + 1]
    pay_row = rows[seq - (n_reqs - 1)]
    move_row = rows[seq - 1]
    seat, turn = row["seat"], row["turn"]
    is_opp = _is_opponent_row(row)
    require(all(_is_opponent_row(r) is is_opp for r in (pay_row, move_row, row, nxt)),
            "paid encore source consistency")
    require(type(seat) is int and seat in (1, 2) and type(turn) is int
            and pay_row["phase"] == move_row["phase"] == row["phase"] == "Encore"
            and pay_row["turn"] == move_row["turn"] == turn
            and pay_row["seq"] == seq - (n_reqs - 1) and move_row["seq"] == seq - 1
            and row["seq"] == seq and nxt["seq"] == seq + 1
            and pay_row["episode"] == move_row["episode"] == row["episode"] == nxt["episode"] == tx["episode"]
            and pay_row["seat"] == move_row["seat"] == seat == tx["owner"] == tx["source_owner"]
            and move_row["after"] == row["before"] and row["after"] and row["after"] == nxt["before"]
            and pay_row["parent"] == move_row["parent"] == row["parent"] == tx["id"]
            and pay_row["receipt"] is True and pay_row["answer"] is True
            and (is_opp or _yesno_receipt(pay_row))
            and move_row["receipt"] is True
            and row["receipt"] is True and row["answer"] is True
            and (is_opp or _yesno_receipt(row))
            and tx["kind"] == "Auto" and tx["from_auto"] is True and tx["parent"] is None
            and not tx["children"] and tx["returned"] is True
            and not tx["payment_moves"]
            and not any(m[1:] == ["deck", "hand"] for m in tx["moves"])
            and [q["seq"] for q in reqs] == list(range(seq - n_reqs + 1, seq + 1)),
            "paid encore origin")
    q_pay, q_rev = reqs[0], reqs[-1]
    if n_reqs == 3:
        q_ch = reqs[1]
        require(pay_row["after"] == move_row["before"]
                and q_ch["t"] == "choose" and q_ch["pc"] == q_pay["pc"]
                and q_ch["seat"] == seat and q_ch["tx"] == tx["id"]
                and pay_row["moves"] == [], "paid encore choose")
    require(q_pay["t"] == "yesno" and q_pay["answer"] is True
            and q_pay["seat"] == seat and q_pay["tx"] == tx["id"]
            and q_rev["t"] == "yesno" and q_rev["answer"] is True
            and q_rev["meta"] == _REVEAL_PROMPT and q_rev["seat"] == seat and q_rev["tx"] == tx["id"]
            and tx["body"][q_rev["pc"]].strip().startswith("RevealUpTo Deck "),
            "paid encore requests")
    windows = _validate_cmd_windows(tx)
    moved = [(w["pc"], tx["moves"][w["start"]:w["end"]]) for w in windows if w["end"] > w["start"]]
    require(len(moved) == 3 and moved[0][0] == q_pay["pc"] and moved[1][0] == q_rev["pc"]
            and tx["body"][moved[2][0]].strip() == "PutTheRestIntoTheWaitingRoom",
            "paid encore windows")
    pay_moves, rev_moves, cleanup_moves = moved[0][1], moved[1][1], moved[2][1]
    if not is_opp:
        _verify_paid_discard_cost(tx, q_pay, pay_row, pay_moves)
    else:
        cmd = tx["body"][q_pay["pc"]].strip()
        parts = cmd.split()
        expected_meta = "Pay " + " ".join(parts[1:]) + "?"
        require(len(parts) >= 4 and parts[0] == "PayCost" and parts[1] == "Discard"
                and parts[2].isdecimal() and len(pay_moves) == int(parts[2])
                and q_pay.get("source") == tx["source"] and q_pay.get("meta") == expected_meta,
                "paid discard command")
    require(pay_moves and canonical(move_row["moves"]) == canonical(pay_moves), "paid encore payment moves")
    before, after = tx["before"], tx["after"]
    b_ids = _verify_owner_uid_space(seat, before, after)
    pay_uids = [m[0] for m in pay_moves]
    require(all(m[1:] == ["hand", "wr"] and type(m[0]) is int and m[0] in before["hand"] for m in pay_moves)
            and len(set(pay_uids)) == len(pay_uids),
            "paid encore payment zone")
    require(len(before["deck"]) == 1 and len(before["wr"]) >= 1 and len(before["clock"]) < 6,
            "paid encore refresh precondition")
    reveal_uid = before["deck"][0]
    expected_hand = [u for u in before["hand"] if u not in pay_uids]
    pool = before["wr"] + pay_uids + [reveal_uid]
    require(len(after["clock"]) == len(before["clock"]) + 1
            and after["clock"][:-1] == before["clock"]
            and type(after["clock"][-1]) is int,
            "paid encore refresh penalty")
    penalty_uid = after["clock"][-1]
    shuffled = after["deck"] + [penalty_uid]
    require(len(shuffled) == len(pool) and sorted(shuffled) == sorted(pool)
            and len(set(shuffled)) == len(shuffled)
            and canonical(after) == canonical(dict(before, deck=after["deck"], hand=expected_hand,
                                                   wr=[], clock=before["clock"] + [penalty_uid])),
            "paid encore refresh zones")
    expected_rev = [[reveal_uid, "deck", "effect"]]
    expected_cleanup = ([[reveal_uid, "effect", "wr"]]
                        + [[x, None, "deck"] for x in pool]
                        + [[penalty_uid, "deck", "clock"]])
    require(canonical(rev_moves) == canonical(expected_rev)
            and canonical(cleanup_moves) == canonical(expected_cleanup)
            and canonical(tx["moves"]) == canonical(pay_moves + expected_rev + expected_cleanup),
            "paid encore moves")
    deck = after["deck"]
    require(len(deck) >= 2 and type(deck[-1]) is int and deck[-1] not in expected_hand,
            "paid encore draw deck")
    draw_uid = deck[-1]
    draw = [draw_uid, "deck", "hand"]
    cx_moves = _verify_encore_climax_cleanup(rows, seq, row, set(b_ids))
    post_tx = expected_rev + expected_cleanup
    require(canonical(row["moves"]) == canonical(post_tx + cx_moves + [draw])
            and sum(m[1:] == ["deck", "hand"] for m in row["moves"]) == 1,
            "paid encore row moves")
    require(nxt["turn"] == turn + 1 and nxt["seat"] == seat
            and nxt["phase"] == "Clock" and nxt["t"] == "clock" and nxt["receipt"] is True,
            "paid encore successor")
    clock_hand = expected_hand + [draw_uid]
    menu = [["clock", None, None, None, None, None, u, 1] for u in clock_hand]
    menu.append(["skip", None, None, None, None, None, None, 0])
    if is_opp:
        ans = nxt.get("answer")
        require(nxt.get("source") == "opponent" and nxt.get("seat_role") is None
                and "menu" not in nxt and "mask" not in nxt
                and isinstance(ans, list) and len(ans) == 1
                and type(ans[0]) is int and 0 <= ans[0] < len(menu),
                "paid encore clock menu")
    else:
        require(canonical(nxt["menu"]) == canonical(menu)
                and canonical(nxt["mask"]) == canonical([True] * len(menu)),
                "paid encore clock menu")


def _encore_draw_suffix(tx, rows, seq):
    """Verify a full root transaction followed by end cleanup and next-turn draw.

    A row spans game.send() until the next question. Require the returned
    transaction, a witnessed Climax play or proven empty zone, and an empty
    hand becoming the singleton Clock choice of the new turn player.
    """
    paid = tx.get("paid")
    if len(tx.get("requests", ())) in (2, 3) and type(paid) is list and len(paid) == 1 and paid[0] is True:
        _paid_encore_draw_suffix(tx, rows, seq)
        return
    require(not paid and not tx.get("payment_moves")
            and not any(isinstance(line, str) and line.strip().startswith("PayCost ") for line in tx.get("body", ())),
            "decision draw unpaid")
    row, nxt = rows[seq], rows[seq + 1]
    seat, turn = row["seat"], row["turn"]
    reqs = tx.get("requests") or []
    require(row["phase"] == "Encore" and row["receipt"] is True
            and tx["returned"] is True and tx["parent"] is None and not tx["children"]
            and len(reqs) >= 1 and tx["kind"] == "Auto"
            and reqs[-1].get("seq") == seq
            and all(type(r.get("seq")) is int and r.get("t") in ("yesno", "choose") for r in reqs)
            and [r["seq"] for r in reqs] == list(range(seq - len(reqs) + 1, seq + 1))
            and not any(m[1:] == ["deck", "hand"] for m in tx["moves"])
            and type(turn) is int and type(seat) is int and seat in (1, 2),
            "decision draw context")
    deck = tx["after"]["deck"]
    hand = tx["after"]["hand"]
    require(len(deck) > 1 and type(deck[-1]) is int
            and isinstance(hand, list) and all(type(u) is int for u in hand)
            and len(set(hand)) == len(hand) and deck[-1] not in hand,
            "decision draw deck")
    skip_clock = (
        len(tx["after"].get("level", ())) >= 3
        and (len(tx["after"].get("clock", ())) >= 6
             or (len(tx["after"].get("clock", ())) == 5 and len(deck) - 1 <= 2))
    )
    require(nxt["seq"] == seq + 1 and nxt["episode"] == row["episode"]
            and row["after"] and nxt["before"] == row["after"]
            and nxt["turn"] == turn + 1 and nxt["seat"] == seat
            and nxt["receipt"] is True
            and ((nxt["phase"] == "Main" and nxt["t"] == "main_action") if skip_clock
                 else (nxt["phase"] == "Clock" and nxt["t"] == "clock")),
            "decision draw successor")
    draw = [deck[-1], "deck", "hand"]
    require(nxt.get("source") == row.get("source")
            and nxt.get("seat_role") == row.get("seat_role"),
            "decision draw source")
    if not skip_clock:
        menu = [["clock", None, None, None, None, None, u, 1] for u in list(hand) + [deck[-1]]]
        menu.append(["skip", None, None, None, None, None, None, 0])
        if nxt.get("source") == "model":
            require(canonical(nxt.get("menu")) == canonical(menu)
                    and canonical(nxt.get("mask")) == canonical([True] * len(menu)),
                    "decision draw menu")
        else:
            ans = nxt.get("answer")
            require(nxt.get("source") == "opponent" and nxt.get("seat_role") is None
                    and "menu" not in nxt and "mask" not in nxt
                    and isinstance(ans, list) and len(ans) == 1
                    and type(ans[0]) is int and 0 <= ans[0] < len(menu),
                    "decision draw opponent clock")
    cx_moves = _verify_encore_climax_cleanup(rows, seq, row, set(deck))
    suffix = cx_moves + [draw]
    rmoves = row["moves"]
    require(len(rmoves) >= len(suffix)
            and canonical(rmoves[-len(suffix):]) == canonical(suffix)
            and sum(m[1:] == ["deck", "hand"] for m in rmoves) == 1,
            "decision draw move")
    prefix = rmoves[:-len(suffix)]
    stage_cleanups = []
    seen_slots = set()
    while prefix and isinstance(prefix[-1], list) and len(prefix[-1]) == 3 and prefix[-1][1] in ("left", "mid", "right") and prefix[-1][2] == "wr":
        m = prefix[-1]
        uid, slot = m[0], m[1]
        if type(uid) is int and slot not in seen_slots and tx["after"].get(slot) == [uid]:
            stage_cleanups.append(m)
            seen_slots.add(slot)
            prefix = prefix[:-1]
        else:
            break
    if len(reqs) == 1:
        require(canonical(prefix) == canonical(tx["moves"]), "decision draw move")
    else:
        require(len(prefix) <= len(tx["moves"])
                and canonical(tx["moves"][len(tx["moves"]) - len(prefix):]) == canonical(prefix),
                "decision draw move")


def _settled_peek_prefix(tx, row):
    """Last reveal, forced refresh and singleton discard before another Auto.
    Check membership here; deterministic replay verifies the shuffled order.
    """
    before, after = tx["before"], tx["after"]
    deck, hand, wr = before["deck"], before["hand"], before["wr"]
    ids = [uid for zone in before.values() for uid in zone]
    require(len(deck) == len(hand) == 1 and wr and len(before["clock"]) < 6
            and all(type(uid) is int for uid in ids) and len(ids) == len(set(ids))
            and len(tx["requests"]) == 1 and not tx["paid"] and row["receipt"] is True,
            "peek refresh context")
    uid, discard = deck[0], hand[0]
    pool = wr + [uid]
    penalty = after["clock"][-1]
    shuffled = after["deck"] + [penalty]
    require(all(type(x) is int for x in shuffled) and sorted(shuffled) == sorted(pool)
            and canonical(after) == canonical(dict(before, deck=after["deck"], hand=[],
                wr=[discard], clock=before["clock"] + [penalty])), "peek refresh zones")
    reveal = [[uid, "deck", "effect"]]
    cleanup = ([[uid, "effect", "wr"]] + [[x, None, "deck"] for x in pool]
               + [[penalty, "deck", "clock"]])
    tail = [[discard, "hand", "wr"]]
    windows = _validate_cmd_windows(tx)
    moved = [(w["pc"], tx["moves"][w["start"]:w["end"]]) for w in windows
             if w["start"] != w["end"]]
    require(len(moved) == 3 and moved[0][0] == tx["requests"][0]["pc"]
            and all(i < j for i, j in zip(tx["path"], tx["path"][1:]))
            and [tx["body"][pc].strip() for pc, _ in moved[1:]]
            == ["PutTheRestIntoTheWaitingRoom", "Discard 1 Any"]
            and canonical([moves for _, moves in moved]) == canonical([reveal, cleanup, tail]),
            "peek refresh windows")
    return reveal + cleanup + tail


def _verify_adjacent_peek(tx, nxt, rows, seq):
    """Bind a completed reveal and the next Auto peek to their shared decision row."""
    require(seq + 1 < len(rows), "missing peek request")
    row, ask = rows[seq], rows[seq + 1]
    for t in (tx, nxt):
        require(t["kind"] == "Auto" and t["from_auto"] is True and t["returned"] is True
                and t["parent"] is None and t["children"] == [] and t["payment_moves"] == []
                and t["episode"] == tx["episode"] and t["owner"] == t["source_owner"] == tx["owner"]
                and type(t["id"]) is int and type(t["source"]) is int, "peek transaction")
    require(tx["requests"][-1]["seq"] == seq
            and canonical(tx["after"]) == canonical(nxt["before"])
            and tx["end_stats"] == nxt["stats"] and nxt["id"] == tx["id"] + 1,
            "peek continuity")
    if tx["requests"][-1]["answer"] is True:
        require(ask["receipt"] is True and row["after"], "peek receipt")
        prefix = _settled_peek_prefix(tx, row)
    else:
        require(tx["requests"][-1]["answer"] is False and tx["moves"] == []
                and tx["before"] == tx["after"], "peek decline")
        prefix = []
    windows = _validate_cmd_windows(nxt)
    q, = nxt["requests"]
    inp = ask["effect_input"]
    pc = q["pc"]
    require(all(type(n) is int for n in (pc, inp["pc"], inp["parent"], ask["parent"],
                                         q["tx"], q["seq"], ask["seq"], q["source"], inp["source_uid"]))
            and ask["seq"] == q["seq"] == seq + 1 and row["after"] == ask["before"]
            and row["turn"] == ask["turn"] and row["phase"] == ask["phase"]
            and ask["seat"] == inp["seat"] == q["seat"] == tx["owner"]
            and ask["episode"] == q["episode"] == tx["episode"]
            and ask["parent"] == inp["parent"] == q["tx"] == nxt["id"]
            and inp["source_uid"] == q["source"] == nxt["source"]
            and ask["t"] == inp["t"] == q["t"] == "yesno"
            and inp["pc"] == pc and inp["meta"] == q["meta"]
            and nxt["body"][pc].strip() == "Question " + q["meta"]
            and type(q["answer"]) is bool and ask["answer"] is q["answer"], "peek request")
    deck = nxt["before"]["deck"]
    require(isinstance(deck, list) and deck and all(type(u) is int for u in deck), "peek deck")
    uid = deck[-1]
    moves = [[uid, "deck", "effect"], [uid, "effect", "deck"]]
    require(len(set(deck)) == len(deck)
            and canonical(row["moves"]) == canonical(prefix + moves[:1])
            and canonical(ask["moves"]) == canonical(moves[1:])
            and canonical(nxt["moves"]) == canonical(moves), "peek receipts")
    commands = [nxt["body"][w["pc"]].strip() for w in windows]
    restore = "MoveCardToBottom Deck" if q["answer"] else "EndPeek Deck"
    owners = [(i, commands[i]) for i, w in enumerate(windows) if w["end"] > w["start"]]
    at = nxt["path"].index(pc)
    require(nxt["path"].count(pc) == 1 and len(owners) == 2
            and all(i < j for i, j in zip(nxt["path"], nxt["path"][1:]))
            and owners[0][0] < at < owners[1][0]
            and commands.count("PeekTop Deck") == 1
            and [op for _, op in owners] == ["PeekTop Deck", restore]
            and nxt["after"] == dict(nxt["before"], deck=[uid] + deck[:-1] if q["answer"] else deck),
            "peek command order")


def _wr_before_at(tx, start):
    """Replay tx['before']['wr'] through tx['moves'][:start] to get exact waiting room UIDs."""
    init_wr = tx["before"]["wr"]
    require(isinstance(init_wr, list) and all(type(u) is int for u in init_wr)
            and len(set(init_wr)) == len(init_wr), "initial wr")
    wr = set(init_wr)
    for m in tx["moves"][:start]:
        require(isinstance(m, list) and len(m) == 3, "move format")
        uid, src, dst = m
        require(type(uid) is int, "move uid")
        if src == "wr":
            require(uid in wr, "prior wr underflow")
            wr.remove(uid)
        elif src is None and dst == "deck":
            require(uid in wr, "prior wr refresh underflow")
            wr.remove(uid)
        if dst == "wr":
            require(uid not in wr, "prior wr duplicate")
            wr.add(uid)
    return wr


def _reveal_boundary(tx, rows, next_tx=None):
    """Verify all executed RevealUpTo command windows against deck snapshots and decision receipts."""
    body = tx.get("body", [])
    require(isinstance(body, list), "invalid body")
    commands = {i for i, line in enumerate(body) if line.strip().split()[:1] == ["RevealUpTo"]}
    all_reqs = tx.get("requests", [])
    require(isinstance(all_reqs, list), "invalid requests")
    prompt_reqs = [q for q in all_reqs if q.get("meta") == _REVEAL_PROMPT or q.get("pc") in commands]
    pcs = [i for i in tx.get("path", []) if i in commands]
    tx_moves = tx.get("moves", [])
    windows = tx.get("cmd_windows")

    has_reveal_window = isinstance(windows, list) and any(
        isinstance(w, dict) and w.get("pc") in commands for w in windows
    )
    if not pcs and not prompt_reqs and not has_reveal_window:
        if commands and isinstance(tx_moves, list) and any(m[1:] == ["deck", "effect"] for m in tx_moves):
            checked_windows = _validate_cmd_windows(tx)
            for idx, m in enumerate(tx_moves):
                if m[1:] == ["deck", "effect"]:
                    owner_pcs = [w["pc"] for w in checked_windows if w["start"] <= idx < w["end"]]
                    require(owner_pcs and all(
                        pc not in commands and body[pc].strip().split()[:1][0] in _DECK_EFFECT_COMMANDS
                        for pc in owner_pcs
                    ), "hidden reveal execution")
        return set()

    windows = _validate_cmd_windows(tx)
    reveal_entries = [(idx, w) for idx, w in enumerate(windows) if w["pc"] in commands]
    require(len(reveal_entries) == len(pcs) and len(reveal_entries) > 0, "execution path")

    for idx, m in enumerate(tx_moves):
        if m[1:] == ["deck", "effect"]:
            owner_ws = [w for w in windows if w["start"] <= idx < w["end"]]
            require(len(owner_ws) == 1, "unowned deck->effect move")
            opc = owner_ws[0]["pc"]
            if opc not in commands:
                require(body[opc].strip().split()[:1][0] in _DECK_EFFECT_COMMANDS, "illegal deck->effect owner")

    for q in prompt_reqs:
        require(q.get("t") == "yesno" and q.get("meta") == _REVEAL_PROMPT
                and type(q.get("pc")) is int and q["pc"] in commands, "prompt identity")

    seqs = set()
    last_seq = -1
    req_cursor = 0
    for r_pos, (w_idx, w) in enumerate(reveal_entries):
        next_reveal_start = reveal_entries[r_pos + 1][1]["start"] if r_pos + 1 < len(reveal_entries) else len(tx_moves)
        pc = w["pc"]
        parts = body[pc].strip().split()
        require(len(parts) == 3 and parts[0] == "RevealUpTo" and parts[1] == "Deck"
                and parts[2].isdecimal() and int(parts[2]) > 0, "command")
        count = int(parts[2])
        deck = w.get("deck_before")
        require(isinstance(deck, list) and all(type(i) is int for i in deck)
                and len(set(deck)) == len(deck), "window deck")
        expected_deck, shuffled = _deck_before_at(tx, windows, w["start"])
        if shuffled:
            require(len(deck) == len(expected_deck) and set(deck) == set(expected_deck),
                    "deck membership mismatch")
        else:
            require(deck == expected_deck, "deck order mismatch")
        limit = min(len(deck), count)
        win_moves = tx_moves[w["start"]:w["end"]]
        if limit == 0:
            require(all(isinstance(m, list) and len(m) == 3 and type(m[0]) is int for m in win_moves),
                    "empty reveal move format")
            win_questions = []
            while req_cursor < len(prompt_reqs):
                q = prompt_reqs[req_cursor]
                if q["pc"] != pc:
                    break
                win_questions.append(q)
                req_cursor += 1
                if q.get("answer") is False or len(win_questions) == count:
                    break
            wr_before = _wr_before_at(tx, w["start"])
            if not win_questions:
                require(not wr_before and win_moves == [], "missing prompt")
                continue
            first_ans = win_questions[0].get("answer")
            require(type(first_ans) is bool, "question")
            if first_ans is False or not wr_before:
                require(len(win_questions) == 1 and win_moves == [], "empty reveal moves")
                ref_prefix = []
                rev_moves = []
            else:
                n_wr = len(wr_before)
                require(len(win_moves) > n_wr, "empty reveal refresh")
                ref_moves = win_moves[:n_wr]
                require(all(m[1:] == [None, "deck"] for m in ref_moves), "empty reveal refresh")
                ref_uids = [m[0] for m in ref_moves]
                require(len(set(ref_uids)) == n_wr and set(ref_uids) == wr_before, "empty reveal refresh pool")
                pen_move = win_moves[n_wr]
                require(pen_move[1:] == ["deck", "clock"] and pen_move[0] in wr_before, "empty reveal refresh penalty")
                post_ref_pool = wr_before - {pen_move[0]}
                eff_limit = min(len(post_ref_pool), count)
                require(0 < len(win_questions) <= max(1, eff_limit), "prompt count")
                accepted = [q for q in win_questions if q.get("answer") is True]
                declined = [q for q in win_questions if q.get("answer") is False]
                require(len(declined) <= 1 and (not declined or win_questions[-1].get("answer") is False),
                        "continued after decline")
                require(len(win_questions) == eff_limit or bool(declined)
                        or (eff_limit == 0 and len(win_questions) == 1), "missing prompt")
                rev_moves = win_moves[n_wr + 1:]
                expected_rev_count = min(len(accepted), eff_limit)
                require(len(rev_moves) == expected_rev_count
                        and all(m[1:] == ["deck", "effect"] for m in rev_moves), "empty reveal moves")
                rev_uids = [m[0] for m in rev_moves]
                require(len(set(rev_uids)) == len(rev_uids) and set(rev_uids).issubset(post_ref_pool),
                        "empty reveal pool")
                ref_prefix = win_moves[:n_wr + 1]
            for index, q in enumerate(win_questions):
                seq, answer = q["seq"], q["answer"]
                require(type(seq) is int and seq > last_seq and seq >= 0
                        and type(answer) is bool and type(q["pc"]) is int
                        and type(q["tx"]) is int and type(q["seat"]) is int
                        and q["t"] == "yesno" and q["pc"] == pc and q["tx"] == tx["id"]
                        and q["episode"] == tx["episode"] and q["seat"] == tx["owner"], "question")
                last_seq = seq
                seqs.add(seq)
                if not answer:
                    require(index == len(win_questions) - 1, "continued after decline")
                if rows is not None:
                    require(0 <= seq < len(rows), "decision row bounds")
                    row = rows[seq]
                    inp = row["effect_input"]
                    require(row["seq"] == seq and row["answer"] is answer and row["episode"] == tx["episode"]
                            and type(inp.get("parent")) is int and type(inp.get("pc")) is int
                            and row["parent"] == inp["parent"] == tx["id"] and inp["pc"] == pc
                            and inp["source_uid"] == tx["source"] and inp["meta"] == _REVEAL_PROMPT
                            and row["seat"] == inp["seat"] == tx["owner"] and row["t"] == inp["t"] == "yesno",
                            "decision link")
                    if index == 0:
                        exp_prefix = ref_prefix + (rev_moves[:1] if (answer and rev_moves) else [])
                    elif answer:
                        exp_prefix = [rev_moves[index]]
                    else:
                        exp_prefix = []
                    require(canonical(row["moves"][:len(exp_prefix)]) == canonical(exp_prefix), "decision move")
                    post_moves = row["moves"][len(exp_prefix):]
                    adjacent_peek = (next_tx is not None
                                     and next_tx.get("requests") and next_tx["requests"][0].get("seq") == seq + 1
                                     and next_tx.get("moves") and next_tx["moves"][0][1:] == ["deck", "effect"]
                                     and "PeekTop Deck" in next_tx.get("body", []))
                    if adjacent_peek or any(m[1:] == ["deck", "effect"] for m in post_moves):
                        require(next_tx is not None, "decision move")
                        _verify_adjacent_peek(tx, next_tx, rows, seq)
                    post_draws = [m for m in post_moves if m[1:] == ["deck", "hand"]]
                    if index < len(win_questions) - 1:
                        require(not post_draws, "decision move")
                    else:
                        allowed_draws = _verified_post_reveal_draws(tx, windows, w_idx, next_reveal_start, seq)
                        encore_to_clock = (
                            row.get("phase") == "Encore"
                            and seq + 1 < len(rows)
                            and type(row.get("turn")) is int
                            and rows[seq + 1].get("turn") == row["turn"] + 1
                            and rows[seq + 1].get("seat") == row.get("seat")
                            and rows[seq + 1].get("phase") == "Clock"
                        )
                        if answer and "turn_draw" in row:
                            require(not allowed_draws, "unexpected cross draw")
                            if row.get("phase") == "Attack":
                                _attack_cross_turn_draw(tx, rows, seq)
                            else:
                                _cross_seat_draw(tx, rows, seq)
                        elif not allowed_draws and ("turn_draw" in row or (not answer and encore_to_clock)):
                            _decline_draw_suffix(tx, rows, seq)
                        elif not allowed_draws and row.get("phase") == "Encore" and (post_draws or (answer and encore_to_clock)):
                            _encore_draw_suffix(tx, rows, seq)
                        else:
                            require(canonical(post_draws) == canonical(allowed_draws), "decision draw move")
            continue

        win_questions = []
        while req_cursor < len(prompt_reqs):
            q = prompt_reqs[req_cursor]
            if q["pc"] != pc:
                break
            win_questions.append(q)
            req_cursor += 1
            if q.get("answer") is False or len(win_questions) == limit:
                break

        require(0 < len(win_questions) <= limit, "prompt count")
        expected = []
        for index, q in enumerate(win_questions):
            seq, answer = q["seq"], q["answer"]
            require(type(seq) is int and seq > last_seq and seq >= 0
                    and type(answer) is bool and type(q["pc"]) is int
                    and type(q["tx"]) is int and type(q["seat"]) is int
                    and q["t"] == "yesno" and q["pc"] == pc and q["tx"] == tx["id"]
                    and q["episode"] == tx["episode"] and q["seat"] == tx["owner"], "question")
            last_seq = seq
            seqs.add(seq)
            if answer:
                expected.append([deck[-1 - index], "deck", "effect"])
            else:
                require(index == len(win_questions) - 1, "continued after decline")
            if rows is not None:
                require(0 <= seq < len(rows), "decision row bounds")
                row = rows[seq]
                inp = row["effect_input"]
                require(row["seq"] == seq and row["answer"] is answer and row["episode"] == tx["episode"]
                        and type(inp.get("parent")) is int and type(inp.get("pc")) is int
                        and row["parent"] == inp["parent"] == tx["id"] and inp["pc"] == pc
                        and inp["source_uid"] == tx["source"] and inp["meta"] == _REVEAL_PROMPT
                        and row["seat"] == inp["seat"] == tx["owner"] and row["t"] == inp["t"] == "yesno",
                        "decision link")
                post_moves = row["moves"][1:] if answer else row["moves"]
                if answer:
                    require(canonical(row["moves"][:1]) == canonical(expected[-1:]), "decision move")
                # Check both directions: a recorded sibling peek also needs its row receipt.
                adjacent_peek = (next_tx is not None
                                 and next_tx.get("requests") and next_tx["requests"][0].get("seq") == seq + 1
                                 and next_tx.get("moves") and next_tx["moves"][0][1:] == ["deck", "effect"]
                                 and "PeekTop Deck" in next_tx.get("body", []))
                if adjacent_peek or any(m[1:] == ["deck", "effect"] for m in post_moves):
                    require(next_tx is not None, "decision move")
                    _verify_adjacent_peek(tx, next_tx, rows, seq)
                post_draws = [m for m in post_moves if m[1:] == ["deck", "hand"]]
                if index < len(win_questions) - 1:
                    require(not post_draws, "decision move")
                else:
                    allowed_draws = _verified_post_reveal_draws(tx, windows, w_idx, next_reveal_start, seq)
                    encore_to_clock = (
                        row.get("phase") == "Encore"
                        and seq + 1 < len(rows)
                        and type(row.get("turn")) is int
                        and rows[seq + 1].get("turn") == row["turn"] + 1
                        and rows[seq + 1].get("seat") == row.get("seat")
                        and rows[seq + 1].get("phase") == "Clock"
                    )
                    if answer and "turn_draw" in row:
                        require(not allowed_draws, "unexpected cross draw")
                        if row.get("phase") == "Attack":
                            _attack_cross_turn_draw(tx, rows, seq)
                        else:
                            _cross_seat_draw(tx, rows, seq)
                    elif not allowed_draws and ("turn_draw" in row or (not answer and encore_to_clock)):
                        _decline_draw_suffix(tx, rows, seq)
                    elif not allowed_draws and row.get("phase") == "Encore" and (post_draws or (answer and encore_to_clock)):
                        _encore_draw_suffix(tx, rows, seq)
                    else:
                        require(canonical(post_draws) == canonical(allowed_draws), "decision draw move")
        require(len(win_questions) == limit or not win_questions[-1]["answer"], "missing prompt")
        win_moves = tx_moves[w["start"]:w["end"]]
        require(canonical(win_moves) == canonical(expected), "deck prefix")

    require(req_cursor == len(prompt_reqs), "prompt window mismatch")
    return seqs


def l1_violations(rules, programs, rows=None):
    """Collect all zero-tolerance L1 unknown/unsafe rule findings."""
    found = {}
    for key, count in (rules or {}).items():
        if not count:
            continue
        if (" command: " in key or " condition: " in key or " unknown control flow: " in key
                or " unsupported cost: " in key
                or key.startswith(("unverified target count:", "unrepresented hand grant:",
                                   "unverified dynamic act grant:",
                                   "safety limit:", "partial payment:"))):
            found[key] = count
    linked = set()
    seen_tx_ids = set()
    for pos, tx in enumerate(programs or ()):
        tx_id = tx.get("id")
        if type(tx_id) is not int or tx_id in seen_tx_ids:
            found[f"RevealUpTo: {tx.get('card','?')}#{tx_id!r} duplicate or invalid tx id"] = 1
        else:
            seen_tx_ids.add(tx_id)
        try:
            successor = programs[pos + 1] if pos + 1 < len(programs) else None
            seqs = _reveal_boundary(tx, rows, successor)
            require(not linked.intersection(seqs), "duplicate decision")
            linked.update(seqs)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            found[f"RevealUpTo: {tx.get('card','?')}#{tx.get('id','?')} {exc}"] = 1
        if tx.get("unsupported"):
            found[f"program unsupported: {tx.get('card','?')}#{tx.get('id','?')}"] = len(tx["unsupported"])
        if tx.get("unknown_conditions"):
            found[f"program unknown condition: {tx.get('card','?')}#{tx.get('id','?')}"] = len(tx["unknown_conditions"])
        if tx.get("unknown_control_flows"):
            found[f"program unknown control flow: {tx.get('card','?')}#{tx.get('id','?')}"] = len(tx["unknown_control_flows"])
    if rows is not None:
        prompts = {i for i, row in enumerate(rows)
                   if (row.get("effect_input") or {}).get("meta") == _REVEAL_PROMPT}
        if prompts != linked:
            found["RevealUpTo: unbound decision"] = len(prompts ^ linked)
    return found


def _validate_opponent_answer(eng, req, answer):
    """Ensure heuristic opponent answers are always legal."""
    t = req["t"]
    if t in AUX_TEACHER_DECISIONS:
        validate_aux_teacher(req, answer, eng)
        return
    actions = arena.enumerate_actions(eng, req)
    require(bool(actions), f"empty opponent menu: {t}")
    require(any(a.answer == answer for a in actions), f"illegal opponent action: {t}")


def model_scope(model_yesno, model_choose=False):
    require(type(model_yesno) is bool, "invalid yesno scope")
    require(type(model_choose) is bool, "invalid choose scope")
    return arena.LIVE_DECISIONS.union({"yesno"} if model_yesno else (), {"choose"} if model_choose else ())


def placement_fallback(eng, req):
    """Restrict placement to identified own-hand or waiting-room entries."""
    if "uid" not in req:
        return "open_move"
    p = eng.gs.players[req["p"] - 1]
    uid = req["uid"]
    c = eng.gs.cards_by_uid.get(uid)
    require(type(uid) is int and c is not None and c.id == req["card"], "slot identity")
    if not eng.stack or c.owner != p.idx or not (c.zone is p.hand or c.zone is p.wr):
        return "outside_entry"
    slots = req["slots"]
    require(len(slots) >= 2 and slots == [s for s in arena.STAGE_ORDER if s in slots]
            and req["empty_slots"] == [s for s in slots if not p.stage[s].size], "slot menu")
    return None


def verify_placement(row, tx):
    req = row["placement"]
    slots = req["slots"]
    uid = req["uid"]
    src = row["selected"][2]
    require(src in ("hand", "wr") and type(uid) is int and req["p"] == row["seat"]
            and slots == [s for s in arena.STAGE_ORDER if s in slots] and len(slots) >= 2
            and row["menu"] == [["slot_place", uid, src, s, s, None, None, 1] for s in slots]
            and row["answer"] == slots[row["index"]], "placement identity")
    require(req["empty_slots"] == [s for s, v in zip(slots, row["candidates"], strict=True)
                                   if not v[arena.features.CARD_DIM + 6]], "slot occupancy")
    first = (req["empty_slots"] or slots)[0]
    for slot, vector in zip(slots, row["candidates"], strict=True):
        require(vector[arena.PRIOR_COLUMN] == (-1 if slot == first else -3), "slot prior")
    linked = [q for q in tx["requests"] if q["seq"] == row["seq"]]
    require(len(linked) == 1 and linked[0]["t"] == "slot_place"
            and linked[0]["tx"] == tx["id"] == row["parent"]
            and linked[0]["episode"] == row["episode"] and linked[0]["seat"] == row["seat"]
            and linked[0]["answer"] == row["answer"], "placement parent")
    move = [uid, src, row["answer"]]
    require(next((m for m in row["moves"] if m[0] == uid), None) == move
            and move in tx["moves"], "placement move")


def _job_scope(job):
    scope = model_scope(job.get("model_yesno", False), job.get("model_choose", False))
    if job.get("placement_mode") == 2:
        scope = scope.union({"slot_place"})
    require(scope == arena.LIVE_DECISIONS or job["policy_arch_version"] == arena.POLICY_ARCH_HIERARCHICAL_V1,
            "extended decisions require hierarchical policy")
    require(job["decisions"] == sorted(scope)
            and job["aux_teacher"] == sorted(AUX_TEACHER_DECISIONS - (scope - {"choose", "slot_place"}))
            and job["plan"] == digest({k: v for k, v in job.items() if k != "plan"}), "job decision scope")
    return scope


def _eval_rngs(seed):
    # Preserve the historical learner and opponent streams.
    return {name: torch.Generator().manual_seed(seed + offset)
            for name, offset in (("learner", 0), ("opponent", 1_000_003), ("placement", 2_000_006))}


def _check_eval_rng(row, streams, learner):
    stream = ("opponent" if row["seat"] != learner else
              "placement" if row["t"] == "slot_place" else "learner")
    require(stream == row.get("rng_stream") and row["before_rng"] == streams[stream],
            "broken evaluation RNG stream")
    streams[stream] = row["after_rng"]


def _check_payment_support(lp, mask, cats, rows):
    guarded = torch.tensor(["direct_clock_v1" in row for row in rows], device=lp.device)
    excluded = mask & guarded[:, None] & (cats == arena.CATEGORY_INDEX["yesno_accept"])
    require(torch.equal(excluded.sum(1), guarded.long()) and torch.isneginf(lp[excluded]).all().item()
            and torch.isfinite(lp[mask & ~excluded]).all().item(), "L0 payment policy support")


def _check_frozen_eval(job, model, opponent):
    guard = job.get("direct_clock_version", 0)
    require(type(guard) is int and guard == getattr(model, "direct_clock_version", 0),
            "direct clock version mismatch")
    split = job.get("split_placement_rng", False)
    require(type(split) is bool and (not split or job["opponent_mode"] == "frozen_eval"),
            "split RNG is evaluation-only")
    strength = getattr(model, "eval_slot_prior", 3.0)
    require(strength == job.get("eval_slot_prior", 3.0)
            and (strength == 3.0 or (strength == 1.5 and split and not model.training
                                     and getattr(model, "placement_mode", 0) == 2)),
            "frozen slot prior mismatch")
    placement = job.get("placement_mode", 0)
    require(type(placement) is int and placement == getattr(model, "placement_mode", 0)
            and (not placement or (job["model_yesno"] and job["model_choose"]
                                    and job["category_mix_eps"] == 0)), "placement mode")
    version = job.get("clock_isolation_version", 0)
    require(type(version) is int and version == getattr(model, "clock_isolation_version", 0),
            "clock isolation version mismatch")
    if version:
        require(job.get("model_choose") is True and job.get("model_yesno") is True,
                "clock isolation requires yesno and choose")
    require(job["opponent_mode"] in ("frozen_eval", "history_train", "selfplay", "heuristic"), "opponent mode")
    if job["opponent_mode"] not in ("frozen_eval", "history_train"):
        require(opponent is None and "opponent_weights" not in job and "opponent_policy" not in job,
                "unexpected frozen opponent")
        return
    require(getattr(opponent, "placement_mode", 0) in (0, 1), "frozen opponent slot control unsupported")
    require(opponent is not None and not opponent.training and job["category_mix_eps"] == 0
            and _is_hex64(job["opponent_policy"]) and weights(opponent) == job["opponent_weights"]
            and digest(opponent.card_vocab) == job["vocab"]
            and all(getattr(model, k, None) == getattr(opponent, k, None)
                    for k in ("action_encoding", "feature_schema_version", "policy_arch_version",
                              "yesno_mode", "attack_risk_version", "candidate_residual_version")),
            "wrong frozen opponent")


def layered_v2_job(episode, decks, deck_pair, *, seed, seat, first, opponent_mode, model, db,
                   checkpoint_sha=None, category_mix_eps: float = 0.0, model_yesno=False, model_choose=False,
                   opponent_model=None, opponent_sha=None, split_placement_rng=False):
    """Build a frozen, self-describing Layered-v2 job specification."""
    require(opponent_mode in ("selfplay", "heuristic", "frozen_eval", "history_train"), "invalid opponent_mode")
    require(seat in (1, 2) and first in (1, 2), "invalid seat or first")
    require(0.0 <= float(category_mix_eps) <= 1.0, "invalid category_mix_eps")
    job = dict(
        kind="layered_v2_diagnostic",
        gate_version=LAYERED_V2_VERSION,
        frozen=True,
        episode=episode,
        first=first,
        seat=seat,
        decks=list(deck_pair),
        opponent_mode=opponent_mode,
        seed=seed,
        model_yesno=model_yesno,
        model_choose=model_choose,
        decisions=sorted(model_scope(model_yesno, model_choose)),
        # choose remains an authorized fallback for non-single contracts.
        aux_teacher=sorted(AUX_TEACHER_DECISIONS - model_scope(model_yesno)),
        policy_mode=f"CPU multinomial ({opponent_mode})",
        policy=checkpoint_sha or weights(model),
        weights=weights(model),
        vocab=digest(model.card_vocab),
        encoding=arena.ACTION_ENCODING_VERSION,
        feature_schema_version=getattr(model, "feature_schema_version", arena.FEATURE_SCHEMA_V1),
        policy_arch_version=getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1),
        category_mix_eps=float(category_mix_eps),
        engine=arena.engine_fingerprint(),
        effects=arena.effect_fingerprint(db, decks),
        decks_sha=digest(decks),
    )
    if getattr(model, "placement_mode", 0):
        job["placement_mode"] = model.placement_mode
        if getattr(model, "direct_clock_version", 0):
            job["direct_clock_version"] = model.direct_clock_version
        if model.placement_mode == 2:
            job["decisions"] = sorted(job["decisions"] + ["slot_place"])
    if getattr(model, "attack_risk_version", 0):
        job["attack_risk_version"] = model.attack_risk_version
    if getattr(model, "clock_isolation_version", 0):
        job["clock_isolation_version"] = model.clock_isolation_version
    if getattr(model, "yesno_mode", "off") != "off":
        require(model_yesno, "yesno mode requires yesno scope")
        job["yesno_mode"] = model.yesno_mode
    if opponent_mode in ("frozen_eval", "history_train"):
        require(opponent_model is not None, "missing frozen opponent")
        job.update(opponent_policy=opponent_sha, opponent_weights=weights(opponent_model))
    else:
        require(opponent_sha is None, "unexpected opponent pin")
    if split_placement_rng is True:
        job["eval_slot_prior"] = getattr(model, "eval_slot_prior", 3.0)
    if split_placement_rng is not False:
        job["split_placement_rng"] = split_placement_rng
    _check_frozen_eval(job, model, opponent_model)
    return dict(job, plan=digest(job))


@torch.inference_mode()
def collect_layered_v2(job, db, decks, model, *, capture=False, opponent_model=None):
    """Collect one isolated episode under Layered-v2 (L0/L1/L2). Never updates weights."""
    seed = job["seed"]
    opponent_mode = job.get("opponent_mode", "selfplay")
    rows, reasons, rules = [], Counter(), Counter()
    l0_failures, l2_failures = [], []
    record = dict(
        job=job,
        rows=rows,
        rules=rules,
        reasons=reasons,
        training_eligible=False,
        terminated=False,
        truncated=False,
        winner=None,
        reward=None,
        actor_rows=[],
    )
    try:
        require(job.get("gate_version") == LAYERED_V2_VERSION, "gate version")
        require(opponent_mode in ("selfplay", "heuristic", "frozen_eval", "history_train"), "opponent mode")
        _check_frozen_eval(job, model, opponent_model)
        require(weights(model) == job["weights"] and not model.training
                and digest(model.card_vocab) == job["vocab"], "model identity")
        require(job["seat"] in (1, 2) and job["first"] in (1, 2)
                and digest(decks) == job["decks_sha"], "job identity")
        scope = _job_scope(job)
        require(job["encoding"] == model.action_encoding == arena.ACTION_ENCODING_VERSION, "encoding")
        require(job.get("feature_schema_version", arena.FEATURE_SCHEMA_V1)
                == getattr(model, "feature_schema_version", arena.FEATURE_SCHEMA_V1), "feature schema")
        require(job.get("policy_arch_version", arena.POLICY_ARCH_FLAT_V1)
                == getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1), "policy arch")
        require(job["engine"] == arena.engine_fingerprint()
                and job["effects"] == arena.effect_fingerprint(db, decks), "engine identity")

        gs = ObservedState(db, [decks[k] for k in job["decks"]], seed=seed)
        gs.moves = []
        eng = StrictEngine(gs, seed, deck_reorder=True)
        eng.clock_audit = bool(job.get("clock_isolation_version") or job.get("placement_mode")
                               or getattr(opponent_model, "placement_mode", 0))
        eng.slot_enabled = "slot_place" in scope
        eng.protected_seats = {job["seat"]} if job.get("placement_mode") else set()
        if (opponent_mode == "selfplay" and eng.protected_seats) or getattr(opponent_model, "placement_mode", 0):
            eng.protected_seats.add(3 - job["seat"])
        eng.rule_audit = rules
        eng.episode, eng.rows = job["episode"], rows
        record["programs"] = eng.programs
        record["continuous"] = eng.continuous
        modes = []
        eng.attack_observer = lambda *row: modes.append(list(row))

        mix_eps = float(job.get("category_mix_eps", 0.0))
        split = job.get("split_placement_rng", False)
        streams = _eval_rngs(seed) if split else None
        if split:
            slot_driver = arena.ArenaDriver(eng, model, streams["placement"], record=True,
                                            model_decisions=scope, category_mix_eps=mix_eps)
        rng_learn = streams["learner"] if split else torch.Generator().manual_seed(seed)
        learner_driver = arena.ArenaDriver(
            eng, model, rng_learn, record=True, model_decisions=scope,
            category_mix_eps=mix_eps,
        )
        if opponent_mode in ("selfplay", "frozen_eval", "history_train"):
            rng_opp = streams["opponent"] if split else torch.Generator().manual_seed(seed + 1_000_003)
            opp_driver = arena.ArenaDriver(
                eng, model if opponent_model is None else opponent_model, rng_opp, record=True, model_decisions=scope,
                category_mix_eps=mix_eps,
            )
        else:
            opp_driver = arena.players.HeuristicDriver(eng)
        aux_driver = arena.players.HeuristicDriver(eng)

        game = eng.play_game(first_player=job["first"] - 1)
        req = next(game)
        record["initial"] = before = snapshot(gs, record if capture else None)
        record["setup"] = gs.moves[:]

        while req is not None:
            if len(rows) >= 2048:
                reasons["decision limit"] += 1
                l0_failures.append("decision limit")
                break
            seat = req["p"]
            t = req["t"]
            r = dict(seq=len(rows), episode=job["episode"], seat=seat, t=t,
                     before=before, turn=gs.turn_no, phase=gs.phase)
            rows.append(r)
            if capture:
                r["request"] = json.loads(json.dumps(req, default=str))

            is_opponent = seat != job["seat"] and opponent_mode == "heuristic"
            if t == "choose" and t in scope and not is_opponent:
                r["choose_teacher_reason"] = choose_teacher_reason(eng, req)
            if t == "slot_place" and t in scope and not is_opponent:
                r["slot_fallback"] = ("frozen_teacher" if opponent_mode in ("frozen_eval", "history_train")
                                      and seat != job["seat"] else placement_fallback(eng, req))
            if is_opponent:
                pre_snap = snapshot(gs)
                ans = opp_driver.answer(req)
                require(snapshot(gs) == pre_snap, "opponent direct state mutation")
                _validate_opponent_answer(eng, req, ans)
                r.update(source="opponent", answer=ans)
            elif t not in scope or r.get("choose_teacher_reason") or r.get("slot_fallback"):
                pre_snap = snapshot(gs)
                ans = aux_driver.answer(req)
                require(snapshot(gs) == pre_snap, "aux teacher direct state mutation")
                try:
                    validate_aux_teacher(req, ans, eng)
                except ValueError as exc:
                    l2_failures.append(f"seq={r['seq']}:{exc}")
                    reasons[str(exc)] += 1
                r.update(source="aux_teacher", answer=ans,
                         req_summary={k: req[k] for k in ("t", "p", "amt", "opt", "uids", "slots", "choices", "minimum", "maximum") if k in req})
                if t in ("mulligan", "end_discard"):
                    r.update(uids=list(req["uids"]), amt=req.get("amt"))
            else:
                active_driver = learner_driver if seat == job["seat"] else opp_driver
                if split and seat == job["seat"] and t == "slot_place":
                    active_driver = slot_driver
                ans = choose(active_driver, req, r, reasons)
                if split and r["source"] == "model":
                    r["rng_stream"] = next(key for key, rng in streams.items() if rng is active_driver.rng)
                r["answer"] = ans
                if seat != job["seat"]:
                    r["seat_role"] = "opponent_model"
                else:
                    r["seat_role"] = "learner"

            planned = expected(eng, r) if r["source"] in ("model", "forced") else []
            start, attacks, mode_start = len(gs.moves), len(eng.attacks), len(modes)
            eng.row_move_start = start
            try:
                req = game.send(r["answer"])
            except StopIteration as stop:
                require(stop.value == gs.winner, "winner mismatch")
                req = None
            before = snapshot(gs)
            r.update(after=before, moves=gs.moves[start:], attacks=eng.attacks[attacks:], modes=modes[mode_start:])
            if r["source"] in ("model", "forced"):
                if r["selected"][0] == "use_act":
                    # ACT execution already audited by L1 (unsupported / unknown_conditions / unknown_control_flows)
                    # and 100-card conservation snapshot.
                    r["receipt"] = True
                else:
                    r["receipt"] = receipt(r, eng, req, planned)
                    if not r["receipt"]:
                        reasons["unverified successor: " + t] += 1
                        l0_failures.append(f"seq={r['seq']}:unverified successor:{t}")
            else:
                r["receipt"] = True

        record["final"] = before
        record["terminated"] = bool(req is None and gs.game_over and gs.winner in (0, 1))
        record["truncated"] = not record["terminated"] or any(key.startswith("safety limit:") for key in rules)
        if record["terminated"]:
            record.update(winner=gs.winner + 1, reward=1 if gs.winner + 1 == job["seat"] else -1)
        if record["truncated"]:
            reasons["truncated"] += 1
            l0_failures.append("truncated")
        if record["terminated"] and gs.players[gs.winner].level >= 4:
            reasons["invalid winner"] += 1
            l0_failures.append("invalid winner")
        require(weights(model) == job["weights"], "parameter change")
    except Exception as exc:
        record["exception"] = [type(exc).__name__, str(exc)]
        reasons["exception"] += 1
        l0_failures.append(f"exception:{type(exc).__name__}:{exc}")

    l1_bad = l1_violations(rules, record.get("programs"), rows)
    for k, v in l1_bad.items():
        reasons[f"L1:{k}"] += v

    actor = [i for i, r in enumerate(rows) if r.get("source") == "model" and r.get("seat") == job["seat"]]
    if not actor:
        reasons["empty actor"] += 1
        l0_failures.append("empty actor")

    aux_rows = [i for i, r in enumerate(rows) if r.get("source") == "aux_teacher"]
    opp_rows = [i for i, r in enumerate(rows) if r.get("seat") != job["seat"]]
    if set(actor) & set(aux_rows) or set(actor) & set(opp_rows):
        l2_failures.append("actor_rows contamination")
        reasons["actor_rows contamination"] += 1

    l0_ok = not l0_failures and not record.get("exception") and record["terminated"] and not record["truncated"]
    l1_ok = not l1_bad
    l2_ok = not l2_failures
    admitted = bool(l0_ok and l1_ok and l2_ok)
    record["layered_v2"] = dict(
        version=LAYERED_V2_VERSION,
        l0_passed=l0_ok,
        l0_failures=l0_failures,
        l1_passed=l1_ok,
        l1_failures=l1_bad,
        l2_passed=l2_ok,
        l2_failures=l2_failures,
        admitted=admitted,
        actor_count=len(actor),
        aux_teacher_count=len(aux_rows),
        opponent_count=len(opp_rows),
    )
    record.update(
        status="layered_v2_admitted" if admitted else "rejected",
        actor_rows=actor if admitted else [],
        training_eligible=False,  # Formal training remains disabled in R42.
    )
    record["seal"] = digest(record)
    return record


@torch.inference_mode()
def verify_layered_v2(record, job, model, db, decks, *, replay=True, entropy_coef=0.01, opponent_model=None):
    """Independent L0/L1/L2 verifier. Raises ValueError on any violation or tampering."""
    require(record.get("job") == job, "job identity")
    _check_frozen_eval(job, model, opponent_model)
    if opponent_model is not None:
        require(replay, "frozen evaluation requires replay")
    require(record.get("training_eligible") is False, "training_eligible must remain False")
    require(record.get("seal") == digest({k: v for k, v in record.items() if k != "seal"}), "worker seal")

    # L0 fingerprints
    scope = _job_scope(job)
    require(job.get("gate_version") == LAYERED_V2_VERSION, "gate version")
    require(weights(model) == job["weights"] and not model.training
            and digest(model.card_vocab) == job["vocab"], "wrong model")
    require(job["encoding"] == model.action_encoding == arena.ACTION_ENCODING_VERSION, "wrong encoding")
    require(job.get("feature_schema_version", arena.FEATURE_SCHEMA_V1)
            == getattr(model, "feature_schema_version", arena.FEATURE_SCHEMA_V1), "wrong feature schema")
    require(job.get("policy_arch_version", arena.POLICY_ARCH_FLAT_V1)
            == getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1), "wrong policy arch")
    require(job["engine"] == arena.engine_fingerprint(), "wrong engine")
    require(job["effects"] == arena.effect_fingerprint(db, decks), "wrong effects")
    require(job["decks_sha"] == digest(decks), "wrong decks")
    require(not record.get("exception") and record.get("terminated") is True
            and record.get("truncated") is False, "L0 terminal/truncation")
    require(record.get("winner") in (1, 2)
            and record.get("reward") == (1 if record["winner"] == job["seat"] else -1), "L0 reward")

    # L1 zero-tolerance unknown rules
    l1_bad = l1_violations(record.get("rules"), record.get("programs"), record.get("rows"))
    require(not l1_bad, "L1 unknown rule violation: " + ", ".join(sorted(l1_bad)))

    # Bind resumed effect prompts to the original request, even for declined costs.
    if "yesno" in scope:
        linked = set()
        for tx in record["programs"]:
            for q in tx["requests"]:
                if q["t"] != "yesno":
                    continue
                seq = q["seq"]
                require(type(seq) is int and 0 <= seq < len(record["rows"]), "yesno parent index")
                row = record["rows"][seq]
                require(row["t"] == "yesno" and seq not in linked
                        and row["episode"] == q["episode"] == tx["episode"]
                        and type(q["tx"]) is int and row["parent"] == q["tx"] == tx["id"]
                        and row["seat"] == q["seat"] and q["answer"] is row["answer"],
                        "yesno parent link")
                if row["source"] == "model":
                    req = row["yesno_request"]
                    require(q["meta"] == req["meta"] and q["source"] == req.get("effect_source")
                            and q["pc"] == row["effect_input"]["pc"], "yesno prompt link")
                linked.add(seq)
        require(linked == {i for i, r in enumerate(record["rows"])
                           if r["t"] == "yesno" and r.get("parent") is not None}, "unbound yesno")

    mode = getattr(model, "yesno_mode", "off")
    require(job.get("yesno_mode", "off") == mode, "yesno mode mismatch")
    attack = job.get("attack_risk_version", 0)
    require(type(attack) is int and attack == getattr(model, "attack_risk_version", 0),
            "attack risk version mismatch")
    if mode != "off":
        require(replay and "yesno" in scope, "yesno_v1 requires replay and scope")
    programs_by_id = {tx["id"]: tx for tx in record["programs"]}
    if job.get("placement_mode"):
        require(replay, "placement requires replay")
    protected = {job["seat"]} if job.get("placement_mode") else set()
    if (job["opponent_mode"] == "selfplay" and protected) or getattr(opponent_model, "placement_mode", 0):
        protected.add(3 - job["seat"])
    guarded = set()
    if job.get("clock_isolation_version") or protected:
        for tx in record["programs"]:
            heuristic = 3 - job["seat"] if replay and job["opponent_mode"] == "heuristic" else None
            verify_search_risk(tx, record["rows"], heuristic_seat=heuristic)
            for event in tx.get("search_risk_v1", []):
                if event["seq"] is not None and tx["owner"] in protected:
                    guarded.add(event["seq"])
    # Walk full row chain: L0 + L2
    rows = record["rows"]
    previous = record["initial"]
    actor = []
    decisions = []
    max_prob_err = 0.0
    max_logp_err = 0.0
    split = job.get("split_placement_rng", False)
    if split:
        stream_hashes = {key: rng_hash(rng) for key, rng in _eval_rngs(job["seed"]).items()}
    for i, r in enumerate(rows):
        if split and r["source"] == "model":
            _check_eval_rng(r, stream_hashes, job["seat"])
        require(r["episode"] == job["episode"] and r["seq"] == i, "L0 episode identity")
        require(r["before"] == previous and r.get("after") and r.get("receipt") is True, "L0 state chain")
        previous = r["after"]
        src = r.get("source")
        if mode != "off" and src == "model" and r["t"] == "yesno":
            require(yn.validate(r.get("yesno_v1")) == yn.reconstruct(r, programs_by_id),
                    "yesno_v1 evidence mismatch")
        else:
            require("yesno_v1" not in r, "unexpected yesno_v1 evidence")
        owner = model if r["seat"] == job["seat"] or job["opponent_mode"] == "selfplay" else opponent_model
        if (src == "model" and r["t"] == "yesno" and getattr(owner, "direct_clock_version", 0)
                and yn.direct_clock(r["yesno_v1"])):
            require(r.get("direct_clock_v1") == "decline_level3_clock6_cost1"
                    and r["answer"] is False and r["prob"] == 1 and r["log_prob"] == 0,
                    "direct clock refusal evidence")
            tx = programs_by_id[r["parent"]]
            require(len(tx["paid"]) == 1 and tx["paid"][0] is False and not tx["moves"],
                    "direct clock payment after refusal")
        else:
            require("direct_clock_v1" not in r, "unexpected direct clock refusal")
        if protected and src == "model" and r["t"] == "choose":
            tags = [v[arena.PRIOR_COLUMN] for v in r["candidates"]]
            require(tags == ([0, -2] if i in guarded else [0] * len(tags)), "search prior mismatch")
        if r["t"] == "slot_place" and "slot_place" in scope:
            if r["seat"] != job["seat"] and job["opponent_mode"] == "heuristic":
                require(src == "opponent", "slot opponent")
            elif r["slot_fallback"] is not None:
                require(src == "aux_teacher" and r["slot_fallback"] in
                        ("open_move", "outside_entry", "frozen_teacher"), "slot fallback")
            else:
                require(src == "model", "slot ownership")
                verify_placement(r, programs_by_id[r["parent"]])
        if r["t"] == "choose" and "choose" in scope:
            opponent = r["seat"] != job["seat"] and job["opponent_mode"] == "heuristic"
            if opponent:
                require(src == "opponent", "choose opponent")
            elif r["choose_teacher_reason"] is not None:
                require(src == "aux_teacher" and r["choose_teacher_reason"] in
                        ("group", "multi_step", "no_single_contract", "unrepresented"), "choose delegation")
            else:
                require(src in ("model", "forced")
                        and r["seat_role"] == ("learner" if r["seat"] == job["seat"] else "opponent_model"),
                        "choose ownership")
                req = r["choose_request"]
                tx = programs_by_id[r["parent"]]
                matches = [q for q in tx["requests"] if q["seq"] == i]
                require(len(matches) == 1 and matches[0]["t"] == "choose"
                        and matches[0]["episode"] == job["episode"] and matches[0]["tx"] == r["parent"]
                        and matches[0]["seat"] == r["seat"] and matches[0]["pc"] == r["effect_input"]["pc"]
                        and matches[0]["uids"] == req["uids"] and matches[0]["meta"] == req["meta"]
                        and canonical(matches[0]["answer"]) == canonical(r["answer"]), "choose parent")
        if r["t"] == "yesno":
            opponent = r["seat"] != job["seat"] and job["opponent_mode"] == "heuristic"
            expected_src = "opponent" if opponent else ("model" if "yesno" in scope else "aux_teacher")
            require(src == expected_src and type(r["answer"]) is bool, "yesno ownership")
            if src == "model":
                require(r["seat_role"] == ("learner" if r["seat"] == job["seat"] else "opponent_model"),
                        "yesno role")
        if src == "aux_teacher":
            require(r["t"] in AUX_TEACHER_DECISIONS and r["t"] not in arena.LIVE_DECISIONS, "L2 unauthorized teacher")
            validate_aux_teacher(r["req_summary"], r["answer"])
        elif src == "opponent":
            require(r["seat"] != job["seat"], "L2 opponent seat mismatch")
        elif src in ("model", "forced"):
            validate_row(r, job["episode"], i, model_decisions=scope,
                         feature_schema_version=job.get("feature_schema_version", arena.FEATURE_SCHEMA_V1))
            if src == "model" and (r["seat"] == job["seat"] or opponent_model is not None):
                policy = model if r["seat"] == job["seat"] else opponent_model
                s = torch.tensor(r["state"], dtype=torch.float32)
                c = torch.tensor(r["candidates"], dtype=torch.float32)
                ids = torch.tensor(r["ids"], dtype=torch.long)
                idx = r["index"]
                if getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1) == arena.POLICY_ARCH_HIERARCHICAL_V1:
                    cats_t = torch.tensor([r["categories"]], dtype=torch.long)
                    mask_t = torch.tensor([r["mask"]], dtype=torch.bool)
                    mix_eps = float(job.get("category_mix_eps", 0.0))
                    require(abs(float(r.get("category_mix_eps", 0.0)) - mix_eps) <= 1e-9, "L0 category_mix_eps mismatch")
                    logp, cat_lp, within_lp, val = policy.policy_distribution(
                        s[None], c[None], ids[None], categories=cats_t, mask=mask_t,
                        category_mix_eps=mix_eps, yesno_v1=yn.batch([r.get("yesno_v1")]),
                    )
                    _check_payment_support(logp, mask_t, cats_t, [r])
                    probs = logp[0].exp()
                    require(abs(float(probs[mask_t[0]].sum()) - 1.0) <= 1e-5, "L0 probability sum")
                    cat_id = r["categories"][idx]
                    p_re = float(probs[idx])
                    lp_re = float(logp[0, idx])
                    decomp_err = abs(lp_re - (float(cat_lp[0, cat_id]) + float(within_lp[0, idx])))
                    require(decomp_err <= 1e-5, f"L0 hierarchical decomposition error: {decomp_err}")
                    require(abs(float(cat_lp[0, cat_id].exp()) - r["cat_prob"]) <= 1e-5, "L0 cat_prob mismatch")
                    require(abs(float(within_lp[0, idx].exp()) - r["within_prob"]) <= 1e-5, "L0 within_prob mismatch")
                    require(abs(float(val[0]) - r["value"]) <= 1e-5, "L0 value mismatch")
                else:
                    logits, _ = policy(s[None], c[None], ids[None])
                    require(torch.isfinite(logits).all().item(), "L0 nonfinite logits")
                    probs = logits[0].softmax(0)
                    p_re = float(probs[idx])
                    lp_re = math.log(p_re)
                p_err = abs(p_re - r["prob"])
                lp_err = abs(lp_re - r["log_prob"])
                max_prob_err = max(max_prob_err, p_err)
                max_logp_err = max(max_logp_err, lp_err)
                require(p_err <= 1e-5 and lp_err <= 1e-5, f"L0 probability recomputation error: {lp_err}")
                if r["seat"] == job["seat"]:
                    actor.append(i)
                    decisions.append(arena.Decision(s, c, idx, ids))
        else:
            raise ValueError(f"unknown row source: {src}")

    require(previous == record["final"], "L0 final state mismatch")
    require(actor and actor == record["actor_rows"], "L2 actor_rows mismatch")
    require(all(rows[i]["source"] == "model" and rows[i]["seat"] == job["seat"] for i in actor),
            "L2 teacher contamination in actor_rows")

    # Batch log_prob & no-grad diagnostic loss verification
    episodes = [(record["reward"], decisions)]
    states, candidates, ids, mask, actions, returns = arena.prepare_update_batch(model, episodes)
    logged_lp = torch.tensor([rows[i]["log_prob"] for i in actor], dtype=torch.float32)
    if getattr(model, "policy_arch_version", arena.POLICY_ARCH_FLAT_V1) == arena.POLICY_ARCH_HIERARCHICAL_V1:
        cats_pad = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(rows[i]["categories"], dtype=torch.long) for i in actor],
            batch_first=True,
        )
        mix_eps = float(job.get("category_mix_eps", 0.0))
        logp_batch, _, _, values = model.policy_distribution(
            states, candidates, ids, categories=cats_pad, mask=mask,
            yesno_v1=yn.batch([rows[i].get("yesno_v1") for i in actor]),
            category_mix_eps=mix_eps,
        )
        _check_payment_support(logp_batch, mask, cats_pad, [rows[i] for i in actor])
        require(torch.isfinite(values).all().item(), "L0 batch nonfinite")
        batch_lp = logp_batch.gather(1, actions[:, None]).squeeze(1)
        batch_lp_err = float((batch_lp - logged_lp).abs().max().item())
        batch_lp_tol = 2e-5 if getattr(model, "network_version", 1) >= 2 else 1e-5
        require(batch_lp_err <= batch_lp_tol, f"L0 batch log_prob error: {batch_lp_err}")
        probs_batch = torch.where(mask, logp_batch.exp(), torch.zeros_like(logp_batch))
        safe_lp = torch.where(mask & ~torch.isneginf(logp_batch), logp_batch, 0.)
        entropy = -(probs_batch * safe_lp).sum(1).mean()
        advantage = (returns - values.detach()).clamp(-2, 2)
        diag_loss = float((-(advantage * batch_lp).mean() - entropy_coef * entropy
                           + 0.5 * torch.nn.functional.smooth_l1_loss(values, returns)).item())
    else:
        logits, values = model(states, candidates, ids)
        require(torch.isfinite(logits).all().item() and torch.isfinite(values).all().item(), "L0 batch nonfinite")
        cat = torch.distributions.Categorical(logits=logits.masked_fill(~mask, -torch.inf))
        batch_lp = cat.log_prob(actions)
        batch_lp_err = float((batch_lp - logged_lp).abs().max().item())
        require(batch_lp_err <= 1e-5, f"L0 batch log_prob error: {batch_lp_err}")
        diag_loss = arena.diagnostic_loss(model, episodes, False, entropy_coef)
    require(math.isfinite(diag_loss), "L0 diagnostic loss nonfinite")

    lv2 = record.get("layered_v2") or {}
    require(lv2.get("admitted") is True and record.get("status") == "layered_v2_admitted", "not admitted")

    if replay:
        replayed = collect_layered_v2(job, db, decks, model, opponent_model=opponent_model)
        _check_frozen_eval(job, model, opponent_model)
        require(replayed == record and replayed["seal"] == record["seal"], "L0 replay mismatch")

    return dict(
        actor_count=len(actor),
        max_prob_err=max_prob_err,
        max_logp_err=max(max_logp_err, batch_lp_err),
        diagnostic_loss=diag_loss,
        training_eligible=False,
    )
