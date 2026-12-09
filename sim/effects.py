"""Effect DSL interpreter (subset).

Semantics are ported from Assets/Scripts/DeckCard_EffectResolution.cs.
Unknown commands are logged as unsupported rather than crashing.
"""
from __future__ import annotations

import re

from state import CardInst, PlayerState, Zone

LOCATIONS = {
    "deck": "deck", "hand": "hand", "clock": "clock", "level": "level",
    "stock": "stock", "waitingroom": "wr", "wr": "wr", "memory": "memory",
    "climax": "climax", "climaxzone": "climax", "stage": "stage",
    "centerstage": "center", "backstage": "back",
}


def split_args(s: str):
    return [p.strip() for p in s.split("&&")] if s else []


class Ctx:
    def __init__(self, source: CardInst | None, owner: PlayerState):
        self.source = source
        self.owner = owner
        self.targets: list[CardInst] = []
        self.saved: list[CardInst] = []
        self.x = 0
        self.answer = None
        self.message = ""
        self.unsupported: list[str] = []


class EffectRuntime:
    def __init__(self, engine):
        self.eng = engine
        self.gs = engine.gs

    # ------------------------------------------------------------------
    def zone_of(self, owner: PlayerState, loc: str):
        key = LOCATIONS.get(loc.lower())
        if key is None:
            return None
        if key == "stage":
            return [c for c in owner.all_stage_cards()]
        if key == "level":
            return owner.level_zone
        if key == "center":
            return list(owner.center_stage())
        if key == "back":
            return list(owner.back_stage())
        if key == "deck":
            return owner.deck
        return getattr(owner, key, None)

    def owned_cards(self, owner: PlayerState, loc: str) -> list[CardInst]:
        z = self.zone_of(owner, loc)
        if isinstance(z, list):
            return z
        if z is None:
            return []
        return z.cards

    # ------------------------------------------------------------------
    def cond(self, clause: str, ctx: Ctx, target: CardInst | None = None) -> bool:
        clause = clause.strip()
        if not clause:
            return True
        if clause in ("Yes",):
            return bool(ctx.answer)
        if clause in ("No",):
            return not ctx.answer
        if clause.startswith("Not "):
            return not self.cond(clause[4:], ctx, target)
        if clause.startswith("IfOwner "):
            return self.cond(clause[8:], ctx, ctx.source)
        if clause.startswith("StageContains"):
            m = re.match(r"StageContains (\d+)( Other)?(?: && (.*))?", clause)
            if not m:
                return True
            n = int(m.group(1))
            other = bool(m.group(2))
            sub = m.group(3) or ""
            cnt = 0
            for c in ctx.owner.all_stage_cards():
                if other and c is ctx.source:
                    continue
                if sub and not self.cond(sub, ctx, c):
                    continue
                cnt += 1
            return cnt >= n
        raw_parts = split_args(clause)
        parts = []
        for part in raw_parts:
            if parts and parts[-1].startswith("StageContains") and part.startswith("NameContains"):
                parts[-1] = parts[-1] + " && " + part
            else:
                parts.append(part)
        for part in parts:
            neg = part.startswith("Not ")
            if neg:
                part = part[4:]
            words = part.split()
            ok = True
            head = words[0]
            if head in ("Other", "Self"):
                ok = (target is not None and (target is not ctx.source)) if head == "Other" else (target is ctx.source)
            elif head == "MyTurn":
                ok = self.gs.turn == ctx.owner.idx
            elif head == "OpponentsTurn":
                ok = self.gs.turn != ctx.owner.idx
            elif head == "HasTrait":
                traits = part.split(maxsplit=1)[1].split("|") if len(part.split()) > 1 else []
                ok = target is not None and any(t in target.card.traits for t in traits)
            elif head == "NameContains":
                names = part.split(maxsplit=1)[1].split("|")
                ok = target is not None and any(n in target.card.name for n in names)
            elif head == "StageContains":
                # StageContains <n> <Other> <NameContains ...>
                m = re.match(r"StageContains (\d+)(?: Other)? (.*)", part)
                if m:
                    n = int(m.group(1))
                    sub = m.group(2)
                    cnt = 0
                    for c in ctx.owner.all_stage_cards():
                        if c is ctx.source:
                            continue
                        if m.group(2).startswith("NameContains"):
                            if self.cond(sub, ctx, c):
                                cnt += 1
                        elif sub.startswith("HasTrait"):
                            if self.cond(sub, ctx, c):
                                cnt += 1
                        else:
                            cnt += 1
                    ok = cnt >= n
            elif head == "HasTrigger":
                trig = part.split()[1] if len(part.split()) > 1 else ""
                ok = target is not None and trig.lower() in (target.card.trigger or "").lower()
            elif head == "Level":
                ok = target is not None and target.card.level == int(words[1])
            elif head == "HasCategory":
                ok = target is not None and target.card.cat == words[1]
            else:
                ok = True  # unknown clause: be permissive
            if neg:
                ok = not ok
            if not ok:
                return False
        return True

    # ------------------------------------------------------------------
    def run(self, body: list[str], source: CardInst | None, owner: PlayerState,
            targets: list[CardInst] | None = None, optional: bool = True,
            mode: str = "active"):
        ctx = Ctx(source, owner)
        if targets:
            ctx.targets = list(targets)
        yield from self._exec(body, 0, len(body), ctx, mode)
        return ctx

    def _exec(self, lines, i, end, ctx: Ctx, mode):
        while i < end:
            raw = lines[i]
            line = raw.strip()
            i += 1
            if not line or line in ("{", "}"):
                continue
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()

            if cmd in ("If", "IfOther", "IfSelf", "IfTarget", "IfNot"):
                cond_ok = self.cond(rest, ctx)
                ok = cond_ok if cmd != "IfNot" else not cond_ok
                j = self._find_block_end(lines, i, end)
                if ok:
                    yield from self._exec(lines, i + 1, j, ctx, mode)
                i = j + 1
                continue

            if cmd == "Else":
                return

            if cmd == "Question" or cmd == "Question_Obvious":
                if mode == "static":
                    continue
                req = {"t": "yesno", "p": ctx.owner.idx + 1, "amt": 1,
                       "opt": 1, "meta": rest}
                ans = yield from self.eng.ask(req)
                ctx.answer = bool(ans)
                continue

            if cmd == "AIChoice" and mode == "static":
                continue

            if cmd == "TargetLocation":
                loc = rest.split()[0] if rest else ""
                ctx.targets = [c for c in self.owned_cards(ctx.owner, loc)]
            elif cmd in ("TargetSelf", "AddSelfToTargets"):
                if ctx.source is not None:
                    ctx.targets = [ctx.source]
            elif cmd in ("TargetOther", "TargetOpponent"):
                if mode == "static":
                    continue
                opp = self.gs.players[1 - ctx.owner.idx]
                ctx.targets = list(opp.all_stage_cards())
            elif cmd == "TargetTop":
                parts = rest.split()
                loc = parts[0] if parts else ""
                n = 1
                if len(parts) > 1:
                    try:
                        n = int(parts[1])
                    except ValueError:
                        n = 1
                cards = self.owned_cards(ctx.owner, loc)
                ctx.targets = cards[:n]
            elif cmd == "TargetBottom":
                parts = rest.split()
                loc = parts[0] if parts else ""
                n = 1
                if len(parts) > 1:
                    try:
                        n = int(parts[1])
                    except ValueError:
                        n = 1
                cards = self.owned_cards(ctx.owner, loc)
                ctx.targets = cards[-n:] if n else []
            elif cmd == "SaveTargets":
                ctx.saved = list(ctx.targets)
            elif cmd == "AddSavedToCurrentTargets":
                ctx.targets = list(ctx.targets) + [c for c in ctx.saved if c not in ctx.targets]
            elif cmd == "Exchange":
                if mode != "static" and len(ctx.targets) >= 2:
                    a, b = ctx.targets[0], ctx.targets[1]
                    za, zb = self.gs.zone_of(a), self.gs.zone_of(b)
                    if za is not None and zb is not None:
                        self.gs.move(a, zb)
                        self.gs.move(b, za)
            elif cmd == "IfOwner":
                cond_ok = False
                if ctx.targets:
                    loc = rest.split()[1] if len(rest.split()) > 1 else ""
                    z = self.zone_of(ctx.owner, loc) if loc else None
                    cond_ok = all(c.owner == ctx.owner.idx for c in ctx.targets)
                    if isinstance(z, list):
                        cond_ok = cond_ok and all(c in z for c in ctx.targets)
                    elif z is not None:
                        cond_ok = cond_ok and all(c in z.cards for c in ctx.targets)
                j = self._find_block_end(lines, i, end)
                if cond_ok:
                    yield from self._exec(lines, i + 1, j, ctx, mode)
                i = j + 1
                continue
            elif cmd == "MultipleChoiceQuestion":
                if mode == "static":
                    continue
                ans = yield from self.eng.ask({"t": "multi", "p": ctx.owner.idx + 1,
                                               "amt": 1, "meta": rest[:60],
                                               "ids": []})
                ctx.answer = ans[0] if ans else 0
            elif cmd == "TargetMyCharacterInBattle":
                att = self.eng.attacking
                if att:
                    ctx.targets = [att]
            elif cmd == "NarrowTargets":
                target = ctx.targets[0] if ctx.targets else None
                kept = []
                for c in ctx.targets:
                    if self.cond(rest, ctx, c) or target is None:
                        kept.append(c)
                if mode != "static":
                    ctx.targets = kept
            elif cmd in ("ChooseCharacterFromTargets", "ChooseCharactersFromTargets",
                         "ChooseCardsFromTargets"):
                if mode == "static":
                    continue
                n = 1
                if cmd == "ChooseCharactersFromTargets":
                    try:
                        n = int(rest.split()[0]) if rest.split() else 1
                    except ValueError:
                        n = 1
                opts = ctx.targets
                if not opts:
                    continue
                if n >= len(opts):
                    ctx.targets = opts
                else:
                    idxs = yield from self.eng.ask({
                        "t": "choose", "p": ctx.owner.idx + 1, "amt": n,
                        "meta": rest, "ids": [c.id for c in opts]})
                    ctx.targets = [opts[k] for k in (idxs or [])][:n]
            elif cmd == "GainPower":
                self._numeric(cmd, rest, ctx, mode)
            elif cmd in ("GainLevel", "LoseLevel", "GainSoul", "LoseSoul", "GainPowerAll"):
                self._numeric(cmd, rest, ctx, mode)
            elif cmd == "PayCost":
                if mode != "static":
                    try:
                        amount = int(rest.split()[0])
                    except (ValueError, IndexError):
                        amount = 0
                    if amount > 0:
                        self.eng.pay_cost(ctx.owner, amount)
            elif cmd == "DrawCard":
                if mode != "static":
                    n = self._int(rest, 1)
                    for _ in range(n):
                        self.eng.draw(ctx.owner)
            elif cmd == "Mill":
                if mode != "static":
                    n = self._int(rest, 1)
                    for _ in range(n):
                        if ctx.owner.deck.size:
                            self.gs.move(ctx.owner.deck.top, ctx.owner.wr)
            elif cmd == "Discard":
                if mode != "static":
                    n = self._int(rest, 1)
                    for _ in range(n):
                        if not ctx.owner.hand.size:
                            break
                        self.gs.move(ctx.owner.hand.top, ctx.owner.wr)
            elif cmd == "Burn":
                if mode != "static":
                    n = self._int(rest, 1)
                    opp = self.gs.players[1 - ctx.owner.idx]
                    yield from self.eng.take_damage(opp, n, ctx.source)
            elif cmd in ("MoveCard", "MoveCardToBottom"):
                if mode != "static":
                    loc = rest.split()[0] if rest else "waitingroom"
                    zone = self.zone_of(ctx.owner, loc)
                    for c in list(ctx.targets)[:1]:
                        if isinstance(zone, list):
                            self.gs.move(c, ctx.owner.stage["mid"] if loc.lower() == "stage" else ctx.owner.wr)
                        elif zone is not None:
                            self.gs.move(c, zone)
            elif cmd in ("SearchDeck", "SearchLocationForTargets", "OpponentSearchLocationForTargets"):
                if mode != "static":
                    yield from self._search_impl(cmd, rest, ctx)
            elif cmd == "PutTheRestIntoTheWaitingRoom":
                pass
            elif cmd == "PlaceOnStage":
                if mode != "static":
                    yield from self._place_on_stage(rest, ctx)
            elif cmd == "Revive":
                if mode != "static":
                    yield from self._revive(ctx)
            elif cmd == "Brainstorm":
                if mode != "static":
                    yield from self._brainstorm(rest, ctx)
            elif cmd in ("Peek", "Reveal", "EndPeek"):
                pass
            elif cmd == "Message":
                pass
            elif cmd == "DontStand":
                for c in ctx.targets:
                    c.dont_stand = True
            elif cmd == "SetXValue":
                ctx.x = self._int(rest, 0)
            elif cmd in ("UntilEndOfOpponentsTurn", "UntilEndOfTurn", "TimesPerTurn"):
                pass
            elif cmd == "GainEffect":
                j = self._find_block_end(lines, i, end)
                yield from self._exec(lines, i + 1, j, ctx, mode)
                i = j + 1
            elif cmd == "GainSpecialEffect":
                pass
            elif cmd in ("SearchWaitingRoom", "OpponentSearchWaitingRoom"):
                if mode != "static":
                    yield from self._search_impl(cmd, rest, ctx)
            elif cmd == "ForcePayCost":
                if mode != "static":
                    self.eng.pay_cost(ctx.owner, self._int(rest, 1))
            elif cmd in ("RevealUpTo", "RevealTargets", "Reorder", "View", "AIChoice",
                         "Text", "MessageLine", "SetTargets"):
                pass
            elif cmd == "SetXToNumberOfCharacters":
                cnt = 0
                for c in ctx.owner.all_stage_cards():
                    if rest and not self.cond(rest, ctx, c):
                        continue
                    cnt += 1
                ctx.x = cnt
            elif cmd == "MultiplyXValue":
                ctx.x = int(ctx.x) * self._int(rest, 1)
            elif cmd == "ShuffleLocation":
                loc = rest.split()[0] if rest else ""
                z = self.zone_of(ctx.owner, loc)
                if isinstance(z, Zone):
                    z.shuffle(self.gs.rng)
            elif cmd == "BlindStock":
                if mode != "static":
                    for _ in range(self._int(rest, 1)):
                        if ctx.owner.deck.size:
                            self.gs.move(ctx.owner.deck.top, ctx.owner.stock)
            elif cmd in ("StockSwap", "GainSpecialEffect"):
                pass
            elif cmd == "Repeat":
                n = int(ctx.x or 0) if (not rest or rest.upper() == "X") else self._int(rest, 0)
                j = self._find_block_end(lines, i, end)
                for _ in range(max(0, min(n, 20))):
                    yield from self._exec(lines, i + 1, j, ctx, mode)
                i = j + 1
            elif cmd == "AddToXValue":
                ctx.x = int(ctx.x or 0) + self._int(rest, 0)
            elif cmd == "ChooseCard":
                if mode != "static" and ctx.targets:
                    ctx.targets = sorted(ctx.targets, key=lambda c: -c.power())[:1]
            elif cmd == "Change":
                ctx.unsupported.append("Change")
            else:
                ctx.unsupported.append(line)

    def _int(self, rest, default=0):
        try:
            return int(rest.split()[0])
        except (ValueError, IndexError):
            return default

    def _numeric(self, cmd, rest, ctx: Ctx, mode):
        val = self._int(rest, 0)
        kind = {"GainPower": "power", "GainLevel": "level", "LoseLevel": "level",
                "GainSoul": "soul", "LoseSoul": "soul", "GainPowerAll": "power"}.get(cmd, "power")
        if cmd.startswith("Lose"):
            val = -val
        if mode == "static":
            for c in ctx.targets:
                c.static_bonus[kind] = c.static_bonus.get(kind, 0) + val
        else:
            for c in ctx.targets:
                c.temp_bonus[kind] = c.temp_bonus.get(kind, 0) + val
                c.temp_turn = ctx.owner.idx

    def _find_block_end(self, lines, i, end):
        depth = 0
        for j in range(i, end):
            s = lines[j].strip()
            if s == "{":
                depth += 1
            elif s == "}":
                depth -= 1
                if depth == 0:
                    return j
        return end - 1

    # ------------------------------------------------------------------
    def _search_impl(self, cmd, rest, ctx: Ctx):
        # SearchDeck <n> <CardRequirement> / SearchLocationForTargets <loc> <n> <req>
        parts = rest.split()
        loc = "waitingroom"
        n = 1
        for p in parts:
            if p.lower() in LOCATIONS:
                loc = p
                parts.remove(p)
                break
        for p in parts:
            if p.isdigit():
                n = int(p)
                parts.remove(p)
                break
        req = " ".join(parts)
        pool = self.owned_cards(ctx.owner, loc)
        matches = [c for c in pool if self.cond(req, ctx, c)] if req else list(pool)
        if not matches:
            return
        matches.sort(key=lambda c: -(c.card.level * 1000 + c.card.power + c.card.cost * 100))
        chosen = matches[:n]
        if pool is not None and ctx.source is not None:
            for c in chosen:
                self.gs.move(c, ctx.owner.hand)
            # rest of the searched zone: deck -> wr for simplicity
            if loc == "deck":
                for c in list(pool):
                    if c not in chosen:
                        self.gs.move(c, ctx.owner.wr)
        ctx.targets = chosen
        if False:
            yield

    def _place_on_stage(self, rest, ctx: Ctx):
        slot = "mid"
        for s in ("left", "mid", "right"):
            if ctx.owner.stage[s].size == 0:
                slot = s
                break
        for c in ctx.targets[:1]:
            self.gs.move(c, ctx.owner.stage[slot])
            c.pos = 0
            c.on_stage = True
        if False:
            yield

    def _revive(self, ctx: Ctx):
        pool = [c for c in ctx.owner.wr.cards if c.card.cat == "Character"]
        if pool:
            c = pool[0]
            slot = "mid"
            for s in ("left", "mid", "right"):
                if ctx.owner.stage[s].size == 0:
                    slot = s
                    break
            self.gs.move(c, ctx.owner.stage[slot])
            c.pos = 1
            c.on_stage = True
        if False:
            yield

    def _brainstorm(self, rest, ctx: Ctx):
        n = self._int(rest, 1)
        revealed = []
        for _ in range(n):
            if ctx.owner.deck.size == 0:
                self.eng.refresh(ctx.owner)
            if ctx.owner.deck.size:
                c = ctx.owner.deck.top
                revealed.append(c)
                self.gs.move(c, self.gs.trigger_zone)
        # simplistic: any climax gives 1 stock (real rule: damage to self)
        has_climax = any(c.card.cat == "Climax" for c in revealed)
        while self.gs.trigger_zone.size:
            self.gs.move(self.gs.trigger_zone.top, ctx.owner.wr)
        if has_climax:
            self.gs.trigger_zone.cards.clear()
        if False:
            yield
