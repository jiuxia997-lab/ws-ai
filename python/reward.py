"""Weiss Schwarz reward shaping v2 — a detailed, component-based reward for the
model player (player 1).

Design goals
------------
1. **Win is what matters**: the terminal signal (±1) dominates; every shaping
   term is bounded so that a full game's shaping never exceeds
   ``shaping_clip`` (~0.9).  This keeps the policy from farming shaping.
2. **Every term maps to a real rule**, not to an arbitrary number:
   damage/cancel (4.10), level-up / level-3 soul bonus, refresh (9.2/9.9),
   climax density (4.10.1.2), stock economy (8.4), hand limit (3.3.3),
   combo (8.12), encore (10.2).
3. **Context aware**: damage is not symmetric.  Taking damage at level 0-1 is
   how you level up (and level 3 grants +1 soul to your whole board), while
   taking damage at level 3 is one step from defeat.  Damage dealt to a
   level-3 opponent is worth much more because it is lethal pressure.
4. **User's core insight**: climax density decides whether an *entire attack*
   is cancelled, so density is a first-class term, both absolute (vs the 0.2
   baseline) and relative to the opponent's density.

Signals are read from the bridge request ``me``/``op`` blocks (RemoteAI.cs):
lv, clk, stk, hnd, dk, wr, mem, clx, stkclimax, dkclimax, combo, stage[].

All weights live in ``trainer/config/reward.json``; defaults are in
``DEFAULTS`` below so old configs keep working.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

DEFAULTS = {
    # terminal
    "win": 1.0,
    # damage economy (per point of clock damage)
    "damage_dealt": 0.07,
    "damage_taken": 0.07,
    # multipliers by own level [lv0, lv1, lv2, lv3]
    "damage_taken_level_mult": [0.3, 0.5, 1.0, 1.8],
    # extra multiplier for damage dealt to a higher-level opponent
    "damage_dealt_level_bonus": 0.35,
    # extra multiplier when taking damage in the level-up danger zone
    "damage_taken_danger_mult": 1.3,
    # crossing to level 3 (all characters +1 soul)
    "level3_bonus": 0.05,
    # card advantage: hand + stage, weights are card-equivalents
    "card_diff": 0.006,
    "hand_weight": 0.5,
    "stage_weight": 1.0,
    # stock economy
    "stock": 0.004,
    "stock_cap": 12,
    "stock_climax_penalty": 0.02,
    "stock_climax_bonus": 0.01,
    # climax density (the core of this game)
    "refresh_density": 3.0,
    "density_baseline": 0.2,
    "density_edge": 0.6,
    # combo damage
    "combo": 0.06,
    # reversing an opponent character (board kill)
    "kill": 0.03,
    # hand overflow at end of turn is wasted resource
    "hand_overflow_penalty": 0.01,
    # hard bound on total shaping per game (terminal excluded)
    "shaping_clip": 0.9,
}


def _stage_count(zone: dict | None) -> int:
    if not zone:
        return 0
    return sum(1 for c in zone.get("stage") or () if c)


def _density(zone: dict | None) -> float | None:
    if not zone:
        return None
    dk = int(zone.get("dk") or 0)
    dc = zone.get("dkclimax")
    if dk <= 0 or dc is None:
        return None
    return min(float(dc) / float(dk), 1.0)


class RewardModel:
    def __init__(self, cfg: dict):
        merged = dict(DEFAULTS)
        merged.update(cfg or {})
        self.cfg = merged

    # ---------------------------------------------------------------- helpers
    def _dealt_mult(self, op_lv: int) -> float:
        return 1.0 + self.cfg["damage_dealt_level_bonus"] * max(0, op_lv - 1)

    def _taken_mult(self, me_lv: int, me_clk: int) -> float:
        mults = self.cfg["damage_taken_level_mult"]
        lv = max(0, min(int(me_lv), len(mults) - 1))
        m = float(mults[lv])
        if me_lv >= 2 and me_clk >= 6:
            m *= float(self.cfg["damage_taken_danger_mult"])
        return m

    # ------------------------------------------------------------------- step
    def step(self, prev: dict | None, me: dict, op: dict) -> dict:
        """Reward components between two consecutive player-1 decisions."""
        out: dict[str, float] = defaultdict(float)
        if prev is None:
            return dict(out)

        pm, po = prev.get("me") or {}, prev.get("op") or {}
        cfg = self.cfg

        # ---- damage economy -------------------------------------------------
        dealt = max(0, int(op.get("clk") or 0) - int(po.get("clk") or 0))
        taken = max(0, int(me.get("clk") or 0) - int(pm.get("clk") or 0))
        if dealt:
            out["damage_dealt"] = (
                cfg["damage_dealt"] * dealt * self._dealt_mult(int(op.get("lv") or 0))
            )
        if taken:
            out["damage_taken"] = -(
                cfg["damage_taken"] * taken * self._taken_mult(int(me.get("lv") or 0),
                                                               int(me.get("clk") or 0))
            )

        # ---- level-3 soul bonus --------------------------------------------
        if int(me.get("lv") or 0) >= 3 > int(pm.get("lv") or 0):
            out["level3"] = cfg["level3_bonus"]

        # ---- card advantage (hand + board presence) -------------------------
        def adv(z: dict) -> float:
            return cfg["hand_weight"] * int(z.get("hnd") or 0) + cfg["stage_weight"] * _stage_count(z)

        out["card"] = cfg["card_diff"] * (adv(me) - adv(op) - (adv(pm) - adv(po)))

        # ---- stock economy ---------------------------------------------------
        stk = min(int(me.get("stk") or 0), int(cfg["stock_cap"]))
        pstk = min(int(pm.get("stk") or 0), int(cfg["stock_cap"]))
        if stk != pstk:
            out["stock"] = cfg["stock"] * (stk - pstk)
        d_stock = int(me.get("stkclimax") or 0) - int(pm.get("stkclimax") or 0)
        if d_stock > 0:
            out["stock_climax"] -= cfg["stock_climax_penalty"] * d_stock
        elif d_stock < 0:
            out["stock_climax"] += cfg["stock_climax_bonus"] * (-d_stock)

        # ---- climax density on refresh --------------------------------------
        pdk, cdk = int(pm.get("dk") or 0), int(me.get("dk") or 0)
        if cdk >= pdk + 5 and cdk > 0:
            density = int(me.get("dkclimax") or 0) / cdk
            baseline = float(cfg["density_baseline"])
            out["refresh"] = cfg["refresh_density"] * (density - baseline)
            op_density = _density(op)
            if op_density is not None:
                out["density_edge"] = cfg["density_edge"] * (density - op_density)
            out["_density"] += density
            out["_refreshes"] += 1.0
            print(f"[reward] refresh dk={cdk} climax={int(me.get('dkclimax') or 0)} "
                  f"density={density:.3f}", flush=True)

        # ---- board kill ------------------------------------------------------
        lost = _stage_count(po) - _stage_count(op)
        if lost > 0:
            out["kill"] = cfg["kill"] * lost

        # ---- hand overflow ---------------------------------------------------
        over = int(me.get("hnd") or 0) - 7
        if over > 0:
            out["hand_overflow"] = -cfg["hand_overflow_penalty"] * over

        return dict(out)

    def terminal(self, won: bool) -> float:
        return float(self.cfg["win"]) * (1.0 if won else -1.0)


class RewardTracker:
    """Accumulates per-game reward and writes one record per finished game."""

    def __init__(self, model: RewardModel, log_path: str | Path | None = None):
        self.model = model
        self.log_path = Path(log_path) if log_path else None
        self.game: int | None = None
        self.acc: dict[str, float] = defaultdict(float)
        self.prev: dict | None = None
        self.combo = 0
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, rec: dict) -> None:
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _flush_previous(self, last) -> None:
        if self.game is None:
            return
        won = last in (1, "1", "p1")
        cfg = self.model.cfg
        comps = {k: v for k, v in self.acc.items() if not k.startswith("_")}
        diag = {k: v for k, v in self.acc.items() if k.startswith("_")}
        combo_bonus = float(cfg.get("combo", 0.0)) * self.combo
        shaping = sum(comps.values()) + combo_bonus
        clip = float(cfg.get("shaping_clip") or 0.0)
        if clip > 0:
            shaping = max(-clip, min(clip, shaping))
        total = shaping + self.model.terminal(won)
        rec = {
            "game": self.game,
            "result": "p1" if won else "p2",
            "total": round(total, 4),
            "shaping": round(shaping, 4),
            "combo": self.combo,
            "combo_bonus": round(combo_bonus, 4),
            **{k: round(v, 4) for k, v in comps.items()},
        }
        refreshes = diag.get("_refreshes", 0.0)
        if refreshes:
            rec["refreshes"] = int(refreshes)
            rec["density_mean"] = round(diag.get("_density", 0.0) / refreshes, 4)
        self._write(rec)
        self.acc = defaultdict(float)
        self.combo = 0
        self.prev = None

    def observe(self, req: dict) -> dict | None:
        """Feed every bridge request; only player-1 requests move the tracker."""
        if int(req.get("p") or 0) != 1:
            return None
        g = req.get("g")
        if g is None:
            return None
        if self.game is None:
            self.game = int(g)
        elif int(g) != self.game:
            self._flush_previous(req.get("last"))
            self.game = int(g)
            self.prev = None
        me = req.get("me") or {}
        op = req.get("op") or {}
        comps = self.model.step(self.prev, me, op)
        for k, v in comps.items():
            self.acc[k] += v
        self.combo = int(me.get("combo") or 0)
        self.prev = {"me": me, "op": op}
        return comps

    def close(self, last=None) -> None:
        self._flush_previous(last)


def load_config(path: str | Path | None) -> RewardModel:
    cfg: dict = {}
    if path and Path(path).exists():
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return RewardModel(cfg)
