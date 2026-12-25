"""WS-AI R170 Phase 2: Determinized Within-Turn AlphaZero Search (`SP5_V1 + Search` vs `SP5`).

100% Pure AlphaZero (0% human heuristics, 0% weak teacher, fb == 0, 0% deck-peeking):
- At every key tactical decision (`main_action`, `yesno`, `clock`, `level`, `climax_play`,
  `attack_choice`, `choose`), proposes candidate actions from `SP5` prior (ALWAYS including BOTH
  True/False for `yesno` to obliterate saturation, and `pass`/`skip` for `main_action`/`clock`/`climax_play`).
- Forks the game via exact prefix replay, applies candidate `a_i`, SHUFFLES both players' hidden
  decks with K independent determinization seeds (strict imperfect-information fairness!), rolls
  forward with greedy `SP5` until the end of the current turn (`gs.turn != start_turn` or terminal),
  and evaluates the end-of-turn state using the calibrated Value Network `R170_v3_V1`!
- Benchmarks `SP5_V1 + WithinTurnSearch` vs raw `R168_v3_SP5` in a paired 128-game 8-deck H2H match
  (all 8 decks, swapped seats & first-player, 100% ZERO_TEACHER_SCOPE, fb == 0) and logs
  yesno decline rate, attack frequency, and per-decision latency.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
OUT = BASE / "r170" / "value_and_search"
V1_PATH = OUT / "r170_v3_V1.pt"
SP5_PATH = BASE / "r168" / "elo_gated_ppo" / "r168_v3_SP5.pt"

sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))
import arena as a  # noqa: E402
import cards  # noqa: E402
import training_gate as g  # noqa: E402

DECK_POOL = ["tuizi", "xingta", "airen_v2", "hyj", "mxd", "8yfc", "8ytjll", "gay"]
SEARCH_DECISIONS = frozenset(("main_action", "yesno", "clock", "level", "climax_play", "attack_choice", "choose"))

_DB = None
_DECKS = None
_V1 = None
_SP5 = None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _init_worker(v1_path: str, sp5_path: str):
    global _DB, _DECKS, _V1, _SP5
    torch.set_num_threads(1)
    root = Path(os.environ["WS_GAME_ROOT"])
    _DB = cards.CardDB(root / "Weiss Schwarz_Data/StreamingAssets/Cards")
    _DECKS = a.load_decks(_DB, root, DECK_POOL)
    _V1 = a.build_model_from_checkpoint(a.load_checkpoint(Path(v1_path))).eval().requires_grad_(False)
    _SP5 = a.build_model_from_checkpoint(a.load_checkpoint(Path(sp5_path))).eval().requires_grad_(False)


def _make_eng(pair, seed):
    gs = g.ObservedState(_DB, [_DECKS[pair[0]], _DECKS[pair[1]]], seed=seed)
    gs.moves = []
    eng = g.StrictEngine(gs, seed, deck_reorder=True)
    eng.clock_audit = True
    eng.slot_enabled = True
    eng.protected_seats = {1, 2}
    eng.rule_audit = Counter()
    eng.episode = f"r170s-{seed}"
    eng.rows = [{"seq": 0}]
    eng.attack_observer = lambda *r: None
    return gs, eng


@torch.inference_mode()
def _eval_state_value(model, eng, req, perspective_seat: int) -> float:
    """Evaluate calibrated V(s) from perspective_seat (1 or 2)."""
    acts = a.enumerate_actions(eng, req)
    if not acts:
        return 0.0
    s, _ = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
    v = float(model.critic(model.critic_encoder(s.unsqueeze(0))).squeeze().item())
    return v if req["p"] == perspective_seat else -v


@torch.inference_mode()
def _within_turn_rollout_value(pair, ep_seed, first, prefix_answers, branch_answer,
                               seat: int, start_turn: int, det_seed: int) -> float:
    """Fork via exact prefix replay, apply branch_answer, determinize hidden decks, roll to end of turn."""
    gs, eng = _make_eng(pair, ep_seed)
    p1 = a.ArenaDriver(eng, _V1, torch.Generator().manual_seed(det_seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _V1, torch.Generator().manual_seed(det_seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    try:
        for ans in prefix_answers:
            if req is None:
                return 0.0
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
        if req is None:
            return 0.0
        # Determinize hidden deck orders BEFORE branching so search CANNOT peek at triggers/draws!
        rng_det = random.Random(det_seed)
        rng_det.shuffle(gs.players[0].deck.cards)
        rng_det.shuffle(gs.players[1].deck.cards)
        gs.rng = random.Random(det_seed + 7)
        eng.rng = random.Random(det_seed + 13)

        eng.rows.append({"seq": step})
        req = gen.send(branch_answer)
        step += 1

        roll_steps = 0
        while req is not None and roll_steps < 60:
            if gs.winner in (0, 1):
                break
            if gs.turn != start_turn:
                return _eval_state_value(_V1, eng, req, seat)
            ans = p1.answer(req) if req["p"] == 1 else p2.answer(req)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
            roll_steps += 1
    except StopIteration:
        pass
    except ValueError:
        return 0.0

    if gs.winner == (seat - 1):
        return 1.0
    if gs.winner == (1 - (seat - 1)):
        return -1.0
    if req is not None:
        return _eval_state_value(_V1, eng, req, seat)
    return 0.0


@torch.inference_mode()
def _search_select_action(pair, ep_seed, first, prefix_answers, eng, req, acts, k_det: int = 3):
    """Select best candidate via Determinized Within-Turn AlphaZero Search."""
    t = req["t"]
    seat = req["p"]
    start_turn = eng.gs.turn

    s, c_t = a.observe(eng, req, acts, action_encoding=2, feature_schema_version=a.FEATURE_SCHEMA_V3)
    ids = torch.tensor([_V1.card_lookup.get((x.card or {}).get("id"), 0) for x in acts], dtype=torch.long)
    cats = a.action_categories(t, acts)
    yn_feat = a.yn.live(_V1, eng, req) if t == "yesno" else None
    lp, _, _, _ = _V1.policy_distribution(
        s.unsqueeze(0), c_t.unsqueeze(0), ids.unsqueeze(0),
        categories=torch.tensor([cats], dtype=torch.long),
        mask=torch.ones((1, len(acts)), dtype=torch.bool),
        yesno_v1=a.yn.batch([yn_feat]),
    )
    probs = lp[0].exp()

    # Build candidate indices: always break yesno saturation + always test pass/skip
    if t == "yesno":
        cand_idxs = list(range(len(acts)))  # ALWAYS test BOTH True and False!
    else:
        top_k = 3 if t in ("main_action", "choose", "attack_choice", "level") else 2
        cand_idxs = list(torch.topk(probs, min(top_k, len(acts))).indices.tolist())
        # Ensure pass/skip is always evaluated alongside top actions
        for ci, act in enumerate(acts):
            if (act.skip or act.kind == "pass") and ci not in cand_idxs:
                cand_idxs.append(ci)
                break

    if len(cand_idxs) < 2:
        return acts[cand_idxs[0]].answer, False

    best_idx = cand_idxs[0]
    best_q = -1e9
    for ci in cand_idxs:
        q_sum = 0.0
        for k in range(k_det):
            det_seed = ep_seed * 1000 + len(prefix_answers) * 17 + ci * 5 + k + 1
            q_sum += _within_turn_rollout_value(
                pair, ep_seed, first, prefix_answers, acts[ci].answer, seat, start_turn, det_seed
            )
        q_avg = q_sum / k_det
        # Tiny prior tie-breaker (1e-3 * p) so equal-value lines prefer policy prior
        score = q_avg + 1e-3 * float(probs[ci].item())
        if score > best_q:
            best_q = score
            best_idx = ci

    changed = (best_idx != int(torch.argmax(probs).item()))
    return acts[best_idx].answer, changed


@torch.inference_mode()
def _play_h2h_game(spec):
    """Play 1 paired H2H game: search_seat uses SP5_V1 + WithinTurnSearch, other uses raw SP5."""
    ep_seed, d1, d2, first, search_seat, k_det = spec
    pair = (d1, d2)
    gs, eng = _make_eng(pair, ep_seed)
    p1 = a.ArenaDriver(eng, _V1 if search_seat == 1 else _SP5, torch.Generator().manual_seed(ep_seed + 1),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    p2 = a.ArenaDriver(eng, _V1 if search_seat == 2 else _SP5, torch.Generator().manual_seed(ep_seed + 2),
                       record=False, greedy=True, model_decisions=a.ZERO_TEACHER_SCOPE)
    gen = eng.play_game(first_player=first - 1)
    req = next(gen)
    step = 0
    prefix_answers = []
    n_searched, n_changed = 0, 0
    yn_tot, yn_dec = 0, 0
    t_search = 0.0

    try:
        while req is not None and step < 2048:
            p = req["p"]
            t = req["t"]
            if p == search_seat and t in SEARCH_DECISIONS and not (t == "choose" and req.get("amt", 1) > 1):
                acts = a.enumerate_actions(eng, req)
                if acts and len(acts) >= 2:
                    ts0 = time.time()
                    ans, changed = _search_select_action(pair, ep_seed, first, prefix_answers, eng, req, acts, k_det=k_det)
                    t_search += time.time() - ts0
                    n_searched += 1
                    if changed:
                        n_changed += 1
                    if t == "yesno":
                        yn_tot += 1
                        if ans is False:
                            yn_dec += 1
                else:
                    ans = p1.answer(req) if p == 1 else p2.answer(req)
            else:
                ans = p1.answer(req) if p == 1 else p2.answer(req)
            prefix_answers.append(ans)
            eng.rows.append({"seq": step})
            req = gen.send(ans)
            step += 1
    except StopIteration:
        pass
    except ValueError:
        gs.winner = None

    fb = (
        sum(v for (_, s), v in p1.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
        + sum(v for (_, s), v in p2.decision_sources.items() if s in ("fallback", "heuristic", "teacher", "unrepresented_teacher"))
    )
    return search_seat, gs.winner, fb, n_searched, n_changed, yn_tot, yn_dec, t_search


def main():
    t0 = time.time()
    assert V1_PATH.is_file(), f"Missing calibrated value checkpoint: {V1_PATH}"
    k_det = 3

    # Paired 128-game 8-deck H2H (64 pairs x 2 swapped seats)
    specs = []
    idx = 0
    for i in range(8):
        for j in range(8):
            idx += 1
            seed_a = 197050000 + idx * 2 - 1
            seed_b = 197050000 + idx * 2
            first = 1 if idx % 2 else 2
            specs.append((seed_a, DECK_POOL[i], DECK_POOL[j], first, 1, k_det))
            specs.append((seed_b, DECK_POOL[j], DECK_POOL[i], 3 - first, 2, k_det))

    print(f"[R170-Search] Running {len(specs)}-game paired 8-deck H2H: SP5_V1+WithinTurnSearch(K={k_det}) vs raw SP5 (0% teacher)...", flush=True)
    s_wins, sp5_wins, non_term, total_fb = 0, 0, 0, 0
    tot_searched, tot_changed, tot_yn, tot_yn_dec, tot_t_search = 0, 0, 0, 0, 0.0
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker, initargs=(str(V1_PATH), str(SP5_PATH))) as ex:
        for done_i, (s_seat, winner, fb, ns, nc, ynt, ynd, ts) in enumerate(ex.map(_play_h2h_game, specs, chunksize=2), 1):
            total_fb += fb
            tot_searched += ns; tot_changed += nc
            tot_yn += ynt; tot_yn_dec += ynd; tot_t_search += ts
            if winner == (s_seat - 1):
                s_wins += 1
            elif winner == (1 - (s_seat - 1)):
                sp5_wins += 1
            else:
                non_term += 1
            if done_i % 32 == 0 or done_i == len(specs):
                decided = s_wins + sp5_wins
                print(f"  [{done_i:3d}/{len(specs)}] Search vs SP5: {s_wins}-{sp5_wins} ({s_wins/max(1,decided):.2%}, nt={non_term}) "
                      f"| override={tot_changed}/{tot_searched} ({tot_changed/max(1,tot_searched):.1%}) "
                      f"| yn_dec={tot_yn_dec}/{tot_yn} ({tot_yn_dec/max(1,tot_yn):.1%}) "
                      f"| ms/dec={1000*tot_t_search/max(1,tot_searched):.1f}ms", flush=True)

    assert total_fb == 0
    decided = s_wins + sp5_wins
    wr = s_wins / max(1, decided)
    elo_diff = round(400.0 * math.log10(max(1e-4, wr) / max(1e-4, 1.0 - wr)), 1) if 0 < wr < 1 else 0.0
    summary = {
        "k_det": k_det,
        "v1_ckpt": str(V1_PATH), "v1_sha256": sha(V1_PATH),
        "sp5_ckpt": str(SP5_PATH), "sp5_sha256": sha(SP5_PATH),
        "total_games": len(specs), "search_wins": s_wins, "sp5_wins": sp5_wins,
        "non_terminal": non_term, "win_rate": round(wr, 4), "estimated_elo_gain": elo_diff,
        "total_teacher_fallbacks": total_fb,
        "decisions_searched": tot_searched, "decisions_overridden": tot_changed,
        "override_rate": round(tot_changed / max(1, tot_searched), 4),
        "yesno_total": tot_yn, "yesno_decline": tot_yn_dec,
        "yesno_decline_rate": round(tot_yn_dec / max(1, tot_yn), 4),
        "avg_ms_per_search_decision": round(1000.0 * tot_t_search / max(1, tot_searched), 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "r170_search_h2h_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R170-Search] DONE in {summary['elapsed_sec']}s | SP5_V1+Search vs SP5: {s_wins}-{sp5_wins} "
          f"({wr:.2%}, est_dElo={elo_diff:+.1f}) | yn_decline={summary['yesno_decline_rate']:.2%} "
          f"| avg_ms={summary['avg_ms_per_search_decision']}ms", flush=True)


if __name__ == "__main__":
    main()
