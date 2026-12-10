"""Local bridge between the Weiss Schwarz Unity client and a policy.

The BepInEx plugin connects to this server and sends one JSON request per
in-game decision. The server answers with a single line:

    a <int> <int> ...

Modes:
  collect : echo the teacher action (stock AIVersion6) and append every
            observation+teacher record to --out (imitation-learning data).
  echo    : echo the teacher action, no dataset.
  model   : run policy.py; only --model-player's decisions are replaced,
            the other player keeps the teacher action. Results are recorded.
"""
import argparse
import json
import socket
import time
from collections import Counter
from pathlib import Path

TRAINER_ROOT = Path(__file__).resolve().parents[1]


def validate_runtime_options(args, parser):
    required = set()
    if args.mode == "model":
        required.add("policy")
    if args.mode == "heuristic" or args.hybrid_rules:
        required.add("heuristic")
    if args.mode == "rl":
        required.update(("rl_policy", "reward"))
    if args.reward_log:
        required.add("reward")
    missing = sorted(name for name in required if not Path(__file__).with_name(name + ".py").is_file())
    if missing:
        parser.error("this bridge is missing runtime modules: " + ", ".join(missing)
                     + "; collect/echo are available. A compatible native model adapter is still required.")
    if args.mode == "heuristic" or args.hybrid_rules:
        card_dir = Path(args.card_data) if args.card_data else (
            args.game_root / "Weiss Schwarz_Data/StreamingAssets/Cards/Re Zero")
        if not card_dir.is_dir():
            parser.error(f"card data not found: {card_dir}; specify --game-root or --card-data")


def restrict_level_candidates(req, teacher):
    cards = req.get("cards") or []
    kept = [i for i, card in enumerate(cards) if card.get("cat") not in ("C", "Climax")]
    if not kept or len(kept) == len(cards):
        return req, teacher, None
    mapping = {old: new for new, old in enumerate(kept)}
    teacher = [mapping[i] for i in teacher if i in mapping] or [0]
    candidates = [dict(cards[old], i=new) for new, old in enumerate(kept)]
    return dict(req, cards=candidates, teacher=teacher), teacher, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--mode", choices=["collect", "echo", "model", "heuristic", "rl"], default="collect")
    ap.add_argument("--out", default=str(TRAINER_ROOT / "data/decisions.jsonl"))
    ap.add_argument("--results", default=str(TRAINER_ROOT / "data/results.jsonl"))
    ap.add_argument("--model", default=str(TRAINER_ROOT / "models/bc.pt"))
    ap.add_argument("--ensemble", default="", help="extra comma-separated ckpts averaged with --model")
    ap.add_argument("--model-player", type=int, default=1)
    ap.add_argument("--gate", type=float, default=0.0, help="only override the teacher when the model top-1 probability exceeds this")
    ap.add_argument("--log-model", default="", help="append every model request+answer to this jsonl")
    ap.add_argument("--card-data", default="", help="card data folder for heuristic effect indexing (default: Re Zero)")
    ap.add_argument("--game-root", type=Path, default=Path(r"D:\CyberWS CH-0.7"))
    ap.add_argument("--hybrid-rules", type=int, default=0, help="apply heuristic density rules on top of model answers for the model player")
    ap.add_argument("--rule-player", type=int, default=1, help="which player the heuristic replaces")
    ap.add_argument("--rule-low-deck", type=int, default=10, help="refresh-accel: deck count threshold")
    ap.add_argument("--rule-accel", type=int, default=1, help="enable refresh-accel rule")
    ap.add_argument("--rule-hold", type=int, default=1, help="enable hold-refresh rule (deck <= 1)")
    ap.add_argument("--rule-dense-hold", type=float, default=0.25, help="refuse pure-draw effects when deck climax density >= this (0 disables)")
    ap.add_argument("--rule-sparse-push", type=float, default=0.10, help="accept pure-draw effects when deck density <= this (0 disables)")
    ap.add_argument("--reward-config", default=str(TRAINER_ROOT / "config/reward.json"))
    ap.add_argument("--reward-log", default="", help="write per-game reward records to this jsonl")
    ap.add_argument("--rl-init", default=str(TRAINER_ROOT / "models/bcv5.pt"), help="initial checkpoint for rl mode")
    ap.add_argument("--rl-save", default=str(TRAINER_ROOT / "models/rl.pt"), help="checkpoint written by rl mode")
    ap.add_argument("--rl-games-per-update", type=int, default=3)
    ap.add_argument("--rl-lr", type=float, default=3e-4)
    ap.add_argument("--rl-temp", type=float, default=1.0)
    ap.add_argument("--rl-entropy", type=float, default=0.02)
    ap.add_argument("--rl-log", default="", help="per-game rl returns")
    ap.add_argument("--rl-trajectory", default="", help="append per-decision (req, ans) for offline RL")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    validate_runtime_options(args, ap)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f_handle = open(out_path, "a", encoding="utf-8", buffering=1)
    res_path = Path(args.results)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_handle = open(res_path, "a", encoding="utf-8", buffering=1)
    model_log_handle = None
    if args.log_model and args.mode in ("model", "heuristic"):
        model_log_handle = open(args.log_model, "a", encoding="utf-8", buffering=1)

    policy = None
    if args.mode == "model":
        import policy as policy_mod
        if args.ensemble:
            paths = [args.model] + [p.strip() for p in args.ensemble.split(",") if p.strip()]
            policy_mod.load_ensemble(paths)
        else:
            policy_mod.load(args.model)
        policy = policy_mod

    heuristic = None
    if args.mode == "heuristic" or args.hybrid_rules:
        import heuristic as heuristics_mod
        card_dir = Path(args.card_data) if args.card_data else (
            args.game_root / "Weiss Schwarz_Data" / "StreamingAssets" / "Cards" / "Re Zero"
        )
        index = heuristics_mod.index_cards([card_dir])
        heuristic = heuristics_mod.Heuristic(
            index,
            low_deck=args.rule_low_deck,
            hold=bool(args.rule_hold),
            accel=bool(args.rule_accel),
            dense_hold=args.rule_dense_hold,
            sparse_push=args.rule_sparse_push,
        )
        print(f"[bridge] heuristic loaded {len(index)} cards from {card_dir}", flush=True)

    reward_tracker = None
    if args.reward_log:
        import reward as reward_mod
        reward_tracker = reward_mod.RewardTracker(reward_mod.load_config(args.reward_config), args.reward_log)

    rl = None
    rl_reward = None
    rl_log_handle = None
    rl_traj_handle = None
    if args.mode == "rl":
        import rl_policy
        import reward as reward_mod
        rl = rl_policy.RLPolicy(args.rl_init, lr=args.rl_lr, temp=args.rl_temp,
                                entropy_coef=args.rl_entropy)
        rl_reward = reward_mod.load_config(args.reward_config)
        if args.rl_log:
            rl_log_handle = open(args.rl_log, "a", encoding="utf-8", buffering=1)
        if args.rl_trajectory:
            rl_traj_handle = open(args.rl_trajectory, "a", encoding="utf-8", buffering=1)
        print(f"[bridge] rl init from {args.rl_init} save={args.rl_save}", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"[bridge] listening on 127.0.0.1:{args.port} mode={args.mode}", flush=True)

    counts = Counter()
    wins = Counter()
    total = 0
    t0 = time.time()
    buffer = []
    last_report = time.time()
    cur_game = None
    recorded = set()
    last_result = ""
    rl_cur_game = None
    rl_prev = None
    rl_sum = 0.0
    rl_games = 0
    rl_wins = 0
    rl_returns = []
    rl_combo = 0

    def flush_buffer():
        nonlocal buffer
        if buffer:
            for rec in buffer:
                f_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_handle.flush()
            buffer = []

    def maybe_record_result(g, last):
        if not last or g is None or g <= 0:
            return
        prev = g - 1
        if prev in recorded:
            return
        recorded.add(prev)
        wins[last] += 1
        res_handle.write(json.dumps({"game": prev, "result": last}) + "\n")
        if len(recorded) % 10 == 0:
            print(f"[bridge] games={len(recorded)} wins={dict(wins)}", flush=True)

    try:
        while True:
            conn, addr = srv.accept()
            print(f"[bridge] client {addr}", flush=True)
            rw = conn.makefile("rwb")
            try:
                while True:
                    raw = rw.readline()
                    if not raw:
                        break
                    try:
                        req = json.loads(raw.decode("utf-8"))
                    except Exception as e:
                        print(f"[bridge] bad json: {e}", flush=True)
                        continue

                    t = req.get("t", "?")
                    teacher = [int(x) for x in (req.get("teacher") or [])]
                    counts[t] += 1
                    total += 1

                    g = req.get("g")
                    last_result = req.get("last") or last_result
                    if g != cur_game:
                        if cur_game is not None:
                            maybe_record_result(g, req.get("last", ""))
                        cur_game = g

                    if rl is not None and g is not None and g != rl_cur_game:
                        last = req.get("last")
                        if rl_cur_game is not None and last:
                            try:
                                win = str(last).strip().lower() in ("1", "p1", "true")
                                combo_bonus = float(rl_reward.cfg.get("combo", 0.0)) * rl_combo
                                R = rl_sum + combo_bonus + (1.0 if win else -1.0)
                                rl.finish_episode(R)
                                rl_games += 1
                                rl_wins += 1 if win else 0
                                rl_returns.append(R)
                                if rl_log_handle is not None:
                                    rl_log_handle.write(json.dumps({"g": rl_cur_game, "win": win, "R": round(R, 3)}) + "\n")
                                print(f"[rl] game={rl_cur_game} win={win} R={R:.3f} games={rl_games} winrate={rl_wins / max(1, rl_games):.3f}", flush=True)
                                if rl.ready(args.rl_games_per_update):
                                    upd = rl.update()
                                    rl.save(args.rl_save)
                                    print(f"[rl] update {upd}", flush=True)
                            except Exception as e:
                                print(f"[bridge] rl finalize error: {e}", flush=True)
                        rl_cur_game = g
                        rl_prev = None
                        rl_sum = 0.0
                        rl_combo = 0

                    original_req = req
                    level_indices = None
                    if (t == "level" and args.mode in ("model", "rl")
                            and int(req.get("p") or 0) == args.model_player):
                        req, teacher, level_indices = restrict_level_candidates(req, teacher)

                    if args.mode in ("collect", "echo"):
                        answer = teacher
                    elif heuristic is not None and args.mode == "heuristic":
                        answer = teacher
                        if int(req.get("p") or 0) == args.rule_player:
                            answer = heuristic.apply(req, answer)
                    elif rl is not None:
                        answer = teacher
                        if int(req.get("p") or 0) == args.model_player:
                            trans = None
                            try:
                                picked, trans = rl.act(req)
                                if picked is not None:
                                    answer = picked
                            except Exception as e:
                                print(f"[bridge] rl act error: {e}", flush=True)
                            me = req.get("me") or {}
                            rstep = 0.0
                            try:
                                comps = rl_reward.step(rl_prev, me, req.get("op") or {})
                                rstep = sum(v for k, v in comps.items() if not k.startswith("_"))
                            except Exception as e:
                                print(f"[bridge] rl reward error: {e}", flush=True)
                            rl.record(req, trans, rstep)
                            rl_sum += rstep
                            rl_combo = int(me.get("combo") or 0)
                            rl_prev = {"me": me, "op": req.get("op") or {}}
                    else:
                        try:
                            if req.get("t") == "attack":
                                answer = policy.choose_action(req, model_player=args.model_player, gate=0.0)
                            else:
                                answer = policy.choose_action(req, model_player=args.model_player, gate=args.gate)
                        except Exception as e:
                            print(f"[bridge] policy error: {e}", flush=True)
                            answer = teacher
                        if args.hybrid_rules and heuristic is not None and int(req.get("p") or 0) == args.model_player:
                            try:
                                answer = heuristic.apply(req, answer)
                            except Exception as e:
                                print(f"[bridge] hybrid rule error: {e}", flush=True)

                    if level_indices is not None:
                        pick = answer[0] if answer else teacher[0]
                        if not 0 <= pick < len(level_indices):
                            pick = teacher[0]
                        answer = [level_indices[pick]]
                    req = original_req
                    if rl_traj_handle is not None and rl is not None and int(req.get("p") or 0) == args.model_player:
                        rl_traj_handle.write(json.dumps({"g": g, "req": req, "ans": answer}, ensure_ascii=False) + "\n")

                    if model_log_handle is not None:
                        model_log_handle.write(json.dumps({"req": req, "ans": answer}, ensure_ascii=False) + "\n")

                    if reward_tracker is not None:
                        reward_tracker.observe(req)

                    rw.write(("a " + " ".join(str(int(x)) for x in answer) + "\n").encode("utf-8"))
                    rw.flush()

                    if args.mode == "collect":
                        buffer.append(req)
                        if len(buffer) >= 64:
                            flush_buffer()

                    now = time.time()
                    if not args.quiet and now - last_report >= 10:
                        last_report = now
                        rate = total / max(1e-6, now - t0)
                        print(
                            f"[bridge] decisions={total} ({rate:.1f}/s) games={len(recorded)} "
                            f"wins={dict(wins)} types={dict(counts.most_common(5))}",
                            flush=True,
                        )
            finally:
                flush_buffer()
                try:
                    rw.close()
                except Exception:
                    pass
                conn.close()
                print(f"[bridge] client gone totals={dict(counts)} wins={dict(wins)}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        flush_buffer()
        if reward_tracker is not None and False:
            reward_tracker.close(last_result)
        if rl is not None and rl.updates > 0:
            try:
                rl.save(args.rl_save)
                print(f"[rl] saved {args.rl_save} updates={rl.updates}", flush=True)
            except Exception as e:
                print(f"[rl] save failed: {e}", flush=True)
        f_handle.close()
        res_handle.close()
        if model_log_handle is not None:
            model_log_handle.close()
        srv.close()
        print(f"[bridge] stopped after {total} decisions", flush=True)
        if heuristic is not None and heuristic.fired:
            print(f"[bridge] heuristic rules fired: {dict(heuristic.fired)}", flush=True)


if __name__ == "__main__":
    main()
