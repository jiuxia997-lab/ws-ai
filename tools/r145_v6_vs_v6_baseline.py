"""WS-AI R145 Stage 1: CH-0.7 Guarded V6 vs Guarded V6 Structural Matchup Baseline (64 Games).

Measures the intrinsic deck-matchup win rate of airen_v2 against tuizi (32 games)
and xingta (32 games) when BOTH sides are played by Guarded V6 (V6NullDefenderCounterGuard=true)
on the exact same 64 seeds (1844124001..1844124064) and seats as R144 P1_96.
Zero training, zero parameter updates, isolated R138 workers (DLL 235859d7...).
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "trainer" / "sim"))

import r139_eval_ch07_128 as ev  # noqa: E402

BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R145 = BASE / "r145"
R144_P1_DIR = BASE / "r144" / "eval_ch07_paired_192"


def build_schedule_64() -> list[dict]:
    items = []
    idx = 0
    for stratum, m_dk, o_dk, n in (
        ("airen_v2_vs_tuizi", "airen_v2", "tuizi", 32),
        ("airen_v2_vs_xingta", "airen_v2", "xingta", 32),
    ):
        for k in range(n):
            idx += 1
            items.append({
                "slot_id": idx,
                "stratum": stratum,
                "seat": 1 if k < n // 2 else 2,
                "model_deck": m_dk,
                "opp_deck": o_dk,
                "game_seed": 1844124000 + idx,
            })
    assert len(items) == 64
    return items


def run_one_v6v6(i: int, d: Path, item: dict, out_dir: Path) -> dict:
    slot_id = item["slot_id"]
    seat = item["seat"]
    model_deck = item["model_deck"]
    opp_deck = item["opp_deck"]
    seed = item["game_seed"]

    out = out_dir / f"g{slot_id:03d}"
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    port = 22610 + i * 2
    opts = dict(
        TimeScale=24, BridgePort=port, NetworkPort=port + 1,
        ArenaSeat=seat, FastRender="true", DisableRender="true",
        NativeProtocol="false", SyncA2="false", MixedProbe="false",
    )
    conf = ev.TEMPLATE_CFG.replace("[General]", "[General]\nV6NullDefenderCounterGuard = true")
    assert conf.count("V6NullDefenderCounterGuard = true") == 1
    for k, v in opts.items():
        conf, n = re.subn("(?m)^" + k + " = .*$", f"{k} = {v}", conf)
        assert n == 1, k
    cfg = d / "BepInEx/config/com.ws.train.cfg"
    cfg.write_text(conf, encoding="ascii")
    shutil.copyfile(cfg, out / cfg.name)

    pins = dict(
        ev.FP_REF, plugin=ev.DLL_SHA, config=ev.sha(cfg), mode="v6_vs_v6_guarded",
        worker=i, port=port, seed=seed, seat=seat, stratum=item["stratum"],
    )
    for j in (1, 2):
        dk = model_deck if j == seat else opp_deck
        f = ev.DECK_ROOT / (dk + ".txt")
        dest = d / f"BepInEx/offline-decks/WsTrainP{j}.txt"
        shutil.copyfile(f, dest)
        pins[f"p{j}"] = ev.sha(dest)
        assert pins[f"p{j}"] == ev.REF_DECKS[dk]
    (out / "fingerprints.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")

    log = d / "ws_train.log"
    bep_log = d / "BepInEx/LogOutput.log"
    for f in (log, bep_log):
        if f.exists():
            os.replace(f, f.with_name("last-" + f.name))

    unity_log = out / "unity-player.log"
    proc = subprocess.Popen(
        [str(d / "Weiss Schwarz.exe"), "-batchmode", "-nographics", "-logFile", str(unity_log)],
        cwd=d, env=dict(os.environ, WS_V6_GAME_SEED=str(seed)),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    winner = None
    turns = None
    decisions = None
    timed_out = False
    try:
        while time.perf_counter() - t0 < 120:
            if log.exists():
                txt = log.read_text(encoding="utf-8-sig", errors="replace")
                m = re.search(r"GAME_END n=1 winner=(p[12]) turns=(\d+) .*?decisions=(\d+)", txt)
                if m:
                    winner = m.group(1)
                    turns = int(m.group(2))
                    decisions = int(m.group(3))
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.3)
        else:
            timed_out = True
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for f in (log, bep_log):
            if f.exists():
                shutil.copyfile(f, out / f.name)

    u_txt = unity_log.read_text(encoding="utf-8-sig", errors="replace") if unity_log.exists() else ""
    has_ai_nre = bool(re.search(r"NullReferenceException[\s\S]{0,400}(AIVersion6|AICounterStep|WsTrainPlugin)", u_txt))
    guards = len(re.findall(r"V6_COUNTER_GUARD", (out / "ws_train.log").read_text(encoding="utf-8-sig", errors="replace") if (out / "ws_train.log").exists() else ""))
    ok = (winner in ("p1", "p2")) and (not has_ai_nre) and (not timed_out)
    airen_won = (winner == f"p{seat}") if ok else None
    res = {
        "slot_id": slot_id,
        "stratum": item["stratum"],
        "seat": seat,
        "model_deck": model_deck,
        "opp_deck": opp_deck,
        "game_seed": seed,
        "ok": ok,
        "winner": winner,
        "airen_won": airen_won,
        "turns": turns,
        "decisions": decisions,
        "has_ai_nre": has_ai_nre,
        "timed_out": timed_out,
        "counter_guards": guards,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (out / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[V6v6 w{i} g{slot_id:03d} {item['stratum']} P{seat}] ok={ok} airen_won={airen_won} turns={turns} sec={res['seconds']}", flush=True)
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out_root = R145 / "v6_vs_v6_64"
    sched = build_schedule_64()
    t0 = time.perf_counter()
    results = {}

    if args.summarize_only:
        u1 = (out_root / "g001" / "unity-player.log").read_text(encoding="utf-8-sig", errors="replace").splitlines()
        for idx_l, ln in enumerate(u1):
            if "NullReferenceException" in ln:
                print("SAMPLE_HARMLESS_NRE:", u1[idx_l:idx_l + 3])
                break
        for it in sched:
            sid = it["slot_id"]
            gd = out_root / f"g{sid:03d}"
            r = json.loads((gd / "result.json").read_text(encoding="utf-8"))
            u_txt = (gd / "unity-player.log").read_text(encoding="utf-8-sig", errors="replace") if (gd / "unity-player.log").exists() else ""
            has_ai_nre = bool(re.search(r"NullReferenceException[\s\S]{0,400}(AIVersion6|AICounterStep|WsTrainPlugin)", u_txt))
            ok = (r["winner"] in ("p1", "p2")) and (not has_ai_nre) and (not r.get("timed_out"))
            r["has_ai_nre"] = has_ai_nre
            r["ok"] = ok
            r["airen_won"] = (r["winner"] == f"p{r['seat']}") if ok else None
            results[sid] = r
    else:
        out_root.mkdir(parents=True, exist_ok=False)
        (out_root / "schedule_64.json").write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")
        with ExitStack() as stack:
            workers = [ev.init_worker_dir(i, stack) for i in range(8)]
            buckets = [sched[i::8] for i in range(8)]

            def run_worker(i: int):
                out_i = []
                for item in buckets[i]:
                    out_i.append(run_one_v6v6(i, workers[i], item, out_root))
                return out_i

            with ThreadPoolExecutor(max_workers=8) as ex:
                for chunk in ex.map(run_worker, range(8)):
                    for r in chunk:
                        results[r["slot_id"]] = r

    valid = [r for r in results.values() if r["ok"]]
    strata = {}
    for st in ("airen_v2_vs_tuizi", "airen_v2_vs_xingta"):
        sv = [r for r in valid if r["stratum"] == st]
        w = sum(1 for r in sv if r["airen_won"])
        p1s = [r for r in sv if r["seat"] == 1]
        p2s = [r for r in sv if r["seat"] == 2]
        strata[st] = {
            "n": len(sv),
            "airen_wins": w,
            "airen_wr": round(w / max(1, len(sv)), 4),
            "p1_wr": round(sum(1 for r in p1s if r["airen_won"]) / max(1, len(p1s)), 4),
            "p2_wr": round(sum(1 for r in p2s if r["airen_won"]) / max(1, len(p2s)), 4),
            "wilson_ci95": ev.wilson_ci(w, len(sv)),
            "exact_binom_p": ev.exact_binom_p(w, len(sv)),
            "mean_turns": round(sum(r["turns"] for r in sv) / max(1, len(sv)), 2),
        }

    # Exact paired comparison against R144 P1_96 on same 64 seeds (1844124001..1844124064)
    p1_games = {}
    for sid in range(1, 65):
        gd = R144_P1_DIR / "P1_96" / f"g{sid:03d}"
        lp = gd / "ws_train.log"
        sp = gd / "summary.json"
        if lp.exists() and sp.exists():
            sm = json.loads(sp.read_text(encoding="utf-8"))
            if sm.get("terminal_count") == 1:
                m = re.search(r"GAME_END n=1 winner=(p[12])", lp.read_text(encoding="utf-8-sig", errors="replace"))
                if m:
                    seat = results[sid]["seat"]
                    p1_games[sid] = (m.group(1) == f"p{seat}")

    paired_p1_vs_v6 = {}
    for key, sids in (
        ("overall_64", list(range(1, 65))),
        ("airen_v2_vs_tuizi", list(range(1, 33))),
        ("airen_v2_vs_xingta", list(range(33, 65))),
    ):
        common = [s for s in sids if results[s]["ok"] and s in p1_games]
        p1_w = sum(1 for s in common if p1_games[s])
        v6_w = sum(1 for s in common if results[s]["airen_won"])
        b = sum(1 for s in common if p1_games[s] and not results[s]["airen_won"])
        c = sum(1 for s in common if results[s]["airen_won"] and not p1_games[s])
        n = len(common)
        paired_p1_vs_v6[key] = {
            "mutually_valid": n,
            "P1_wins": p1_w,
            "P1_wr": round(p1_w / max(1, n), 4),
            "V6_wins": v6_w,
            "V6_wr": round(v6_w / max(1, n), 4),
            "P1_minus_V6_pp": round(100.0 * (p1_w - v6_w) / max(1, n), 2),
            "P1_only": b,
            "V6_only": c,
            "mcnemar_p": ev.exact_mcnemar_p(b, c),
        }

    w_all = sum(1 for r in valid if r["airen_won"])
    summary = {
        "mode": "v6_vs_v6_guarded",
        "plugin_dll_sha256": ev.DLL_SHA,
        "deck_sha256": ev.REF_DECKS,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "planned_games": 64,
        "valid_games": len(valid),
        "invalid_games": 64 - len(valid),
        "ai_nre_games": [r["slot_id"] for r in results.values() if r.get("has_ai_nre")],
        "overall_airen_v2": {
            "n": len(valid),
            "airen_wins": w_all,
            "airen_wr": round(w_all / max(1, len(valid)), 4),
            "wilson_ci95": ev.wilson_ci(w_all, len(valid)),
            "exact_binom_p": ev.exact_binom_p(w_all, len(valid)),
        },
        "strata": strata,
        "paired_P1_vs_V6_on_same_seeds": paired_p1_vs_v6,
        "games": [results[k] for k in sorted(results)],
    }
    (out_root / "v6_vs_v6_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== R145 V6-vs-V6 64-GAME BASELINE COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "games"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
