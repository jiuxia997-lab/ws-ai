"""WS-AI R139: Real-Machine CH-0.7 128-Game Verification for 3-Deck PPO (T3 vs B3).

Evaluates:
1. airen_v2 mirror (64 matched games: frozen B3 32 + T3 32, fresh seeds 1839124001..1839124032)
   -> Directly measures real-machine CH-0.7 learning gain on the new 3rd deck (airen_v2) vs guarded V6.
2. tuizi & xingta mirror anti-forgetting check (64 games: T3 32 tuizi mirror + 32 xingta mirror,
   fresh seeds 1839124101..1839124164)
   -> Verifies T3 does not regress on seen decks in real CH-0.7.

Uses isolated R138 workers (DLL 235859d7...) and hardened trainer/sim/native_verify.py.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTHONUTF8"] = "1"
os.environ["WS_GAME_ROOT"] = r"D:\CyberWS CH-0.7"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

REPO = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\temp\ws-d11-native-9bfda18")
R138 = BASE / "r138"
R139 = BASE / "r139"
sys.path.insert(0, str(REPO / "trainer" / "sim"))

from native_active import NativeEpisode, sample_sync  # noqa: E402
import native_arena as wire  # noqa: E402
from native_verify import verify_native_game  # noqa: E402

DLL_REL = Path("BepInEx/plugins/WsTrainPlugin.dll")
DLL_SHA = "235859d7ed7ce1d111782aa02772b552a3b83761e8117b86ef5653c01e215796"
WORKERS_BASE = R138 / "workers"
R126_REF = BASE / "r126"
FP_REF = json.loads((R126_REF / "p32_g01_tuizi_p1" / "fingerprints.json").read_text(encoding="utf-8-sig"))
TEMPLATE_CFG = (R126_REF / "p32_g01_tuizi_p1" / "com.ws.train.cfg").read_text(encoding="utf-8-sig")
DECK_ROOT = REPO / "decks" / "ch07"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


REF_DECKS = {
    dk: sha(DECK_ROOT / f"{dk}.txt")
    for dk in ("tuizi", "xingta", "airen_v2")
}

B3_PATH = BASE / "r136" / "arm_B" / "r136_v2_B3.pt"
B3_SHA = "d21f3090368920874b0e1e8cfc383b4fae5fc132cc767811c726649a75419454"
T2_PATH = R139 / "ppo_3deck_lr1e5_v4" / "r139_v2_T2.pt"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def exact_binom_p(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    return round(min(1.0, float(2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, m + 1)))), 6)


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n <= 0:
        return 1.0
    m = min(b, c)
    return round(min(1.0, float(2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(0, m + 1)))), 6)


def build_airen_v2_32() -> list[dict]:
    items = []
    for idx in range(1, 33):
        seat = 1 if idx <= 16 else 2
        items.append({
            "slot_id": idx,
            "stratum": "airen_v2_mirror",
            "seat": seat,
            "model_deck": "airen_v2",
            "opp_deck": "airen_v2",
            "game_seed": 1839124000 + idx,
            "sample_seed": 1839125000 + idx,
        })
    return items


def build_seen_mirror_64() -> list[dict]:
    items = []
    idx = 0
    for dk in ("tuizi", "xingta"):
        for k in range(32):
            idx += 1
            seat = 1 if k < 16 else 2
            items.append({
                "slot_id": idx,
                "stratum": f"{dk}_mirror",
                "seat": seat,
                "model_deck": dk,
                "opp_deck": dk,
                "game_seed": 1839124100 + idx,
                "sample_seed": 1839125100 + idx,
            })
    return items


def init_worker_dir(i: int, stack: ExitStack) -> Path:
    d = WORKERS_BASE / f"w{i}"
    assert d.resolve() == d and not d.is_symlink()
    lock = stack.enter_context((d / "native-probe.lock").open("a+b"))
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    assert list((d / "BepInEx/plugins").rglob("*.dll")) == [d / DLL_REL]
    assert sha(d / DLL_REL) == DLL_SHA
    assert sha(d / "Weiss Schwarz_Data/Managed/Assembly-CSharp.dll") == FP_REF["assembly"].lower()
    return d


def run_one_slot(i: int, d: Path, item: dict, batch_dir: Path, model, ckpt_path: Path, ckpt_sha: str) -> dict:
    slot_id = item["slot_id"]
    seat = item["seat"]
    model_deck = item["model_deck"]
    opp_deck = item["opp_deck"]
    seed = item["game_seed"]
    sample = item["sample_seed"]

    out = batch_dir / f"g{slot_id:03d}"
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    port = 22610 + i * 2
    opts = dict(
        TimeScale=24, BridgePort=port, NetworkPort=port + 1,
        ArenaSeat=seat, FastRender="true", DisableRender="true",
    )
    conf = TEMPLATE_CFG.replace("[General]", "[General]\nV6NullDefenderCounterGuard = true")
    assert conf.count("V6NullDefenderCounterGuard = true") == 1
    for k, v in opts.items():
        conf, n = re.subn("(?m)^" + k + " = .*$", f"{k} = {v}", conf)
        assert n == 1
    cfg = d / "BepInEx/config/com.ws.train.cfg"
    cfg.write_text(conf, encoding="ascii")
    shutil.copyfile(cfg, out / cfg.name)
    pins = dict(FP_REF, plugin=DLL_SHA, config=sha(cfg), weights=ckpt_sha, worker=i, port=port,
                seed=seed, sample=sample, stratum=item["stratum"])
    for j in (1, 2):
        dk = model_deck if j == seat else opp_deck
        f = DECK_ROOT / (dk + ".txt")
        dest = d / f"BepInEx/offline-decks/WsTrainP{j}.txt"
        shutil.copyfile(f, dest)
        pins[f"p{j}"] = sha(dest)
        assert pins[f"p{j}"] == REF_DECKS[dk]
    (out / "fingerprints.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")

    trace = d / "native_policy.jsonl"
    log = d / "ws_train.log"
    logs = [trace, log, d / "BepInEx/LogOutput.log"]
    for f in logs:
        if f.exists():
            os.replace(f, f.with_name("last-" + f.name))

    rng = torch.Generator().manual_seed(sample)
    status = "aborted"
    with socket.socket() as test_sock:
        test_sock.bind(("127.0.0.1", port + 1))
    with socket.create_server(("127.0.0.1", port)) as server, (out / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        proc = subprocess.Popen(
            [str(d / "Weiss Schwarz.exe"), "-batchmode", "-nographics", "-logFile", str(out / "unity-player.log")],
            cwd=d, env=dict(os.environ, WS_V6_GAME_SEED=str(seed)),
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            server.settimeout(1)
            while proc.poll() is None and time.perf_counter() - start < 55:
                try:
                    conn, _ = server.accept()
                    break
                except socket.timeout:
                    pass
            else:
                raise RuntimeError("no client")
            with conn, torch.no_grad():
                env = NativeEpisode(conn, trace, seat, timeout=45)
                env.require_isolation = True
                env.sync_a2 = True
                env.reset()
                while env.frame is not None:
                    f = env.frame
                    if not env.legal_actions() or any(act["kind"] == "hand_action" for act in f["actions"]):
                        result = dict(identity=list(wire.identity(f)), error="preflight_rejected",
                                      reason=getattr(env, "projection_error", "menu"))
                    else:
                        result = wire.infer(model, f)
                        idx = sample_sync(result, rng)
                        result.update(
                            index=idx, logp=result["log_probs"][idx], action=f["actions"][idx],
                            sample_seed=sample, version=wire.sync.VERSION,
                            policy_sha256=ckpt_sha, policy_ms=0.0, isolated_probe=True,
                        )
                    print(json.dumps(result), file=stream, flush=True)
                    env.step(result.get("index"))
                status = "requested_terminals" if env.terminated and not env.truncated else str(env.reason)
                (out / "server.json").write_text(json.dumps(dict(
                    status=status, reason=env.reason, terminated=env.terminated, truncated=env.truncated
                ), indent=2) + "\n", encoding="utf-8")
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            for f in logs:
                if f.exists():
                    shutil.copyfile(f, out / f.name)
            n = log.read_text(encoding="utf-8-sig", errors="replace").count("GAME_END n=") if log.exists() else 0
            (out / "summary.json").write_text(json.dumps(dict(
                status=status, terminal_count=n, seconds=time.perf_counter() - start
            ), indent=2) + "\n", encoding="utf-8")

    r = verify_native_game(
        out, ckpt_path, seat=seat, deck=model_deck, game_seed=seed, sample_seed=sample,
        model=model, ckpt_sha=ckpt_sha,
    )
    r["slot_id"] = slot_id
    r["stratum"] = item["stratum"]
    r["opp_deck"] = opp_deck
    r["guards"] = re.findall(
        r"v6_null_defender_counter_guard episode=1 turn=(\d+) seat=(\d) reason=null_defender count=(\d+)",
        log.read_text(encoding="utf-8", errors="replace") if log.exists() else "",
    )
    r["ok"] = bool(r["ok"] and r["max_logp_err"] == 0.0)
    return r


def _agg(sub: list[dict]) -> dict:
    n = len(sub)
    w = sum(1 for r in sub if r.get("a2_won") is True)
    return {
        "n": n, "wins": w,
        "win_rate": round(w / n, 4) if n else 0.0,
        "wilson_ci95": wilson_ci(w, n),
        "exact_binom_p": exact_binom_p(w, n),
    }


def paired_mcnemar(rows_a: dict[int, dict], rows_b: dict[int, dict]) -> dict:
    both_valid = b_over_a = a_over_b = a_wins = b_wins = 0
    for sid in sorted(rows_a.keys()):
        ra, rb = rows_a[sid], rows_b[sid]
        if ra.get("ok") and rb.get("ok"):
            both_valid += 1
            wa, wb = bool(ra.get("a2_won")), bool(rb.get("a2_won"))
            a_wins += int(wa)
            b_wins += int(wb)
            if wb and not wa:
                b_over_a += 1
            elif wa and not wb:
                a_over_b += 1
    return {
        "mutually_valid": both_valid,
        "a_wins": a_wins, "b_wins": b_wins,
        "a_wr": round(a_wins / both_valid, 4) if both_valid else 0.0,
        "b_wr": round(b_wins / both_valid, 4) if both_valid else 0.0,
        "diff_pp": round(100.0 * (b_wins - a_wins) / both_valid, 2) if both_valid else 0.0,
        "b_over_a": b_over_a, "a_over_b": a_over_b,
        "mcnemar_exact_p": exact_mcnemar_p(b_over_a, a_over_b),
    }


def run_batch(batch_name: str, ckpt_path: Path, expected_sha: str, schedule: list[dict], out_root: Path) -> tuple[dict, dict[int, dict]]:
    actual_sha = sha(ckpt_path)
    assert actual_sha == expected_sha, f"{batch_name} sha mismatch: {actual_sha}"
    model = wire.load_policy(ckpt_path, sync_a2=True, v2_sha256=actual_sha)
    batch_dir = out_root / batch_name
    batch_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.perf_counter()
    results_map: dict[int, dict] = {}
    with ExitStack() as stack:
        dirs = [init_worker_dir(i, stack) for i in range(8)]
        def worker(i):
            for item in schedule[i::8]:
                sid = item["slot_id"]
                try:
                    r = run_one_slot(i, dirs[i], item, batch_dir, model, ckpt_path, actual_sha)
                except Exception:
                    r = dict(ok=False, slot_id=sid, stratum=item["stratum"], name=f"g{sid:03d}",
                             seat=item["seat"], deck=item["model_deck"], opp_deck=item["opp_deck"],
                             game_seed=item["game_seed"], sample_seed=item["sample_seed"],
                             exception=traceback.format_exc())
                results_map[sid] = r
                (batch_dir / f"r{sid:03d}.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
                if sid % 16 == 0 or not r["ok"]:
                    print(f"[{batch_name} w{i} g{sid:03d} {item['stratum']} P{item['seat']}] ok={r['ok']} win={r.get('a2_won')} logp={r.get('max_logp_err')} act={r.get('act_used')}/{r.get('act_frames')} err={r.get('audit_error') or r.get('runtime_faults') or r.get('rejects') or (r.get('exception', '').splitlines()[-1:] if r.get('exception') else None)}", flush=True)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(worker, range(8)))

    elapsed = round(time.perf_counter() - t0, 2)
    rows = [results_map[s["slot_id"]] for s in schedule]
    valid = [r for r in rows if r["ok"]]
    invalid = [r for r in rows if not r["ok"]]
    strata_keys = sorted(set(s["stratum"] for s in schedule))
    summary = {
        "batch": batch_name,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": actual_sha,
        "plugin_dll_sha256": DLL_SHA,
        "opponent": "v6_null_defender_counter_guard",
        "elapsed_sec": elapsed,
        "planned_games": len(schedule),
        "valid_games": len(valid),
        "invalid_games": len(invalid),
        "overall_valid": _agg(valid),
        "strata": {sk: _agg([r for r in valid if r["stratum"] == sk]) for sk in strata_keys},
        "telemetry": {
            "max_logp_err_across_valid": max((r["max_logp_err"] for r in valid), default=None),
            "total_act_used": sum(r.get("act_used", 0) for r in valid),
            "total_act_frames": sum(r.get("act_frames", 0) for r in valid),
            "total_act_closures": sum(len(r.get("audited_act_closures") or []) for r in valid),
            "total_searches": sum(r.get("searches", 0) for r in valid),
            "total_payments": sum(len(r.get("audited_payments") or []) for r in valid),
        },
    }
    (batch_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== {batch_name} DONE in {elapsed}s: valid={len(valid)}/{len(schedule)} overall={summary['overall_valid']['wins']}/{summary['overall_valid']['n']} ({100*summary['overall_valid']['win_rate']:.2f}%) ===", flush=True)
    return summary, results_map


def main():
    out_root = R139 / "eval_ch07_128"
    out_root.mkdir(parents=True, exist_ok=True)
    t2_sha = sha(T2_PATH)

    sched_av2 = build_airen_v2_32()
    sched_seen = build_seen_mirror_64()
    (out_root / "schedule_airen_v2_32.json").write_text(json.dumps(sched_av2, indent=2) + "\n", encoding="utf-8")
    (out_root / "schedule_seen_mirror_64.json").write_text(json.dumps(sched_seen, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    s_b3_av2, r_b3_av2 = run_batch("B3_airen_v2_32", B3_PATH, B3_SHA, sched_av2, out_root)
    s_t2_av2, r_t2_av2 = run_batch("T2_airen_v2_32", T2_PATH, t2_sha, sched_av2, out_root)
    s_t2_seen, _ = run_batch("T2_seen_mirror_64", T2_PATH, t2_sha, sched_seen, out_root)

    comp = paired_mcnemar(r_b3_av2, r_t2_av2)
    final = {
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "plugin_dll_sha256": DLL_SHA,
        "deck_sha256": REF_DECKS,
        "B3_airen_v2_32": s_b3_av2,
        "T2_airen_v2_32": s_t2_av2,
        "paired_mcnemar_T2_vs_B3_airen_v2": comp,
        "T2_seen_mirror_64": s_t2_seen,
    }
    (out_root / "eval_r139_ch07_summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R139 CH-0.7 128-GAME EVALUATION COMPLETE ===", flush=True)
    print(json.dumps(comp, indent=2), flush=True)


if __name__ == "__main__":
    main()
