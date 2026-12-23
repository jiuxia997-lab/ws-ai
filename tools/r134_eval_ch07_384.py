"""WS-AI R134: Frozen 3-Model Matched CH-0.7 Evaluation (A2 vs R132-v2-P3 vs R133-v2-P6, 128 matched games each = 384 total).

Uses the hardened repo verifier (trainer/sim/native_verify.py) enforcing R134 P0-1 and P0-2 closure.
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
R128 = BASE / "r128"
R134 = BASE / "r134"
sys.path.insert(0, str(REPO / "trainer" / "sim"))

from native_active import NativeEpisode, sample_sync  # noqa: E402
import native_arena as wire  # noqa: E402
from native_verify import verify_native_game  # noqa: E402

DLL_REL = Path("BepInEx/plugins/WsTrainPlugin.dll")
DLL_SHA = "6fd44e24ef2945885848730be66b9a7a06c93c6085f6747f8213e33cf7c84bbb"
WORKERS_BASE = R128 / "workers"
R126_REF = BASE / "r126"
FP_REF = json.loads((R126_REF / "p32_g01_tuizi_p1" / "fingerprints.json").read_text(encoding="utf-8-sig"))
TEMPLATE_CFG = (R126_REF / "p32_g01_tuizi_p1" / "com.ws.train.cfg").read_text(encoding="utf-8-sig")
REF_DECKS = {"tuizi": FP_REF["p1"].lower(), "xingta": FP_REF["p2"].lower()}
DECK_ROOT = REPO / "decks" / "ch07"

MODELS = [
    ("A2_guarded", BASE / "r113" / "guarded.pt", "cc75b2c3bb790f13db5039518be48cb75371855205a084720a77dfe71cbef525"),
    ("R132_v2_P3", BASE / "r132" / "r132_v2_P3.pt", "9bfeed13c684b2b7caba3718741b57eb0f55b05addec7f5aab85d6835b4360bb"),
    ("R133_v2_P6", BASE / "r133" / "r132_v2_P6.pt", "5e05d6770ea509bd491d7e2002ed56e0eb5aa4b5b0495ce5067b4b754e403af4"),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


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


def build_128_schedule() -> list[dict]:
    """128 matched slots: 32 tuizi mirror, 32 xingta mirror, 32 tuizi vs xingta, 32 xingta vs tuizi."""
    specs = [
        ("tuizi_mirror", "tuizi", "tuizi"),
        ("xingta_mirror", "xingta", "xingta"),
        ("tuizi_vs_xingta", "tuizi", "xingta"),
        ("xingta_vs_tuizi", "xingta", "tuizi"),
    ]
    items = []
    idx = 0
    for stratum, model_deck, opp_deck in specs:
        for k in range(32):
            idx += 1
            seat = 1 if k < 16 else 2
            items.append({
                "slot_id": idx,
                "stratum": stratum,
                "seat": seat,
                "model_deck": model_deck,
                "opp_deck": opp_deck,
                "game_seed": 1834124000 + idx,
                "sample_seed": 1834125000 + idx,
            })
    assert len(items) == 128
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


def paired_mcnemar(rows_a: dict[int, dict], rows_b: dict[int, dict], slot_filter=None) -> dict:
    """Compare model B against baseline A on mutually valid matched slots."""
    both_valid = 0
    b_won_a_lost = 0
    a_won_b_lost = 0
    a_wins = 0
    b_wins = 0
    for sid in sorted(rows_a.keys()):
        ra, rb = rows_a[sid], rows_b[sid]
        if slot_filter and not slot_filter(ra):
            continue
        if ra.get("ok") and rb.get("ok"):
            both_valid += 1
            wa = bool(ra.get("a2_won"))
            wb = bool(rb.get("a2_won"))
            a_wins += int(wa)
            b_wins += int(wb)
            if wb and not wa:
                b_won_a_lost += 1
            elif wa and not wb:
                a_won_b_lost += 1
    diff_pp = round(100.0 * (b_wins - a_wins) / both_valid, 2) if both_valid else 0.0
    return {
        "mutually_valid": both_valid,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "a_wr": round(a_wins / both_valid, 4) if both_valid else 0.0,
        "b_wr": round(b_wins / both_valid, 4) if both_valid else 0.0,
        "diff_pp": diff_pp,
        "b_over_a": b_won_a_lost,
        "a_over_b": a_won_b_lost,
        "mcnemar_exact_p": exact_mcnemar_p(b_won_a_lost, a_won_b_lost),
    }


def run_model_batch(tag: str, ckpt_path: Path, expected_sha_prefix: str, schedule: list[dict], out_root: Path) -> tuple[dict, dict[int, dict]]:
    actual_sha = sha(ckpt_path)
    assert actual_sha.startswith(expected_sha_prefix), f"{tag} sha mismatch: {actual_sha}"
    is_v1 = (actual_sha == wire.sync.PIN)
    model = wire.load_policy(ckpt_path, sync_a2=True, v2_sha256=None if is_v1 else actual_sha)

    batch_dir = out_root / tag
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
                    print(f"[{tag} w{i} g{sid:03d} {item['stratum']} P{item['seat']}] ok={r['ok']} win={r.get('a2_won')} logp={r.get('max_logp_err')} act={r.get('act_used')}/{r.get('act_frames')} err={r.get('audit_error') or r.get('runtime_faults') or r.get('rejects')}", flush=True)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(worker, range(8)))

    elapsed = round(time.perf_counter() - t0, 2)
    rows = [results_map[s["slot_id"]] for s in schedule]
    valid = [r for r in rows if r["ok"]]
    invalid = [r for r in rows if not r["ok"]]

    summary = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": actual_sha,
        "opponent": "v6_null_defender_counter_guard",
        "elapsed_sec": elapsed,
        "games_per_min": round(60.0 * len(schedule) / elapsed, 2) if elapsed > 0 else 0.0,
        "planned_games": len(schedule),
        "valid_games": len(valid),
        "invalid_games": len(invalid),
        "invalid_details": [
            {"name": r.get("name"), "stratum": r.get("stratum"), "status": r.get("status"),
             "audit_error": r.get("audit_error"), "runtime_faults": r.get("runtime_faults"), "rejects": r.get("rejects")}
            for r in invalid
        ],
        "overall_valid": _agg(valid),
        "mirror_valid": _agg([r for r in valid if r["stratum"].endswith("_mirror")]),
        "cross_valid": _agg([r for r in valid if "_vs_" in r["stratum"]]),
        "strata": {
            "tuizi_mirror": _agg([r for r in valid if r["stratum"] == "tuizi_mirror"]),
            "xingta_mirror": _agg([r for r in valid if r["stratum"] == "xingta_mirror"]),
            "tuizi_vs_xingta": _agg([r for r in valid if r["stratum"] == "tuizi_vs_xingta"]),
            "xingta_vs_tuizi": _agg([r for r in valid if r["stratum"] == "xingta_vs_tuizi"]),
            "P1": _agg([r for r in valid if r["seat"] == 1]),
            "P2": _agg([r for r in valid if r["seat"] == 2]),
            "first": _agg([r for r in valid if r.get("turn_order") == "first"]),
            "second": _agg([r for r in valid if r.get("turn_order") == "second"]),
        },
        "telemetry": {
            "max_logp_err_across_valid": max((r["max_logp_err"] for r in valid), default=None),
            "total_act_used": sum(r.get("act_used", 0) for r in valid),
            "total_act_frames": sum(r.get("act_frames", 0) for r in valid),
            "total_act_closures": sum(len(r.get("audited_act_closures") or []) for r in valid),
            "total_guards": sum(len(r.get("guards") or []) for r in valid),
            "total_payments": sum(len(r.get("audited_payments") or []) for r in valid),
            "total_direct_lethal": sum(r.get("direct_lethal_triggers", 0) for r in valid),
        },
    }
    (batch_dir / "summary128.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== {tag} DONE in {elapsed}s: valid={len(valid)}/128 overall={summary['overall_valid']['wins']}/{summary['overall_valid']['n']} ({100*summary['overall_valid']['win_rate']:.2f}%) mirror={summary['mirror_valid']['wins']}/{summary['mirror_valid']['n']} cross={summary['cross_valid']['wins']}/{summary['cross_valid']['n']} act={summary['telemetry']['total_act_used']}/{summary['telemetry']['total_act_frames']} ===", flush=True)
    return summary, results_map


def main():
    out_root = R134 / "eval384"
    out_root.mkdir(parents=True, exist_ok=True)
    sched_path = out_root / "schedule128.json"
    schedule = build_128_schedule()
    if sched_path.is_file():
        assert json.loads(sched_path.read_text(encoding="utf-8")) == schedule, "existing schedule128.json mismatch"
    else:
        sched_path.write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")

    summaries = {}
    all_rows = {}
    t_all = time.perf_counter()
    for tag, ckpt_path, exp_sha in MODELS:
        bdir = out_root / tag
        sum_p = bdir / "summary128.json"
        if sum_p.is_file():
            s = json.loads(sum_p.read_text(encoding="utf-8"))
            assert s["checkpoint_sha256"] == exp_sha and s["planned_games"] == 128
            rows = {sid: json.loads((bdir / f"r{sid:03d}.json").read_text(encoding="utf-8")) for sid in range(1, 129)}
            print(f"=== {tag} LOADED READ-ONLY (already completed): valid={s['valid_games']}/128 overall={s['overall_valid']['wins']}/{s['overall_valid']['n']} ===", flush=True)
        else:
            s, rows = run_model_batch(tag, ckpt_path, exp_sha, schedule, out_root)
        summaries[tag] = s
        all_rows[tag] = rows

    comparisons = {}
    for a_tag, b_tag in (("A2_guarded", "R132_v2_P3"), ("A2_guarded", "R133_v2_P6"), ("R132_v2_P3", "R133_v2_P6")):
        comparisons[f"{b_tag}_vs_{a_tag}"] = {
            "overall": paired_mcnemar(all_rows[a_tag], all_rows[b_tag]),
            "mirror": paired_mcnemar(all_rows[a_tag], all_rows[b_tag], lambda r: r["stratum"].endswith("_mirror")),
            "cross": paired_mcnemar(all_rows[a_tag], all_rows[b_tag], lambda r: "_vs_" in r["stratum"]),
        }

    final = {
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "total_planned_games": 384,
        "models": summaries,
        "paired_mcnemar": comparisons,
    }
    (out_root / "eval384_comparison.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("=== R134 384-GAME MATCHED COMPARISON COMPLETE ===", flush=True)
    print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == "__main__":
    main()
