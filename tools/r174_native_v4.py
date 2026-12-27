"""One CH-0.7 game in the dedicated R174 B installation."""
import argparse
import hashlib
from collections import Counter
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import time

import torch
import live_search as ls
import native_arena as wire
from r174_audit_livesearch_v4 import make_search, POLICIES
from r174_gate_r import BASE, MODEL, ROOT, digest, require
from r174_probe_bridge import GateEpisode, EXTRA, score
from r174_strict_probe import check
from r174_battle_context import bind
import r174_effect_search as fx

HOME = BASE / "human_play/r174_b_v4"
CLIENT = HOME / "client"
DLL = HOME / "build/WsTrainPlugin.dll"
RUNNER = Path(__file__).resolve()


def decide(search, frame, ids):
    e = frame["sync"]["effect"]
    if e and ("defender" in e or "TargetLocation InBattle" in e["lines"] and e["route"] == "payment"):
        bind(frame)
    if frame["t"] in EXTRA:
        return score(search.model, frame, ids)
    prior = wire.infer(search.model, frame, own_deck_ids=ids)
    idx, info = search.select_action(frame, prior)
    if e:
        try:
            return fx.select(search, frame, idx)
        except fx.UnsupportedProgram as exc:
            info["blocked_effect"] = str(exc)
    elif info.get("reason") or any(b.get("error") for b in search.branches):
        raise ValueError(f"v4 search failed at {frame['decision']}: {info}")
    elif info["searched"]:
        require(len(search.branches) == 6 * info["n_cands"], "incomplete worlds")
    return idx, info


def play(server, out, search, ids, human, stats, durations):
    server.settimeout(90)
    conn, _ = server.accept()
    with conn, (out/"decisions.jsonl").open("x", encoding="utf8") as log:
        env = GateEpisode(conn, CLIENT/"native_policy.jsonl", 2, timeout=3600 if human else 60)
        env.require_isolation = env.sync_a2 = True
        env.reset()
        while env.frame is not None:
            f = env.frame
            require(env.legal_actions() and f["p"] == 2, "illegal public projection")
            start = time.perf_counter()
            idx, info = decide(search, f, ids)
            elapsed = 1000*(time.perf_counter()-start)
            require(type(idx) is int and 0 <= idx < len(f["actions"]), "invalid choice")
            stats["frames"] += 1
            stats["forced"] += len(f["actions"]) == 1
            stats["kind_"+f["t"]] += 1
            stats["blocked"] += "blocked_effect" in info
            stats["standard_multi"] += (f["t"] in POLICIES["v4"]["windows"]
                                        and len(f["actions"]) > 1 and f["arena"]["ownTurn"] == 1)
            if info["searched"]:
                key = "effect_search" if info.get("horizon") == "effect" else "standard"
                stats[key] += 1
                stats[key+"_changes"] += info["changed"]
                if key == "standard":
                    durations.append(elapsed)
            row = dict(session=f["session"], episode=f["episode"], seat=2, decision=f["decision"],
                       t=f["t"], idx=idx, info=info, latency_ms=elapsed)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            env.step(idx)
        stats.update(terminated=int(env.terminated), truncated=int(env.truncated))
        require(env.terminated and not env.truncated, f"game incomplete: {env.reason}")


def run(args):
    human = not args.smoke
    torch.set_num_threads(1)
    deckfiles = [ROOT/"decks/ch07"/(name+".txt") for name in (args.p1, args.p2)]
    ids = [ls.load_deck_ids(file) for file in deckfiles]
    require(all(len(d) == 50 for d in ids), "expected two 50-card decks")
    model = wire.load_policy(args.model, sync_a2=True,
                             v2_sha256="c52fb6a3d19868109a8e2623c1323d29ad741f36a50efb868acc7462f914ed86")
    search = make_search(model, wire._get_native_card_db(), ids[1], ids[0], POLICIES["v4"], backend=args.backend)
    require(args.backend == "serial" or hasattr(search, "batch"), "model incompatible with CPU v4")
    seed = args.seed or secrets.randbelow(2000000000)+1
    meta = dict(build="build5", dll=digest(DLL), runner=digest(RUNNER), seed=seed,
                model=digest(args.model), decks={p.stem:digest(p) for p in deckfiles},
                p1=args.p1, p2=args.p2, opponent="human" if human else "native V6",
                backend=type(search).__name__, k=6, max_cands=5)
    out = HOME / (("human_" if human else "smoke_")+str(time.time_ns()))
    out.mkdir()
    print(out, args.p1, "vs", args.p2, meta["backend"], flush=True)
    (out/"run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    shutil.copyfile(RUNNER, out/"probe.py")
    logs = [CLIENT/p for p in ("dispatch.jsonl", "native_policy.jsonl", "ws_train.log", "BepInEx/LogOutput.log")]
    require(not any(p.exists() for p in logs), "client active or unarchived logs in client")
    config = CLIENT/"BepInEx/config/com.ws.train.cfg"
    plugin = CLIENT/"BepInEx/plugins/WsTrainPlugin.dll"
    require(digest(DLL) == "ff5182807609ef6ff2d28a62ea78175a5526c3cb35b07a0357786ecb2bf8521c",
            "unexpected build5 plugin")
    shutil.copyfile(DLL, plugin)
    for i,p in enumerate(deckfiles, 1):
        (CLIENT/f"BepInEx/offline-decks/WsTrainP{i}.txt").write_text(
            "\n".join(ids[i-1])+"\n", encoding="utf8")
    stats = Counter(exceptions=0, standard=0, standard_changes=0, effect_search=0)
    durations = []
    proc = None
    try:
        with socket.create_server(("127.0.0.1", 0)) as server:
            values = dict(BridgePort=server.getsockname()[1], NetworkPort=27841, TimeScale=1 if human else 24,
                          StopAfterGames=1, HumanP1=human, FastRender=not human, DisableRender=not human,
                          UseTeacherP1=not human, UseTeacherP2=False, ActEnumerate=True, AutoStart=True,
                          ArenaSeat=2, NativeProtocol=True, SyncA2=True, MixedProbe=True, IsolatedEpisode=True)
            lines = config.read_text(encoding="utf-8-sig").splitlines()
            require(values.keys() <= {l.partition(" = ")[0] for l in lines}, "missing config entries")
            config.write_text("\n".join(k+" = "+str(values[k]).lower() if k in values else line
                              for line in lines for k in [line.partition(" = ")[0]])+"\n", encoding="utf8")
            cmd = [str(CLIENT/"Weiss Schwarz.exe")]
            if not human:
                cmd += ["-batchmode", "-nographics"]
            proc = subprocess.Popen(cmd+["-logFile", str(out/"unity-player.log")], cwd=CLIENT,
                                    creationflags=subprocess.CREATE_NO_WINDOW,
                                    env=dict(os.environ, WS_V6_GAME_SEED=str(seed)))
            play(server, out, search, ids[1], human, stats, durations)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                pass
    except Exception:
        stats["exceptions"] += 1
        raise
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        for p in logs:
            if p.exists():
                p.rename(out/p.name)
        for p in (plugin,config):
            shutil.copy2(p, out/p.name)
        if durations:
            durations.sort()
            stats["mean_ms"] = sum(durations)/len(durations)
            for q in (95,99):
                stats[f"p{q}_ms"] = durations[math.ceil(len(durations)*q/100)-1]
        stats["coverage"] = stats["standard"]/max(1,stats["standard_multi"])
        if hasattr(search, "batch"):
            stats["batches"] = {f"{name}_{size}":n for (name,size),n in search.batch.counts.items()}
        (out/"summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
        print(dict(stats), flush=True)
    log = (out/"ws_train.log").read_text(encoding="utf8")
    for seat, deck in enumerate(ids, 1):
        expected = hashlib.sha256("\n".join(sorted(deck)).encode()).hexdigest()
        require(f"LIVE_DECK game=1 player={seat} cards=50 sha256={expected}" in log, "live deck mismatch")
    print(next(line for line in log.splitlines() if " GAME_END " in line))
    print(check(out, deployment=(meta["dll"],meta["runner"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--p1", default="mxd")
    parser.add_argument("--p2", default="tuizi")
    parser.add_argument("--backend", choices=("auto","serial"), default="auto")
    parser.add_argument("--model", type=Path, default=MODEL)
    run(parser.parse_args())
