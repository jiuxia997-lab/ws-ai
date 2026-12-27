"""Bounded R189-B engineering probe. Run CPU first, then CUDA in separate interpreters."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter

import torch
from torch.nn.utils.rnn import pad_sequence

from r189_device import Runtime, export_cpu, health, load, prepare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer/sim"))
import arena

BASE = Path("D:/temp/ws-d11-native-9bfda18")
CKPT = BASE / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt"
SEED = 189
SIZES = (32, 64, 128, 256, 512)
CPU = Runtime()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def samples():
    directory = BASE / "r175"
    plan = json.loads((directory / "plan.json").read_text("utf8"))
    rows, files = [], {}
    for spec in plan["schedule"]["sample"]:
        path = directory / f"sample/{spec[0]}.pt"
        shard = torch.load(path, map_location="cpu", weights_only=True)
        assert shard["game"]["spec"] == spec
        files[path.name] = sha(path)
        if shard["game"]["valid"]:
            for r in shard["rows"]:
                assert r["valid"] and r["spec"] == spec and r["yesno_v1"] is None
                rows.append(r)
        if len(rows) >= 1024:
            break
    random.Random(SEED).shuffle(rows)
    rows = rows[:1024]
    assert len(rows) == 1024
    return rows, dict(files=files, kinds=Counter(r["kind"] for r in rows),
                      lengths=Counter(str(sum(r["mask"])) for r in rows))


def encode(rows):
    names = dict(states="state", candidates="candidates", categories="categories",
                 card_ids="card_ids", mask="mask")
    return [{k: torch.as_tensor(r[v]) for k, v in names.items()} for r in rows]


def batch(rows):
    return {k: pad_sequence([r[k] for r in rows], batch_first=True) for k in rows[0]}


def objective(out, mask):
    # Artificial targets for timing only. Exercise both branches, no teacher fitting.
    lp, _, _, v = out
    return -(lp.float().masked_fill(~mask, 0).sum(1) / mask.sum(1)).mean() + v.float().square().mean()


def check(out, data):
    lp, cp, within, value = (x.float() for x in out)
    mask, cats = data["mask"], data["categories"]
    counts = torch.zeros_like(cp).scatter_add_(1, cats, mask.float())
    for x, legal in ((lp, mask), (within, mask), (cp, counts > 0)):
        assert torch.isfinite(x[legal]).all() and torch.isneginf(x[~legal]).all()
    assert torch.isfinite(value).all()
    conditional = torch.zeros_like(cp).scatter_add_(1, cats, within.exp())
    return dict(action=(lp.exp().sum(1)-1).abs().max().item(),
                category=(cp.exp().sum(1)-1).abs().max().item(),
                within=(conditional-(counts > 0).float()).abs().max().item(),
                composition=(lp-(cp.gather(1, cats)+within))[mask].abs().max().item())


def probe(model, rt, data):
    model.eval().requires_grad_(False)
    x = rt.move(data)
    with torch.no_grad(), rt.amp():
        out = model.policy_distribution(**x)
        # Capture pre-normalization candidate logits including group adapters.
        assert model.placement_mode == 1
        c, ids, mask, cats, restore = model.canonical_menu(
            x["candidates"], x["card_ids"], x["mask"], x["categories"])
        c = c.clone()
        c[:, :, arena.PRIOR_COLUMN].clamp_min_(0)
        _, raw = model.interact(model.state_encoder(x["states"]), model.encode_candidates(c, ids), mask, cats)
        logits = restore(raw)
    assert torch.isfinite(logits[x["mask"]]).all()
    norms = check(out, x)
    result = dict(zip(("logp", "category", "within", "critic", "logits"),
                      (t.float().cpu() for t in (*out, logits))))
    result["prob"] = result["logp"].exp()
    model.requires_grad_(True)
    scaler = rt.scaler()
    opt = torch.optim.AdamW(model.parameters())
    with rt.amp():
        loss = objective(model.policy_distribution(**x), x["mask"])
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    for name in ("critic", "state_encoder", "group_adapters", "card_embedding"):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in getattr(model, name).parameters())
    result["grad"] = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).cpu()
    assert torch.isfinite(result["grad"]).all()
    model.zero_grad(set_to_none=True)
    return result, norms


def compare(ref, now):
    metrics = {}
    for k, a in ref.items():
        b = now[k]
        finite = a.isfinite()
        assert torch.equal(finite, b.isfinite())
        diff = (a[finite] - b[finite]).abs()
        metrics[k] = [diff.max().item(), diff.mean().item()]
    def rank(x):
        return x["logp"].argsort(dim=1, descending=True, stable=True)[:, :3]
    old, new = rank(ref), rank(now)
    changed = old[:, 0] != new[:, 0]
    gap = ref["prob"].gather(1, old[:, :2])
    near = gap[:, 0]-gap[:, 1] <= 0.001
    metrics.update(top1=(~changed).float().mean().item(), changed=changed.nonzero().flatten().tolist(),
                   top3_order_changes=int((old != new).any(1).sum()), near=int(near.sum()),
                   near_changed=int((near & changed).sum()), mask_equal=True,
                   gradient_cosine=torch.nn.functional.cosine_similarity(ref["grad"].double(), now["grad"].double(), dim=0).item())
    return metrics


def benchmark(template, rows, rt):
    gpu = rt.device == "cuda"
    if gpu:
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
            raise RuntimeError("insufficient GPU headroom")
        torch.cuda.reset_peak_memory_stats()
    model = prepare(copy.deepcopy(template).train().requires_grad_(True), rt)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = rt.scaler()
    times, norms = [], []
    for i in range(7):
        rt.sync()
        t = [perf_counter()]
        def mark():
            rt.sync()
            t.append(perf_counter())
        host = batch(rows)
        mark()
        inputs = rt.move(host)
        mark()
        opt.zero_grad(set_to_none=True)
        with rt.amp():
            loss = objective(model.policy_distribution(**inputs), inputs["mask"])
        mark()
        scaler.scale(loss).backward()
        mark()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        mark()
        assert torch.isfinite(loss)
        norms.append(norm.item())
        if i >= 2:
            times.append([(b-a)*1000 for a, b in zip(t, t[1:])])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    means = list(map(statistics.mean, zip(*times)))
    return dict(batch=len(rows), width=host["mask"].size(1), ms=means, raw_ms=times,
                per_second=1000*len(rows)/sum(means), grad_norm=norms,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)

def partial_update(template, data, rt):
    model = copy.deepcopy(template).to(rt.device).train().requires_grad_(False)
    model.group_adapters.requires_grad_(True)
    params = list(model.group_adapters.parameters())
    opt = torch.optim.AdamW(params, lr=1e-5)
    x = rt.move(data)
    objective(model.policy_distribution(**x), x["mask"]).backward()
    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    opt.step()
    changed = [k for k, p in model.state_dict().items() if not torch.equal(p.cpu(), template.state_dict()[k])]
    assert changed and all(k.startswith("group_adapters.") for k in changed)
    return changed


def run(stage, directory):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    gpu = stage == "cuda"
    result = dict(seed=SEED, torch=str(torch.__version__), python=sys.version, checkpoint=sha(CKPT),
                  arena=sha(ROOT / "trainer/sim/arena.py"), timings={}, numerical={})
    if gpu:
        result["health"] = health()
        torch.manual_seed(SEED)
    model, header = load(arena, CKPT, CPU)
    assert isinstance(model, arena.ArenaNetV3)
    result["parameters"] = sum(p.numel() for p in model.parameters())
    rows, result["data"] = samples()
    start = perf_counter()
    rows = encode(rows)
    result["encode_seconds"] = perf_counter()-start
    data = batch(rows[:256])
    reference = directory / "ref.pt"
    if gpu:
        base = json.loads((directory / "cpu.json").read_text())
        for k in ("checkpoint", "arena", "seed", "data"):
            assert base[k] == result[k]
        ref = torch.load(reference, weights_only=True, map_location="cpu")
        modes = ["fp32", "fp16"] + (["bf16"] if result["health"]["native_bf16"] else [])
        rt = Runtime("cuda")
        result["partial"] = partial_update(model, data, rt)
        export_cpu(copy.deepcopy(model).cuda(), header, directory / "roundtrip.pt")
    else:
        modes = ["fp32"]
    for precision in modes:
        rt = Runtime(stage, precision)
        replica = prepare(copy.deepcopy(model), rt)
        current, norms = probe(replica, rt, data)
        del replica
        if not gpu:
            ref = current
            with reference.open("xb") as f:
                torch.save(ref, f)
        result["numerical"][precision] = dict(normalization=norms, **compare(ref, current))
        times = result["timings"][precision] = []
        for n in SIZES:
            try:
                entry = benchmark(model, rows[:n], rt)
            except torch.cuda.OutOfMemoryError:
                if not gpu:
                    raise
                result.setdefault("oom", {})[precision] = n
                break
            times.append(entry)
            print(stage, precision, n, entry["per_second"], entry["peak_mib"], flush=True)
    with (directory / f"{stage}.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)


def finish(directory):
    torch.set_num_threads(1)
    cpu, gpu = [json.loads((directory / f"{name}.json").read_text()) for name in ("cpu", "cuda")]
    assert str(torch.__version__) == cpu["torch"]
    model, metadata = load(arena, directory / "roundtrip.pt", CPU)
    old = arena.load_checkpoint(CKPT)
    assert metadata.keys() == old.keys() and all(metadata[k] == old[k] for k in old if k != "model")
    assert all(torch.equal(t, old["model"][k]) for k, t in model.state_dict().items())
    rows, sources = samples()
    assert sources == cpu["data"] and sha(CKPT) == cpu["checkpoint"]
    data = batch(encode(rows[:256]))
    out, _ = probe(model, CPU, data)
    ref = torch.load(directory / "ref.pt", weights_only=True, map_location="cpu")
    assert all(torch.equal(out[k], ref[k]) for k in ref)
    cpu["numerical"]["fp32"].update(compare(ref, out))
    for precision, entries in gpu["timings"].items():
        for row, baseline in zip(entries, cpu["timings"]["fp32"]):
            assert row["batch"] == baseline["batch"] and row["width"] == baseline["width"]
            row["speedup"] = row["per_second"] / baseline["per_second"]
    plans = {}
    for precision, entries in gpu["timings"].items():
        if not entries:
            continue
        best = max(entries, key=lambda x: x["per_second"])
        plans[precision] = dict(batch=best["batch"], estimates={})
        for size in (cpu["parameters"], 1500000, 2500000, 4000000):
            ratio = size / cpu["parameters"]
            plans[precision]["estimates"][size] = dict(
                linear_peak_mib=best["peak_mib"] * ratio,
                seconds={n: [n * epochs * ratio / best["per_second"] for epochs in (1, 10, 20)]
                         for n in (30000, 50000, 100000, 300000, 500000, 1000000)})
    assets = json.loads((BASE / "r133/before.json").read_text("utf-8-sig"))
    mismatches = [k for k, v in assets.items() if sha(BASE / k) != v.lower()]
    assert len(assets) == 85 and not mismatches, mismatches
    with (directory / "summary.json").open("x") as f:
        json.dump(dict(cpu=cpu, cuda=gpu, linear_projection=plans,
                       features=sha(ROOT / "trainer/python/features.py"),
                       encode=sha(ROOT / "trainer/sim/encode.py"),
                       assets=len(assets), roundtrip_equal=True,
                       roundtrip_sha256=sha(directory / "roundtrip.pt")), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cpu", "cuda", "finish"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    if args.stage == "finish":
        finish(args.directory)
    else:
        run(args.stage, args.directory)
