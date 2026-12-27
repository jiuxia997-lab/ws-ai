"""Explicit research training only. With no arguments perform a read-only parent check."""
import argparse
from itertools import islice
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer/sim"))
import arena
import training_cert as cert
from r189_device import Runtime, prepare
from r190_dataset import Certified, PARENT, WINDOWS, collate, fingerprint, load_index, semantic_api, validate_meta
from r190_losses import losses
from r190_metrics import Metrics
from r190_model import Student, VERSION

ROOT = Path("D:/temp/ws-d11-native-9bfda18")
SOURCE = ROOT / "r171/decoupled_heads/r171c_v3_H_yn_all3.pt"


def parent_model():
    if cert.digest(SOURCE) != PARENT:
        raise ValueError("parent SHA")
    return arena.build_model_from_checkpoint(arena.load_checkpoint(SOURCE)).eval().requires_grad_(False)


def chunks(it, n):
    it = iter(it)
    while batch := list(islice(it, n)):
        yield batch


class Trainer:
    def __init__(self, config, pins, rt, encoder=None, engineering=False):
        self.cfg, self.rt = config, rt
        self.engineering = engineering
        seed = config["seed"]
        random.seed(seed)
        torch.manual_seed(seed)
        self.parent = parent_model().to(rt.device)
        meta = config.get("semantic")
        if meta is not None:
            validate_meta(meta)
        if (meta is None) != (encoder is None):
            raise ValueError("semantic metadata")
        if not engineering and meta is not None:
            api = semantic_api()
            if type(encoder) is not api.SemanticEncoder or meta != api.get_semantic_metadata({"vocab":api.dsl.VOCAB}):
                raise ValueError("official encoder and metadata required")
        self.selection = None
        self.net = Student(self.parent, config["mode"], config["targets"],
                           encoder, config.get("dropout")).to(rt.device)
        prepare(self.net.base, rt)
        self.names = self.net.inventory()
        self.header = dict(version=VERSION, width=192, input_schema=2, parent=PARENT,
                           source=SOURCE.name, config=config, fingerprint=fingerprint(config),
                           pins=pins, card_vocab=self.parent.card_vocab, trainable=self.names,
                           engineering_only=engineering)
        self.steps = self.epoch = self.skips = 0
        self.history = []
        self.scale = rt.scaler()
        self.start = {k:p.detach().clone() for k,p in self.net.named_parameters()}
        groups = []
        rates = config.get("rates", {})
        if set(rates) - set(self.net.blocks):
            raise ValueError("unknown LR block")
        for name in self.net.blocks:
            groups.append(dict(name=name, params=list(self.net.get_submodule(name).parameters()),
                               lr=rates.get(name, config["lr"])))
        self.opt = torch.optim.AdamW(groups, weight_decay=config.get("weight_decay", .01))
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, config.get("decay_steps", 1000),
                                                         config.get("gamma", .95))

    def drift(self):
        report = {}
        for k,p in self.net.named_parameters():
            if p.requires_grad != (k in self.names):
                raise ValueError("trainable set changed")
            if not p.requires_grad and not torch.equal(p, self.start[k]):
                raise ValueError("frozen drift: " + k)
            if p.requires_grad:
                value = float((p.detach() - self.start[k]).norm())
                if not math.isfinite(value):
                    raise FloatingPointError(k)
                report[k] = value
        return report

    def move(self, batch):
        x, sem, y, rows = batch
        return self.rt.move(x), self.rt.move(sem) if sem else None, self.rt.move(y), rows

    def update(self, batches):
        self.net.train()
        self.opt.zero_grad(set_to_none=True)
        sizes = [len(b[3]) for b in batches]
        times, stats = {}, {}
        dropped = eligible = 0
        self.rt.sync()
        start = perf_counter()
        def mark(key):
            nonlocal start
            self.rt.sync()
            now = perf_counter()
            times[key] = times.get(key, 0.) + now-start
            start = now
        for batch, size in zip(batches, sizes):
            x, sem, y, _ = self.move(batch)
            mark("transfer")
            with torch.no_grad():
                ref = self.parent.policy_distribution(**x)
            with self.rt.amp():
                out = self.net(x, sem)
            total, terms = losses(out, ref, x, y, **self.cfg.get("objective", {}))
            fraction = size / sum(sizes)
            for k,v in terms.items():
                stats[k] = stats.get(k, 0.) + v.detach()*fraction
            d, e = self.net.drop_counts
            dropped += d
            eligible += e
            mark("forward_loss")
            self.scale.scale(total * fraction).backward()
            mark("backward")
        self.scale.unscale_(self.opt)
        gradients = {}
        for group in self.opt.param_groups:
            grad = [p.grad.detach().norm() for p in group["params"] if p.grad is not None]
            gradients[group["name"]] = float(torch.stack(grad).norm()) if grad else None
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.get("clip", 1.))
        if not torch.isfinite(norm):
            if not self.scale.is_enabled():
                raise FloatingPointError("gradient")
            self.scale.update(new_scale=self.scale.get_scale()*.5)
            self.skips += 1
            gradients = {k:v if v is None or math.isfinite(v) else "overflow" for k,v in gradients.items()}
            skipped = True
        else:
            self.scale.step(self.opt)
            self.scale.update()
            self.scheduler.step()
            self.steps += 1
            skipped = False
        mark("optimizer")
        return dict(samples=sum(sizes), step=self.steps, skipped=skipped, scale=self.scale.get_scale(),
                    losses={k:float(v) for k,v in stats.items()}, gradients=gradients, seconds=times,
                    dropped=int(dropped), eligible=int(eligible),
                    peak_mib=torch.cuda.max_memory_allocated()/2**20 if self.rt.device=="cuda" else None)

    @torch.no_grad()
    def evaluate(self, batches, pool, split):
        self.net.eval()
        metrics = Metrics(pool, split)
        for batch in batches:
            x, sem, y, rows = self.move(batch)
            # Always FP32 validation, even for an AMP student.
            metrics.add(self.net(x, sem), self.parent.policy_distribution(**x), x, y, rows)
        return metrics.report()

    def save(self, path):
        drift = self.drift()
        state = dict(header=self.header, model=self.net.state_dict(), optimizer=self.opt.state_dict(),
                     scheduler=self.scheduler.state_dict(), scaler=self.scale.state_dict(),
                     epoch=self.epoch, steps=self.steps, skips=self.skips, history=self.history,
                     selection=self.selection, drift=drift, random=random.getstate(), cpu=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state() if self.rt.device == "cuda" else None,
                     runtime=vars(self.rt))
        with Path(path).open("xb") as f:
            torch.save(state, f)

    def restore(self, path, resume=True):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["header"] != self.header:
            raise ValueError("incompatible research checkpoint")
        if resume and state["runtime"] != vars(self.rt):
            raise ValueError("use inference-only load across runtimes")
        expected = self.net.state_dict()
        actual = state["model"]
        if set(actual) != set(expected) or any(
                actual[k].shape != v.shape or actual[k].dtype != v.dtype or not torch.isfinite(actual[k]).all()
                for k,v in expected.items()):
            raise ValueError("parameter mismatch")
        self.net.load_state_dict(actual, strict=True)
        self.drift()
        self.net.eval()
        if resume:
            self.opt.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.scale.load_state_dict(state["scaler"])
            self.epoch, self.steps, self.skips = state["epoch"], state["steps"], state["skips"]
            self.history = state["history"]
            self.selection = state["selection"]
            random.setstate(state["random"])
            torch.set_rng_state(state["cpu"])
            if self.rt.device == "cuda":
                torch.cuda.set_rng_state(state["cuda"])


def formal(args):
    if cert.digest(args.config) != args.config_sha:
        raise ValueError("frozen config SHA")
    cfg = json.loads(args.config.read_text("utf8"))
    bs, accum = cfg.get("batch", 256), cfg.get("accumulate", 1)
    if not cfg.get("epochs") or min(bs, accum, cfg["epochs"]) < 1:
        raise ValueError("schedule")
    rt = Runtime(cfg.get("device", "cuda"), cfg.get("precision", "fp32"))
    if (not cfg.get("manifest") or cfg["manifest"] != args.manifest_sha
            or not cfg.get("dictionary") or not cfg.get("train_samples")
            or not cfg.get("windows") or {WINDOWS[k] for k in cfg["windows"]} != set(cfg["targets"])):
        raise ValueError("bind certified data and G1 windows before training")
    index_pair = load_index(args.index, cfg)
    api,index = index_pair
    data = Certified(args.dataset, args.manifest_sha, parent_model().card_lookup)
    if data.pins["dictionary"] != cfg["dictionary"] or set(data.cards) - set(index["rows"]):
        raise ValueError("dictionary or index coverage")
    # Finish all official integrity checks before the first update, including late shards.
    sizes = {s:sum(1 for _ in data.stream(s, cfg["seed"])) for s in ("train","dev","diagnostic")}
    if not all(sizes.values()) or sizes["train"] != cfg["train_samples"]:
        raise ValueError("unbound split size")
    semantic = encoder = None
    if cfg["mode"] in ("B","C"):
        semantic = index_pair
        torch.manual_seed(cfg["seed"])
        encoder = api.SemanticEncoder(cfg["semantic"]["vocab_size"], output_dim=64)
    else:
        cfg = dict(cfg, observed_semantic=cfg["semantic"], semantic=None)
    data.pins["index"] = cfg["index_sha256"]
    runner = Trainer(cfg, data.pins, rt, encoder)
    if args.resume:
        runner.restore(args.resume)
    args.output.mkdir(parents=True, exist_ok=False)
    def batches(split):
        rows = data.stream(split, cfg["seed"] + runner.epoch)
        for group in chunks(rows, bs):
            yield collate(group, runner.parent.card_lookup, cfg["targets"], semantic,
                          cfg["windows"], index_pair if split == "dev" else None)
    with (args.output / "updates.jsonl").open("x") as log:
        while runner.epoch < cfg["epochs"]:
            count = 0
            for parts in chunks(batches("train"), accum):
                entry = runner.update(parts)
                count += int(not entry["skipped"])
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
            if not count:
                raise ValueError("no successful train updates")
            runner.history.append(runner.evaluate(batches("dev"), data.pool, "dev"))
            runner.epoch += 1
            save_epoch(runner, args.output)
    if runner.selection:
        runner.restore(Path(runner.selection["path"]), resume=False)


def save_epoch(runner, output):
    # Keep the first complete epoch as well as all later checkpoints. Never consult G2.
    path = (output / f"epoch-{runner.epoch}.pt").resolve()
    scopes = runner.history[-1]["scopes"]
    dev = scopes["all"]
    if ((dev["agreement_keep"] or 0) >= .95 and (scopes["other"]["top1_keep"] or 0) >= .99
            and not dev["counts"]["illegal"] and not dev["counts"]["mask_errors"]
            and (not runner.selection or dev["net"] > runner.selection["dev_net"])):
        runner.selection = dict(path=str(path), epoch=runner.epoch, dev_net=dev["net"])
    runner.save(path)
    (output/"best-dev.json").write_text(json.dumps(runner.selection), encoding="utf8")


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    train = parser.add_subparsers(dest="mode").add_parser("formal")
    for name in ("dataset", "config", "output"):
        train.add_argument("--"+name, type=Path, required=True)
    for name in ("manifest-sha", "config-sha"):
        train.add_argument("--"+name, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "formal":
        formal(args)
    else:
        print("parent check only", PARENT, sum(p.numel() for p in parent_model().parameters()))


if __name__ == "__main__":
    main()
