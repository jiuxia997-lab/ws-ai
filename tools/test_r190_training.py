"""Finite synthetic checks only. These are deliberately not certified data."""
import argparse
import copy
import json
from pathlib import Path
import tempfile

import torch
from torch import nn

from r190_train import Trainer, Runtime, ROOT, SOURCE, cert, parent_model, collate
from r190_model import MODES, SCHEMA, drop_ids
from r190_dataset import Certified
from r190_losses import evidence, losses
from r190_metrics import Metrics, acceptance

META = dict(schema=SCHEMA, vocab_size=32, vocab_sha256="a"*64, feature_sha256="b"*64,
            dense_dim=48, max_tokens=96, output_dim=64, parser_version="synthetic-test-only")
PINS = dict(fixture="synthetic-190-v1", splits={"engineering": 190})


class MockSemanticEncoder(nn.Module):
    def __init__(self, vocab_size, output_dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(80, 64), nn.SiLU(), nn.Linear(64, output_dim))

    def forward(self, tokens, token_mask, dense, present):
        pooled = (self.emb(tokens)*token_mask[..., None]).sum(-2)
        return self.net(torch.cat((pooled, dense), -1)).masked_fill(~present[..., None], 0)


class Fixture:
    @staticmethod
    def encode_menu(x, index):
        assert set(x) == {"actions","state","mask","categories","card_ids","candidates","public","occupied"}
        return [a["slot"] for a in x["actions"]]

    @staticmethod
    def collate_semantics(items, *, max_candidates):
        b, n = len(items), max_candidates
        tokens = torch.zeros((b,n,96), dtype=torch.long)
        for i, slots in enumerate(items):
            tokens[i,:len(slots),0] = torch.tensor(slots)
        return dict(tokens=tokens, token_mask=tokens != 0, dense=torch.ones(b,n,48),
                    present=tokens[:,:,0] != 0)


def fixture(parent):
    gen = torch.Generator().manual_seed(190)
    rows = []
    for i in range(16):
        n = 3 + i%5
        start = (0,6,8,10)[i%4]
        view = dict(hnd=0, stage=[None]*5)
        x = dict(state=torch.rand(128, generator=gen).tolist(), mask=[True]*n,
                 candidates=torch.rand(n,120,generator=gen).tolist(),
                 categories=[start+j%2 for j in range(n)], card_ids=[1,1]+[0]*(n-2),
                 actions=[dict(kind="fixture", slot=j) for j in range(n)],
                 public=dict(me=dict(view,hand=[]),op=view), occupied=[False]*5)
        worlds = [[0.2]*6, [-.1]*6] + [None]*(n-2)
        y = dict(pick=0, prior=[1/n]*n, ranking=list(range(n)), seeds=list(range(6)),
                 mean=[.2,-.1]+[None]*(n-2), worlds=worlds, evaluated=[z is not None for z in worlds],
                 tier="reliable", game=f"fixture{i}", seed=i//2, decision=i, seat=1, turn=1,
                 window="fixture", gap=.3, se=0., value=1.)
        cert.validate(x,y)
        rows.append((x,y,"deck"+str(i%10)))
    rows[0][0]["card_ids"][0] = parent.card_vocab[0]
    rows[0][0]["card_ids"][-1] = "unknown"
    return rows


def make(mode, rt):
    torch.manual_seed(190)
    semantic = mode in ("B","C")
    cfg = dict(seed=190, mode=mode, targets=["main_action"], lr=.0001, decay_steps=2,
               rates={"base.group_adapters.0":.0002}, semantic=META if semantic else None)
    return Trainer(cfg, PINS, rt, MockSemanticEncoder(32) if semantic else None, engineering=True)


def pack(runner, rows):
    return collate(rows, runner.parent.card_lookup, runner.cfg["targets"],
                   (Fixture, None) if runner.net.encoder is not None else None)


def reject(fn):
    try:
        fn()
    except (ValueError, RuntimeError, FileNotFoundError):
        return
    raise AssertionError("expected rejection")


def loss_checks():
    ids = torch.tensor([[1,1,2,0]]*128)
    torch.manual_seed(190)
    d = drop_ids(ids, ids>=0, .3)
    torch.manual_seed(190)
    assert torch.equal(d[0], drop_ids(ids, ids>=0, .3)[0])
    assert torch.equal(d[1][:,0], d[1][:,1]) and not d[1][:,3].any()
    assert 0 < d[1].sum() < 384
    x = dict(mask=torch.tensor([[True,True,True],[True,False,False]]),
             categories=torch.zeros(2,3,dtype=torch.long))
    y = dict(worlds=torch.tensor([[[1.]*6,[0.]*6,[.3]*6],[[0.]*6]*3]),
             searched=torch.tensor([[True,True,False],[False]*3]),
             pick=torch.tensor([0,0]), reliable=torch.tensor([False,False]),
             target=torch.tensor([True,True]))
    def run(v):
        logits = torch.tensor([[0.,-30.,v],[0.,0.,0.]], requires_grad=True)
        lp = logits.masked_fill(~x["mask"], -torch.inf).log_softmax(1)
        out = lp, torch.zeros(2,1), lp, None
        total, parts = losses(out, out, x, y, weights=dict(kl=0,keep=0))
        total.backward()
        assert torch.isfinite(logits.grad).all() and abs(float(logits.grad[0,2])) < 1e-6
        return total.item()
    a = run(-4.)
    y["worlds"][0,2] = -500
    assert abs(a-run(8.)) < 1e-5
    y["searched"].zero_()
    assert run(10.) == 0
    cases = torch.tensor([[[0.]*6,[0.]*6,[.001]*6,[.1]*6,[-1.,1.1]*3]])
    flags = evidence(cases, torch.ones(1,5,dtype=torch.bool))
    assert all(flags[k].any() for k in ("positive","negative","weak","tie","uncertain"))
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp,"manifest.json").write_text("{}")
        reject(lambda: list(cert.load(tmp, "0"*64)))
        reject(lambda: Certified(tmp, "0"*64, {}))


def metric_checks():
    pool = [str(i) for i in range(10)]
    m = Metrics(pool, "synthetic")
    p = torch.tensor([[.7,.2,.1]]*4).log()
    s = torch.tensor([[.2,.7,.1],[.7,.2,.1],[.1,.2,.7],[.7,.2,.1]]).log()
    rows = [("main_action",str(i),dict(seed=i//2, pick=k, tier="reliable", mean=[0.,.1,None]))
            for i,k in enumerate((1,0,1,1))]
    x = dict(mask=torch.ones(4,3,dtype=torch.bool), categories=torch.zeros(4,3,dtype=torch.long))
    labels = dict(target=torch.tensor([True]*3+[False]), worlds=torch.zeros(4,3,6),
                  searched=torch.tensor([[True,True,False]]*4))
    cp = torch.zeros(4,1)
    m.add((s,cp,s), (p,cp,p), x, labels, rows)
    report = m.report()
    a = report["scopes"]["all"]
    assert (a["net"], a["per1000"], a["net_per_edit"], a["third"], a["absorption"]) == (1,250,.5,.25,1/3)
    assert report["required_positive"] == 8 and report["paired_seeds"] == 2
    assert report["without_best"] == 0 and report["scopes"]["other"]["top1_keep"] == 1
    reject(lambda: acceptance(report, {}))
    passing = copy.deepcopy(report)
    from r190_dataset import DEVELOPMENT
    passing.update(pool=DEVELOPMENT, decks=dict(zip(DEVELOPMENT,passing["decks"].values())))
    passing.update(split="independent", positive=8, without_best_two=1)
    for v in passing["decks"].values():
        v["counts"]["n"] = 1
    passing["scopes"]["all"]["absorption"] = .01
    audit = dict(isolated=True,assets=85,category_ok=True,truncated=0,leak=0,teacher=0,fallback=0)
    assert acceptance(passing,audit)
    assert not acceptance(passing,dict(audit,leak=1))
    return report


def check_modes(rows, output):
    rt = Runtime("cuda")
    torch.cuda.reset_peak_memory_stats()
    results = {}
    allowed = {"base.group_adapters.0"}
    for mode in MODES:
        if mode == "A1":
            allowed.update(["base.action_bias","base.fuse"])
        if mode == "A2":
            allowed.update("base."+n for n in ("query","key","value","menu_norm","pool_score"))
        if mode == "B":
            allowed.update(["encoder","fusion"])
        r = make(mode, rt)
        assert set(r.net.blocks) == allowed
        assert all(any(k.startswith(n+".") for n in allowed) for k in r.names)
        batch = pack(r, rows)
        x, sem, y, _ = r.move(batch)
        assert x["card_ids"][0, x["mask"][0]].tolist() == [1,1,0]
        assert not x["card_ids"][~x["mask"]].any()
        r.net.eval()
        with torch.no_grad():
            ref = r.parent.policy_distribution(**x)
            before = r.net(x,sem)
            assert all(torch.equal(a,b) for a,b in zip(before,ref))
            assert torch.equal(torch.isfinite(before[0]), x["mask"])
            assert torch.allclose(before[0].exp().sum(1), torch.ones_like(before[-1]), atol=2e-6)
        updates = [r.update([batch]), r.update([pack(r,rows[:7]),pack(r,rows[7:])])]
        assert r.steps == 2 and not r.skips
        drift = r.drift()
        assert any(drift.values())
        if sem is not None:
            assert updates[1]["gradients"]["encoder"] > 0
            assert any(v > 0 for k,v in drift.items() if k.startswith("encoder."))
            h = torch.randn(1,2,192,device="cuda")
            z = torch.ones(1,2,64,device="cuda")
            assert torch.equal(h, r.net.fusion(h,z,torch.zeros(1,2,device="cuda",dtype=torch.bool)))
        r.net.eval()
        with torch.no_grad():
            after = r.net(x,sem)
            assert torch.equal(after[-1], ref[-1]) and r.net.drop_counts == (0,0)
            assert all(torch.equal(a,b) for a,b in zip(ref,r.parent.policy_distribution(**x)))
        metrics = r.evaluate([batch], ["deck"+str(i) for i in range(10)], "synthetic")
        results[mode] = dict(params=sum(p.numel() for p in r.net.parameters()), trainable=sum(r.names.values()),
                             names=r.names, drift=drift, updates=updates, metrics=metrics)
        print(mode, results[mode]["params"], sum(r.names.values()), updates[-1]["losses"]["total"], flush=True)
    path = output / "ENGINEERING_ONLY_C.pt"
    r.history = [metrics]
    r.save(path)
    expected = r.update([batch])  # Before any other trainer resets the global RNG.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    for key, value in (("version","old"),("input_schema",1),("card_vocab",("wrong",))):
        bad = dict(saved,header=dict(saved["header"], **{key:value}))
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            torch.save(bad,Path(tmp)/"invalid.pt")
            reject(lambda: r.restore(Path(tmp)/"invalid.pt"))
    wrong = make("C",rt)
    wrong.header["config"]["semantic"] = dict(META,vocab_sha256="0"*64)
    reject(lambda: wrong.restore(path))
    resumed = make("C",rt)
    resumed.restore(path)
    actual = resumed.update([batch])
    assert actual["dropped"] == expected["dropped"] and actual["step"] == 3
    assert resumed.scheduler.state_dict() == r.scheduler.state_dict()
    delta = max(float((v-resumed.net.state_dict()[k]).abs().max()) for k,v in r.net.state_dict().items())
    assert delta < 1e-6
    torch.save([v.cpu() for v in after],output/"ENGINEERING_ONLY_forward.pt")
    return results, delta

def run(output, stage):
    torch.set_num_threads(1)
    torch.manual_seed(190)
    rows = fixture(parent_model())
    if stage == "cpu":
        r = make("C", Runtime())
        r.restore(output / "ENGINEERING_ONLY_C.pt", resume=False)
        batch = pack(r, rows)
        bad = copy.deepcopy(rows)
        bad[0][0]["state"].pop()
        reject(lambda: pack(r,bad))
        with torch.no_grad():
            out = r.net(*batch[:2])
            saved = torch.load(output/"ENGINEERING_ONLY_forward.pt", weights_only=True)
            for a,b in zip(out,saved):
                torch.testing.assert_close(a,b,rtol=1e-4,atol=3e-5)
            err = float((out[0].exp()-saved[0].exp()).abs().max())
        assets = json.loads((ROOT/"r133/before.json").read_text("utf-8-sig"))
        assert len(assets)==85 and all(cert.digest(ROOT/k)==v.lower() for k,v in assets.items())
        summary = json.loads((output/"gpu.json").read_text())
        summary.update(cpu_max_probability_error=err, assets=len(assets), cpu_torch=str(torch.__version__),
                       checkpoint_sha256=cert.digest(output/"ENGINEERING_ONLY_C.pt"))
        with (output/"summary.json").open("x") as f:
            json.dump(summary,f,indent=2,allow_nan=False)
        print("CPU exchange",err,"assets",len(assets))
        return
    loss_checks()
    report = metric_checks()
    modes, delta = check_modes(rows, output)
    timings = {}
    for precision in ("fp32","fp16","bf16"):
        rt = Runtime("cuda",precision)
        r = make("C",rt)
        batch = pack(r,rows*16)
        torch.cuda.reset_peak_memory_stats()
        warm = r.update([batch])
        timed = [r.update([batch]) for _ in range(3)]
        assert r.steps == 4 and not r.skips
        drift = r.drift()
        assert any(v>0 for k,v in drift.items() if k.startswith("encoder."))
        rate = 768/sum(sum(z["seconds"].values()) for z in timed)
        timings[precision] = dict(warm=warm, measured=timed, samples_per_sec=rate,
                                  peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print(precision,rate,timings[precision]["peak_mib"],flush=True)
    with (output/"gpu.json").open("x") as f:
        json.dump(dict(engineering_only=True, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       runtime=torch.version.cuda, parent=cert.digest(SOURCE), modes=modes, metrics=report,
                       resumed_max_delta=delta, timings=timings, updates=24), f, indent=2,allow_nan=False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("gpu","cpu"))
    parser.add_argument("directory",type=Path)
    args = parser.parse_args()
    run(args.directory,args.stage)
