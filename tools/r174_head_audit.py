"""Read-only verification of adapter routing and the historical three-head merge."""
import json
import sys
from pathlib import Path
from r174_protocol import BASE
from r174_verify import digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trainer/sim"))
import arena as a
import torch


def audit():
    torch.set_num_threads(1)
    torch.manual_seed(174)
    parent = BASE / "r168/elo_gated_ppo/r168_v3_SP5.pt"
    directory = BASE / "r171/decoupled_heads"
    data = a.load_checkpoint(parent)
    model = a.build_model_from_checkpoint(data).eval()
    merged = data["model"].copy()
    hashes = {"SP5": digest(parent)}
    expected = {"yesno": (4,), "clockcx": (1,), "attack": (3,)}
    for name, groups in expected.items():
        source = directory / f"r171c_v3_H_{name}.pt"
        hashes[name] = digest(source)
        weights = a.load_checkpoint(source)["model"]
        changed = {k for k in weights if not torch.equal(weights[k], data["model"][k])}
        if not changed or not all(k.startswith(tuple(f"group_adapters.{i}." for i in groups)
                                                + (("yesno_",) if name == "yesno" else ())) for k in changed):
            raise ValueError((name, sorted(changed)))
        merged.update({k: weights[k] for k in changed})
    final = directory / "r171c_v3_H_yn_all3.pt"
    actual = a.load_checkpoint(final)["model"]
    if set(merged) != set(actual) or not all(torch.equal(v, actual[k]) for k, v in merged.items()):
        raise ValueError("historical merge differs")
    hashes["all3"] = digest(final)
    routes = {}
    for cat, name in enumerate(a.ACTION_CATEGORIES):
        model.zero_grad(set_to_none=True)
        _, logits = model.interact(torch.randn(1, model.width), torch.randn(1, 2, model.width),
                                   torch.ones(1, 2, dtype=torch.bool), torch.full((1, 2), cat))
        logits.sum().backward()
        active = [i for i, group in enumerate(model.group_adapters)
                  if any(p.grad is not None and p.grad.abs().sum() > 0 for p in group.parameters())]
        if active != [a.DECISION_GROUP_FOR_CATEGORY[cat]]:
            raise ValueError((name, active))
        routes[name] = active[0]
    return dict(sha256=hashes, historical_merge_exact=True, routes=routes)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
