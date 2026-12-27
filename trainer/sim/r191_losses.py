"""Losses use decision-player, signed outcome units. No bootstrap across games."""
import math
import torch
import torch.nn.functional as F

from r191_policy import base, require


def targets(rows, winner, gamma=1., n_step=None, lam=None):
    require(type(winner) is int and winner in (0,1) and rows and 0<=gamma<=1 and
            (n_step is None or type(n_step) is int and n_step>0) and
            (lam is None or n_step is None and 0<=lam<=1), "return settings")
    for i in reversed(range(len(rows))):
        r = rows[i]
        r["outcome"] = 1 if r["player"] == winner else -1
        y = r["outcome"] * gamma**(len(rows)-1-i)
        if n_step and i+n_step < len(rows):
            other = rows[i+n_step]
            y = gamma**n_step * other["critic"] * (1 if r["player"]==other["player"] else -1)
        if lam is not None and i+1<len(rows):
            other = rows[i+1]
            y = gamma * (1 if r["player"]==other["player"] else -1) * (
                lam*other["target"] + (1-lam)*other["critic"])
        r["target"] = y


def reliability(row):
    """Fraction of strictly positive paired CRN gaps for best vs runner-up."""
    if not row.get("leaf"):
        return 1.
    ranked = sorted((v,i) for i,v in enumerate(row["q"]) if v is not None)
    best,second = ranked[-1][1],ranked[-2][1]
    def values(index):
        return {l["seed"]:l["value"] for l in row["leaf"] if l["candidate"]==index}
    a,b = values(best),values(second)
    require(a.keys()==b.keys() and len(a)==6,"paired search worlds")
    return sum(a[k]>b[k] for k in a)/6


def joint(lp, value, mask, rows, parent_lp, weights, temperature=.25, on_policy=None):
    require(temperature>0 and len(rows)==len(lp) and all(
        math.isfinite(w) and w>=0 for w in weights.values()), "loss settings")
    safe = lp.float().masked_fill(~mask,0.)
    p = safe.exp().masked_fill(~mask,0.)
    ref = parent_lp.detach().float().masked_fill(~mask,0.)
    prior = ref.exp().masked_fill(~mask,0.)
    y = value.new_tensor([r["target"] for r in rows]).float()
    parts = dict(value=F.mse_loss(value.float(),y),
                 kl=(prior*(ref-safe)).sum(-1).mean(),
                 ent=-(p*safe).sum(-1).mean())
    ce, ranks, keep, pg = [], [], [], []
    for i,r in enumerate(rows):
        ids = [j for j,v in enumerate(r["q"]) if v is not None]
        if len(ids)>1:
            require(mask[i,ids].all(), "invalid search target")
            q = safe.new_tensor([r["q"][j] for j in ids])
            logits = safe[i,ids]
            advantage = (q.max()-q.min()).clamp(max=1)
            confidence = reliability(r)
            require(0<=confidence<=1, "confidence")
            weight = advantage*confidence
            ce.append(-weight*(F.softmax(q/temperature,0)*F.log_softmax(logits,0)).sum())
            gaps = q[:,None]-q
            valid = gaps>0
            if valid.any():
                ranks.append(confidence*(gaps[valid].clamp(max=1)*
                    F.softplus((logits[None,:]-logits[:,None])[valid])).mean())
        best = int(prior[i].argmax())
        if r["pick"] == best:
            keep.append(-safe[i,best])
        if weights.get("pg"):
            require(on_policy and r["actor"]==on_policy and r["source"]=="model" and
                    r["behavior"] and math.isclose(r["behavior"],r["prior"][r["pick"]])
                    and math.isclose(r["behavior"],p[i,r["pick"]].detach().item(),
                                     rel_tol=1e-4,abs_tol=1e-8), "off-policy")
            pg.append(-safe[i,r["pick"]]*(y[i]-value[i].detach()))
    for name,items in (("policy",ce),("rank",ranks),("keep",keep),("pg",pg)):
        parts[name] = torch.stack(items).mean() if items else safe.sum()*0
    require(weights.keys() <= parts.keys() and any(weights.values()), "loss switches")
    total = sum((-w if k=="ent" else w)*parts[k] for k,w in weights.items() if w)
    require(torch.isfinite(total), "nonfinite loss")
    return total,{k:v.detach().item() for k,v in parts.items()}


def optimizer(net, rates, unfreeze=()):
    """Exact module prefixes for constrained backbone updates."""
    model = base(net)
    require(model.critic_encoder is not model.state_encoder and
            set(rates)<= {"actor","critic","backbone"} and rates and
            all(math.isfinite(v) and v>0 for v in rates.values()), "parameter groups")
    allowed = {"state_encoder","action_encoder","card_embedding","card_id_gate","query",
               "key","value","menu_norm","pool_score","critic_encoder"}
    require(set(unfreeze)<=allowed,"unfreeze scope")
    groups = {k:[] for k in rates}
    for name,param in net.named_parameters():
        key = name.removeprefix("base.").split(".")[0]
        side = "critic" if key in ("critic","critic_encoder") else "actor"
        group = "backbone" if key in allowed else side
        enabled = side in rates and group in rates and (group!="backbone" or key in unfreeze)
        param.requires_grad_(enabled)
        param.grad = None
        if enabled:
            groups[group].append(param)
    require(all(groups.values()),"empty parameter group")
    return torch.optim.AdamW([dict(name=k,lr=rates[k],params=params) for k,params in groups.items()])


def step(loss,opt,clip=1.):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norms = {g["name"]:float(torch.nn.utils.clip_grad_norm_(g["params"],clip,error_if_nonfinite=True))
             for g in opt.param_groups}
    opt.step()
    return norms


def calibration(predictions, outcomes):
    v = torch.tensor(predictions,dtype=torch.float64)
    y = torch.tensor(outcomes,dtype=torch.float64)
    require(v.shape==y.shape and v.numel() and torch.isfinite(v).all() and
            (y.abs()==1).all(), "calibration")
    prob = ((v+1)/2).clamp(0,1)
    truth = (y+1)/2
    bins = (prob*10).long().clamp(max=9)
    ece = sum((prob[bins==i]-truth[bins==i]).sum().abs() for i in range(10))/len(y)
    return dict(mse=(v-y).square().mean().item(), brier=(prob-truth).square().mean().item(),
                ece=ece.item())
