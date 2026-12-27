"""One candidate update stream. Evaluation and promotion are separate."""
from pathlib import Path
import torch

import r191_policy as p
import r191_losses as losses


def save(path,net,cfg,index,generation,contract,opt,step,settings,*,engineering):
    header = dict(format="r191_v1",usage=p.ENGINEERING if engineering else "candidate",
                  parent=p.PARENT,config=cfg,generation=generation,pins=contract,
                  architecture=p.architecture(net),semantic=p.semantic_pin(index),
                  weights=p.state_hash(net),step=step,settings=settings)
    with Path(path).open("xb") as f:
        torch.save(dict(header=header,model=net.state_dict(),optimizer=opt.state_dict(),
                        rng=torch.get_rng_state()),f)
    return p.sha(path)


def restore(path,expected,contract,index,*,engineering=False,device="cpu",resume=False):
    p.require(p.sha(path)==expected,"checkpoint SHA")
    data = torch.load(path,map_location="cpu",weights_only=True)
    h = data["header"]
    p.require(h["format"]=="r191_v1" and h["usage"]==(p.ENGINEERING if engineering else "candidate")
              and h["parent"]==p.PARENT and h["semantic"]==p.semantic_pin(index)
              and h["pins"]==contract and h["generation"]>=0,"checkpoint metadata")
    net = p.construct(h["config"],index)
    p.require(h["architecture"]==p.architecture(net),"architecture mismatch")
    p.load_weights(net,data["model"])
    p.require(h["weights"]==p.state_hash(net),"weight mismatch")
    net.to(device)
    opt = None
    if resume:
        opt = losses.optimizer(net,**h["settings"])
        opt.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["rng"])
    return net,h,opt


def update(net,index,anchor,rows,opt,weights,version):
    # Eval mode disables identity dropout for exact likelihoods, gradients still flow.
    net.eval()
    xs = [r["x"] for r in rows]
    with torch.no_grad():
        ref,_,_ = p.forward(anchor,xs)
    lp,v,mask = p.forward(net,xs,index)
    loss,metrics = losses.joint(lp,v,mask,rows,ref,weights,on_policy=version)
    metrics.update(total=float(loss.detach()),norms=losses.step(loss,opt))
    return metrics
