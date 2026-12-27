"""Isolated R179 failure reproducer. Never substitutes a fallback decision."""
import sys
import torch
from r179_plan import OUT as PREV,old,r,read,write,verify

OUT = PREV.parent/"r180"


def replay(tag):
    if tag=="before":
        OUT.mkdir()
    old.init()
    record = torch.load(PREV/"g2/1791010030.pt",weights_only=False)["game"]
    assert not record["valid"]
    log = dict(protected=verify()["protected"],spec=record["spec"])
    original = r.wire.sync.distribution
    def capture(*args,**kwargs):
        try:
            return original(*args,**kwargs)
        except ValueError as exc:
            tb = exc.__traceback__
            while tb and tb.tb_frame.f_code.co_name!="distribution":
                tb = tb.tb_next
            if tb:
                x = tb.tb_frame.f_locals
                frame,lp = x["frame"],x["lp"]
                log.update(reason=str(exc),kind=frame["t"],turn=frame["turn"],decision=frame["decision"],
                    mask=x["mask"].tolist(),categories=x["cats"],value=float(x["value"]),blocked=x["blocked"],
                    finite=torch.isfinite(lp).tolist(),mass=float(lp.exp().sum()),
                    mass64=float(lp.double().exp().sum()),lp=lp.tolist())
                with (OUT/f"{tag}-input.pt").open("xb") as f:
                    torch.save(args[1:],f)
            raise
    r.wire.sync.distribution = capture
    result,_ = old.game(record["spec"])
    log["result"] = result
    write(OUT/f"{tag}.json",log)
    print(result["valid"],result["roots"],{k:v for k,v in log.items() if k!="result"})


if __name__=="__main__":
    replay(sys.argv[1])
