"""R34 isolated, one local authorization. Default invocation is read-only."""
import json
import math
import random
import subprocess
import sys
import zipfile
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

if __name__ != "__main__":
    raise ImportError("standalone experiment")
args = sys.argv[1:]
root = Path("D:/temp/ws-d11-native-9bfda18")
dest = root/"r34"
sys.argv[1:] = [".", str(root), str(dest)]
import attacks_round33 as r
from audit_round27 import g, arena, inputs, torch

need = g.require
initial = "34019cdc89e754808858cf9b7eb81b4f59fa141d"
extractor = "88efd71ee0c1e7614d50333eab1ad3af62c9d681"
W = {"level": .3, r.MODE: .5, r.CHOICE: .2}
allowed = {"action_encoder.0.weight", "action_encoder.0.bias", "action_bias.weight", "action_bias.bias"}
adam = dict(lr=.0001, betas=(.9,.999), eps=1e-8, weight_decay=0)
tol = 1e-10
ck = root/"r32/isolated/step1.pt"
archive = root/"r33/R33-audit.zip"
levels = root/"r31/final/levels.jsonl"
attacks = root/"r33/final/attacks.jsonl"
pins = {levels:"d003264cbb7e6bc59e0276ae6094a4e19d98fd95ecfe5d4dabb08f586363e78e",
        attacks:"4ddc3fb8fbbe5a95250b99ee151ce10061b81440b47dffdf8477aa7f0d0318e2",
        archive:"de94a3b99799896fde5c3a8e43559c8422a5a0c70d00c074a9df19107fdf74d2",
        ck:"b3f6056ba42f469f8ef904b02c0655cd0cce711061a273d5365b8c80f1e8ca6b",
        root/"r19/r19-test-v2.pt":"fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e"}
origin = "d554226964ad6da904b3d1c3188ac7606b1c2d2fcf3ca01f9e9484812d5b2eed"
vocab = "1ce1e9efeee48e026b9e49b9693acd3fe20d619d74df71765ccce965a0d4cdf1"
spent = dest/"spent.json"


def git(*a):
    return subprocess.check_output(["git",*a]).decode().strip()


def write(name, data):
    with (dest/name).open("xb") as f:
        f.write(g.canonical(data))


def check_files():
    for path,h in pins.items():
        need(r.sha(path)==h,"input")
    need(not g.APPROVED_PLANS and not git("diff",extractor,"--","trainer","tools/attacks_round33.py",
         "tools/levels_round31.py","tools/audit_round27.py"),"code")


def read_data():
    check_files()
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read("manifest.json"))
        need(len(manifest)==96 and len(z.namelist())==97,"manifest")
        for entry in manifest:
            path=entry["path"]
            buf=z.read(path)
            need(sha256(buf).hexdigest()==entry["sha256"] and len(buf)==entry["size"],"archive")
            if path.startswith("r33/final/"):
                need(buf==(root/path).read_bytes(),"input")
    def read(name):
        return list(map(json.loads,(attacks.parent/name).read_bytes().splitlines()))
    meta=inputs()[3]
    original=read("checks.jsonl")[0]["meta"]
    need(original["version"]=="9556333360774cd7d948e7026613ca4a547dabaf" and
         meta["version"]==git("rev-parse","HEAD") and
         dict(meta,version=original["version"])==original and meta["vocab"]==vocab,"meta")
    ranks={(gid,i):v for gid,i,v in read("level_rank.jsonl")}
    rows=[dict(x,decision="level",ties=ranks[x["game"],x["seq"]])
          for x in map(json.loads,levels.read_bytes().splitlines())]
    extra=read("attacks.jsonl")
    r.validate(extra)
    rows+=extra
    need(len(set((x["game"],x["seq"]) for x in rows))==len(rows)==1143,"duplicate")
    for x in rows:
        domain(x)
        need(x["encoding"]==2 and x["vocab"]==vocab and not x["training_eligible"],"version")
    for split,n,counts in (("train",20,[65,408,373]),("validation",7,[25,141,131])):
        part=[x for x in rows if x["split"]==split]
        need(len(set(x["game"] for x in part))==n and
             Counter(x["decision"] for x in part)==dict(zip(W,counts)),"split")
    return rows,[x for x in read("scores.jsonl") if x["model"]=="R32"],meta


def domain(x):
    need(x["split"]==r.split(x["game"]),"split")
    n=len(x["menu"])
    need(x["mask"]==[True]*n and len(x["ids"])==len(x["candidates"])==n and
         0<=x["index"]<n,"domain")


def setup(p):
    need(g.digest(p["vocab"])==vocab and p["encoding"]==2,"model")
    m=arena.ArenaNet(p["vocab"]).eval()
    m.load_state_dict(p["model"])
    for name,t in m.named_parameters():
        t.requires_grad_(name in allowed)
    o=torch.optim.Adam([t for t in m.parameters() if t.requires_grad],**adam)
    scope(m,o)
    return m,o


def scope(m,o):
    params=[t for group in o.param_groups for t in group["params"]]
    need(len(params)==4 and {id(t) for t in params}==
         {id(t) for k,t in m.named_parameters() if k in allowed} and
         {k for k,t in m.named_parameters() if t.requires_grad}==allowed,"scope")


def frozen(m):
    return {k:sha256(t.numpy().tobytes()).hexdigest() for k,t in m.state_dict().items() if k not in allowed}


def batch(rows):
    def pad(key):
        return torch.nn.utils.rnn.pad_sequence([torch.tensor(x[key]) for x in rows],batch_first=True)
    return (torch.tensor([x["state"] for x in rows]),pad("candidates"),pad("ids"),pad("mask"),
            torch.tensor([x["index"] for x in rows]))


def logits(m,b):
    s,c,ids,mask,_=b
    return m.score_actions(m.state_encoder(s),c,ids).masked_fill(~mask,-torch.inf)


def avg(xs):
    return math.fsum(xs)/len(xs)


def metrics(rows):
    return dict(n=len(rows),**{k:avg([x[k] for x in rows]) for k in ("nll","prob","hit","reasonable")})


@torch.no_grad()
def evaluate(m, baseline=False):
    z=logits(m,full)
    need(torch.isfinite(z[full[3]]).all(),"finite")
    result={"logits":sha256(z.numpy().tobytes()).hexdigest()}
    groups={}
    for x,s,ref in zip(rows,z.tolist(),refs,strict=True):
        s=s[:len(x["menu"])]
        j=s.index(max(s))
        i=x["index"]
        den=math.fsum(math.exp(v-max(s)) for v in s)
        loss=max(s)-s[i]+math.log(den)
        if baseline:
            need((x["game"],x["seq"],s,loss)==(ref["game"],ref["seq"],ref["scores"],ref["nll"]),"R33")
        y=dict(hit=int(i==j),reasonable=int(j in (x["ties"] or [i])),nll=loss,prob=math.exp(-loss))
        if x["decision"]==r.MODE:
            y.update(true=x["menu"][i][-1],pred=x["menu"][j][-1])
        if x["decision"]==r.CHOICE:
            need(x["menu"][-1]==[None,None],"skip")
            y.update(stop=int(j==len(s)-1),skip=math.exp(s[-1]-max(s))/den,
                     rank="all" if len(x["ties"])==len(s)-1 else "single" if len(x["ties"])==1 else "partial")
        groups.setdefault((x["split"],x["decision"]),[]).append(y)
    for (part,k),ys in groups.items():
        a=result.setdefault(part,{})[k]=metrics(ys)
        if k==r.MODE:
            classes=("frontal","side")
            a["classes"]={v:metrics([y for y in ys if y["true"]==v]) for v in classes}
            a["balanced"]=avg([v["hit"] for v in a["classes"].values()])
            a["matrix"]=[[sum(y["true"]==v and y["pred"]==w for y in ys) for w in classes] for v in classes]
        if k==r.CHOICE:
            a.update(stop=sum(y["stop"] for y in ys),skip=avg([y["skip"] for y in ys]))
            for key in ("all","single","partial","distinct"):
                subset=[y for y in ys if (y["rank"]!="all" if key=="distinct" else y["rank"]==key)]
                if subset:
                    a[key]=metrics(subset)
    result["macro"]=avg([result["validation"][k]["nll"] for k in W])
    result["weighted"]=sum(W[k]*result["train"][k]["nll"] for k in W)
    return result


def objective(weights):
    need(weights=={"level":.3,"attack_mode":.5,"attack_choice":.2},"loss")
    losses=torch.nn.functional.cross_entropy(logits(model,train),train[-1],reduction="none")
    return sum(weights[k]*losses[indices[k]].mean() for k in W)


def decide(step,values,best,record,stale):
    macro=values["macro"]
    bad=any(values["validation"][k]["nll"]>zero["validation"][k]["nll"]+.02 for k in W)
    refresh=macro<record-tol
    stale=0 if refresh else stale+1
    eligible=(not bad and macro<best-tol and
              values["validation"][r.MODE]["nll"]<zero["validation"][r.MODE]["nll"]-tol)
    stop="degradation" if bad else "patience" if stale>=3 else "budget" if step==20 else ""
    return eligible,min(record,macro) if refresh else record,stale,stop


def guard(count,used):
    need(not used and 0<=count<20,"budget")


def finite(t):
    need(torch.isfinite(t).all(),"finite")


def check_frozen(m):
    need(frozen(m)==fixed,"drift")


def verify(m,opt,step):
    scope(m,opt)
    check_frozen(m)
    need(len(opt.state)==4 and all(st["step"].item()==step for st in opt.state.values()),"Adam")
    for st in opt.state.values():
        for t in st.values():
            finite(t)
    return g.weights(m)


def tests():
    def reject(fn,*a):
        try:
            fn(*a)
        except ValueError:
            return
        raise AssertionError(fn)
    reject(setup,dict(payload,encoding=1))
    reject(need,r.sha(levels)=="0","input")
    reject(verify,model,opt,1)
    class Drift:
        def state_dict(self):
            return {"state_encoder.bad":torch.ones(1)}
    reject(check_frozen,Drift())
    reject(domain,dict(training[0],split="validation"))
    reject(domain,dict(training[0],index=-1))
    reject(domain,dict(training[0],mask=[]))
    reject(objective,dict(W,level=.4))
    reject(scope,model,torch.optim.Adam(model.parameters()))
    reject(finite,torch.tensor(float("nan")))
    reject(guard,20,False)
    reject(guard,0,True)
    need(decide(3,zero,zero["macro"],zero["macro"],2)[3]=="patience","early")
    trial=deepcopy(zero)
    trial["macro"]-=.01
    need(not decide(1,trial,zero["macro"],zero["macro"],0)[0],"mode")
    trial["validation"][r.MODE]["nll"]-=.03
    need(decide(1,trial,zero["macro"],zero["macro"],0)[0],"selection")
    trial["validation"]["level"]["nll"]+=.021
    need(decide(1,trial,zero["macro"],zero["macro"],0)[3]=="degradation","limit")

def save(step,values):
    return dict(step=step,metrics=values,weights=g.weights(model),model=deepcopy(model.state_dict()),
                optimizer=deepcopy(opt.state_dict()),vocab=model.card_vocab,encoding=2,isolated=True)


def run():
    best=None
    record=zero["macro"]
    stale=backward=updates=0
    last=zero
    for step in range(1,21):
        guard(backward,False)
        scope(model,opt)
        old={k:t.detach().clone() for k,t in model.named_parameters() if k in allowed}
        opt.zero_grad(set_to_none=True)
        loss=objective(W)
        finite(loss)
        need(abs(loss.item()-last["weighted"])<1e-6,"train loss")
        backward+=1
        print("backward",backward,flush=True)
        loss.backward()
        gradients={}
        for k,t in model.named_parameters():
            if k in allowed:
                finite(t.grad)
                gradients[k]=t.grad.norm().item()
            else:
                need(t.grad is None,"frozen")
        guard(updates,False)
        updates+=1
        print("Adam",updates,flush=True)
        opt.step()
        weights=verify(model,opt,step)
        delta={k:(model.state_dict()[k]-old[k]).norm().item() for k in old}
        need(any(v>0 for k,v in delta.items() if k!="action_bias.bias"),"change")
        last=evaluate(model)
        accept,record,stale,stop=decide(step,last,best["metrics"]["macro"] if best else zero["macro"],record,stale)
        if accept:
            best=save(step,last)
        log(dict(step=step,backward=backward,updates=updates,gradients=gradients,change=delta,
                 weights=weights,frozen=fixed,stop=stop,stale=stale,selected=accept,**last))
        if stop:
            break
    check_files()
    for key,obj in (("final",save(step,last)),("best",best)):
        if obj is None:
            continue
        file=dest/(key+".pt")
        with file.open("xb") as f:
            torch.save(obj,f)
        p=torch.load(file,map_location="cpu",weights_only=True)
        m,o=setup(p)
        o.load_state_dict(p["optimizer"])
        need(verify(m,o,obj["step"])==obj["weights"] and evaluate(m)==obj["metrics"],"reload")
        need(p["optimizer"]["param_groups"]==obj["optimizer"]["param_groups"],"groups")
        for i,st in obj["optimizer"]["state"].items():
            need(all(torch.equal(t,p["optimizer"]["state"][i][k]) for k,t in st.items()),"state")
    check_files()
    result=dict(backward=backward,updates=updates,best=best["step"] if best else 0,stop=stop,
                rollback=not best or step!=best["step"],reload=True,original=True)
    write("result.json",result)
    print(result)


def log(row):
    with (dest/"curve.jsonl").open("ab") as f:
        f.write(g.canonical(row)+b"\n")


guard(0,spent.exists())
random.seed(34001)
np.random.seed(34001)
torch.manual_seed(34001)
torch.set_num_threads(1)
rows,refs,meta=read_data()
payload=torch.load(ck,map_location="cpu",weights_only=True)
model,opt=setup(payload)
need(g.weights(model)==origin and not opt.state,"origin")
fixed=frozen(model)
training=[x for x in rows if x["split"]=="train"]
indices={k:[i for i,x in enumerate(training) if x["decision"]==k] for k in W}
full,train=batch(rows),batch(training)
zero=evaluate(model,True)
with torch.no_grad():
    need(abs(objective(W).item()-zero["weighted"])<1e-6,"objective")
tests()
print("baseline verified",zero["macro"],zero["weighted"],flush=True)
if args:
    code=git("rev-parse","HEAD")
    need(args==["--once",code] and git("rev-parse","HEAD^")==initial and
         git("branch","--show-current")=="feat/independent-engine-parity" and not git("status","--porcelain")
         and git("rev-parse","@{u}")==code,"commit")
    write("spent.json",dict(code=code,authorized=20))
    write("plan.json",dict(code=code,meta=meta,original=origin,inputs={k.name:v for k,v in pins.items()},
         groups={x["game"]:x["split"] for x in rows},counts=[846,297],weights=W,allowed=sorted(allowed),
         optimizer="fresh Adam",config=adam,threads=1,device="cpu",seed=34001,limit=20,tolerance=tol,
         stop="3 stale macro or any validation NLL > initial + .02 or budget",
         select="lowest eligible macro, earlier tie, macro and mode must improve",
         rollback="R32 on unsafe or no eligible step; quarantine incomplete runs",output="r34"))
    with (dest/"curve.jsonl").open("xb") as f:
        f.write(g.canonical(dict(step=0,updates=0,backward=0,weights=origin,frozen=fixed,**zero))+b"\n")
    try:
        run()
    except BaseException as e:
        write("quarantine.json",dict(error=str(e),rollback="R32",usable=False))
        raise
