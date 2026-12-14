"""Pinned BC studies only. No arguments: read-only preflight, no updates."""
import json
import math
import random
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

if __name__ != "__main__":
    raise ImportError("standalone experiment")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"trainer/sim"))
import arena
import training_gate as g
import torch

need = g.require
root = Path("D:/temp/ws-d11-native-9bfda18")
dest = root/"r39"
prior = root/"r37"
initial = "dc32ee36d7a398c57083beb30215bd2e1dcb2c55"
MODE, CHOICE, MAIN = "attack_mode", "attack_choice", "main_action"
W = {"level": .2, MODE: .3, CHOICE: .1, MAIN: .4}
actions = {"action_encoder.0.weight", "action_encoder.0.bias", "action_bias.weight", "action_bias.bias"}
adam = dict(lr=.0001, betas=(.9,.999), eps=1e-8, weight_decay=0)

origin = "4a8e52f41135a13e1b68a64120a75d55bf0c0f77da3bd968a81d99aa53f97e27"
vocab = "1ce1e9efeee48e026b9e49b9693acd3fe20d619d74df71765ccce965a0d4cdf1"
models = {"R19":"r19/r19-test-v2.pt", "R32":"r32/isolated/step1.pt",
          "R34":"r34/best.pt", "R37":"r37/best.pt"}
extra = {"state_encoder.0.weight","state_encoder.0.bias"}
studies = {name: actions | extra for name in ("M1","M2","P1","P2")}
nodes = (0,20,50,100,200,300)
budget = 300
pins = {
    "r37/plan.json":"9c25d910475e514b45dff739c5b64cbddcdb7afe1e9b1b338530758868498036",
    "r37/curve.jsonl":"053ace9e8f536e0749d23e60db2f4fda2be37b438daffa619c598098e1ecacad",
    "r37/R37-audit.zip":"1a4b7a35f79df661866442dc0ddeefe266ef30189942fe007d80cd707c60219b",
    "r37/best.pt":"dd200869664e25cf3d4d3d1fb3621c00d1a369151507a1f7dd3d48a4a7822b68",
    "r33/final/level_rank.jsonl":"b0d8d793379c12691b2f296140b4c6d78ac76acf791b45f965e70b7f297b7d0f",
}


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return list(map(json.loads,p.read_bytes().splitlines()))


def git(*args):
    return subprocess.check_output(["git",*args]).decode().strip()


def write(p,obj):
    with p.open("xb") as f:
        f.write(g.canonical(obj))


def key(x):
    return x["game"],x["seq"]


def check_inputs():
    for path,digest in pins.items():
        need(sha(root/path)==digest,path)
    need(not g.APPROVED_PLANS and not git("diff",initial,"--","trainer"),"version")


def dataset():
    check_inputs()
    plan=read(prior/"plan.json")
    levels="r31/final/levels.jsonl"
    attacks="r33/final/attacks.jsonl"
    mains=["r35/verified/main.jsonl","r36/release/main.jsonl"]
    for path in [levels,attacks,*mains,*list(models.values())[:3]]:
        pins[path]=plan["inputs"][str(Path(path))]
    pins["r37/samples.json"]=plan["manifest"]
    pins["r37/quarantine-list.json"]=plan["excluded"]
    check_inputs()
    ranks={(gid,i):v for gid,i,v in lines(root/"r33/final/level_rank.jsonl")}
    data=[dict(x,decision="level",ties=ranks[key(x)]) for x in lines(root/levels)]
    data.extend(lines(root/attacks))
    for p in mains:
        data.extend(dict(x,ties=None) for x in lines(root/p))
    by_id={key(x):x for x in data}
    excluded=read(prior/"quarantine-list.json")
    need(len(data)==len(by_id)==1240 and len(excluded)==2,"identity")
    for x in excluded:
        need(by_id.pop(key(x))["seal"]==x["seal"],"quarantine")
    manifest=read(prior/"samples.json")
    accepted=[]
    for ticket in manifest:
        x=by_id.pop(key(ticket))
        n=len(x["menu"])
        need(g.digest(x)==ticket["digest"] and x["split"]==plan["groups"][x["game"]]
             and x["decision"]==ticket["decision"] and x["seal"]==ticket["seal"]
             and x["encoding"]==2 and x["vocab"]==vocab and not x["training_eligible"]
             and x["mask"]==[True]*n and n==len(x["ids"])==len(x["candidates"])
             and 0<=x["index"]==ticket["index"]<n,"domain")
        accepted.append(x)
    need(not by_id and W==plan["weights"] and plan["original"]==origin,"manifest")
    for part,counts in [("train",[65,408,373,65]),("validation",[25,141,131,30])]:
        need(Counter(x["decision"] for x in accepted if x["split"]==part)==dict(zip(W,counts)),"split")
    return accepted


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


def detail(ys):
    summary=metrics(ys)
    summary.update(pred=dict(Counter(y["pred"] for y in ys)))
    for key in ("class_hit","end_probability","end_rank","instance_prob","margin","bias","interaction","instance_hit"):
        if key in ys[0]:
            summary[key]=avg([y[key] for y in ys])
    if "margin" in ys[0]:
        vals=sorted(y["margin"] for y in ys)
        summary["spread"]=[vals[i] for i in (0,len(vals)//4,len(vals)//2,3*len(vals)//4,-1)]
    return summary


def breakdown(ys):
    groups={}
    for y in ys:
        for label in ["all"]+y["labels"]:
            groups.setdefault(label,[]).append(y)
    return {k:detail(v) for k,v in groups.items()}


def metrics(rows):
    return dict(n=len(rows),**{k:avg([x[k] for x in rows]) for k in ("nll","prob","hit","reasonable")})


@torch.no_grad()
def evaluate(m):
    z=logits(m,full)
    need(torch.isfinite(z[full[3]]).all(),"finite")
    result={"decoding":[],"logits":sha256(z.numpy().tobytes()).hexdigest()}
    groups={}
    actions=m.action_encoder(full[1])+m.card_embedding(full[2])
    biases=m.action_bias(actions).squeeze(-1)
    groups_by_size=lambda n: "n<=10" if n<=10 else "n11-20" if n<=20 else "n>20"
    for x,s,bias in zip(rows,z.tolist(),biases.tolist(),strict=True):
        s=s[:len(x["menu"])]
        j=s.index(max(s))
        i=x["index"]
        den=math.fsum(math.exp(v-max(s)) for v in s)
        loss=max(s)-s[i]+math.log(den)
        y=dict(hit=int(i==j),reasonable=int(j in (x["ties"] or [i])),nll=loss,prob=math.exp(-loss))
        if x["decision"]==MAIN:
            kinds=[a["kind"] for a in x["menu"]]
            end=kinds.index("pass")
            need(kinds.count("pass")==1 and kinds[i]==x["kind"] and x["uids"][i]==x["uid"],"label")
            labels=["R35" if "window" not in x else "R36",
                    "opening" if x["turn"]==1 else "ordinary",
                    "turn1" if x["turn"]==1 else "turn2" if x["turn"]==2 else "later",
                    x["decks"][x["seat"]-1],groups_by_size(len(s))]
            probs=[math.exp(v-max(s))/den for v in s]
            play=[k for k,c in enumerate(kinds) if c=="play_char"]
            cont=max((k for k in range(len(s)) if k!=end),key=s.__getitem__)
            gate=end if probs[end]>=.5 else cont
            def decoding(k):
                return [kinds[k],k==i,kinds[i]==kinds[k] and x["uids"][i]==x["uids"][k]]
            result["decoding"].append(dict(split=x["split"],game=x["game"],seq=x["seq"],
                labels=labels,truth=kinds[i],flat=decoding(j),gate=decoding(gate),
                n=len(s),instances=len({x["uids"][k] for k in play}),
                slots=len({x["menu"][k]["slot"] for k in play}),
                highest=probs[cont],end=probs[end],continuing=1-probs[end],
                exact=probs[i],instance=sum(probs[k] for k in play if x["uids"][i]==x["uids"][k]),
                mass={c:sum(p for p,w in zip(probs,kinds) if w==c)
                      for c in ("play_char","move","use_act","play_event")}))
            if x["kind"]=="play_char":
                labels.append("paid" if x.get("paid") else "free")
            y.update(true=kinds[i],pred=kinds[j],class_hit=int(kinds[i]==kinds[j]),
                     end_probability=math.exp(s[end]-max(s))/den,
                     end_rank=1+sum(v>s[end] for v in s),
                     instance_hit=int(kinds[i]==kinds[j] and x["uids"][i]==x["uids"][j]),
                     instance_prob=math.fsum(math.exp(v-max(s))/den for k,v in enumerate(s)
                              if kinds[k]==kinds[i] and x["uids"][k]==x["uids"][i]),labels=labels)
        if x["decision"]==MODE:
            a=x["candidates"][0]
            slot=arena.features.CARD_DIM
            front=next(k for k,v in enumerate(x["menu"]) if v[-1]=="frontal")
            lv="zero" if a[slot+8]==0 else "positive"
            weak="weaker" if round(a[2]*12000)<round(a[slot+9]*16000) else "not_weaker"
            gap=s[front]-s[1-front]
            shift=bias[front]-bias[1-front]
            y.update(margin=gap,bias=shift,interaction=gap-shift,
                     labels=[lv,weak,lv+"_"+weak,"other" if (lv,weak)!=("zero","weaker") else "weak0"])
            y.update(true=x["menu"][i][-1],pred=x["menu"][j][-1])
        if x["decision"]==CHOICE:
            need(x["menu"][-1]==[None,None],"skip")
            y.update(gap=s[-1]-s[i],offset=bias[len(s)-1]-bias[i],stop=int(j==len(s)-1),skip=math.exp(s[-1]-max(s))/den,
                     rank="all" if len(x["ties"])==len(s)-1 else "single" if len(x["ties"])==1 else "partial")
        groups.setdefault((x["split"],x["decision"]),[]).append(y)
    for (part,k),ys in groups.items():
        a=result.setdefault(part,{})[k]=metrics(ys)
        if k==MAIN:
            for label in ("play_char","pass"):
                a[label]=breakdown([y for y in ys if y["true"]==label])
            a["balanced"]=avg([a[kind]["all"]["class_hit"] for kind in ("play_char","pass")])
        if k==MODE:
            a["strata"]=breakdown(ys)
            classes=("frontal","side")
            a["classes"]={v:metrics([y for y in ys if y["true"]==v]) for v in classes}
            a["balanced"]=avg([v["hit"] for v in a["classes"].values()])
            a["balanced_ce"]=avg([v["nll"] for v in a["classes"].values()])
            a["matrix"]=[[sum(y["true"]==v and y["pred"]==w for y in ys) for w in classes] for v in classes]
        if k==CHOICE:
            a.update(gap=avg([y["gap"] for y in ys]),offset=avg([y["offset"] for y in ys]),stop=sum(y["stop"] for y in ys),skip=avg([y["skip"] for y in ys]))
            for key in ("all","single","partial","distinct"):
                subset=[y for y in ys if (y["rank"]!="all" if key=="distinct" else y["rank"]==key)]
                if subset:
                    a[key]=metrics(subset)
    result["macro"]=avg([result["validation"][k]["nll"] for k in W])
    result["weighted"]=sum(W[k]*result["train"][k]["nll"] for k in W)
    return result


def finite(t):
    need(torch.isfinite(t).all(),"non-finite")


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def model_of(p,allowed):
    cards=p.get("vocab",p.get("card_vocab"))
    need(g.digest(cards)==vocab and p.get("encoding",p.get("action_encoding_version"))==2,"codec")
    m=arena.ArenaNet(cards).eval()
    m.load_state_dict(p["model"])
    for k,t in m.named_parameters():
        t.requires_grad_(k in allowed)
        finite(t)
    return m


def reference():
    result={}
    base=load(root/models["R19"])["model"]
    for k,path in models.items():
        m=model_of(load(root/path),set())
        for name,t in m.state_dict().items():
            if name not in actions:
                need(torch.equal(base[name],t),"initial freeze")
        need(not torch.count_nonzero(m.card_embedding.weight),"embedding")
        result[k]=dict(weights=g.weights(m),**evaluate(m))
    need(result["R34"]["weights"]==origin and result["R37"]["weights"]==
         "445fbd39f32a21254c9570993accffb4b45e1f6351a18978f73184683b306475","history")
    for k,i in [("R34",0),("R37",20)]:
        need(all(result[k][a]==history[i][a] for a in ("logits","macro","weighted")),"forward")
    for part,total in [("train",405),("validation",139)]:
        data=[x for x in rows if x["split"]==part]
        summary={}
        for kind in W:
            pool=[x for x in data if x["decision"]==kind]
            summary[kind]=dict(nll=avg([math.log(len(x["menu"])) for x in pool]),
                exact=avg([1/len(x["menu"]) for x in pool]),
                reasonable=avg([len(x["ties"] or [0])/len(x["menu"]) for x in pool]))
        for k,labels in [(MODE,("frontal","side")),(MAIN,("play_char","pass"))]:
            def true(x):
                return x["kind"] if k==MAIN else x["menu"][x["index"]][-1]
            pool=[x for x in data if x["decision"]==k]
            tr=[true(x) for x in training if x["decision"]==k]
            targets=[true(x) for x in pool]
            summary[k].update(always={y:targets.count(y) for y in labels},
                prior_nll=avg([-math.log(tr.count(t)/len(tr)) for t in targets]))
            if k==MAIN:
                summary[k]["uniform_end"]={y:avg([1/len(x["menu"]) for x in pool if true(x)==y])
                                            for y in labels}
            else:
                def diagnostic(x):
                    a=x["candidates"][0]
                    return "side" if a[98]==0 and round(a[2]*12000)<round(a[99]*16000) else "frontal"
                hits=sum(true(x)==diagnostic(x) for x in pool)
                need(hits==total,"reference")
                summary[k]["diagnostic"]=hits
        result[part]=summary
    return result


def scope(m,o,allowed):
    ps=[t for group in o.param_groups for t in group["params"]]
    need(len(ps)==len(allowed) and {id(t) for t in ps}==
         {id(t) for k,t in m.named_parameters() if k in allowed} and
         {k for k,t in m.named_parameters() if t.requires_grad}==allowed and
         all(group[k]==v for group in o.param_groups for k,v in adam.items()),"scope")


def initialize(allowed):
    m=model_of(load(root/models["R34"]),allowed)
    o=torch.optim.Adam([t for t in m.parameters() if t.requires_grad],**adam)
    scope(m,o,allowed)
    need(not o.state and g.weights(m)==origin,"fresh")
    return m,o


def verify(m,o,step,allowed):
    scope(m,o,allowed)
    need(len(o.state)==(len(allowed) if step else 0),"state count")
    for state in o.state.values():
        need(state["step"].item()==step,"Adam step")
        for v in state.values():
            finite(v)
    for k,t in m.state_dict().items():
        finite(t)
        need(k in allowed or torch.equal(t,source[k]),"drift")


def checkpoint(folder,m,o,step,allowed):
    stats=evaluate(m)
    path=folder/f"step-{step}.pt"
    with path.open("xb") as f:
        torch.save(dict(step=step,metrics=stats,weights=g.weights(m),model=m.state_dict(),
                        optimizer=o.state_dict(),vocab=m.card_vocab,encoding=2,isolated=True),f)
    p=load(path)
    clone,new=initialize(allowed)
    clone.load_state_dict(p["model"])
    new.load_state_dict(p["optimizer"])
    verify(clone,new,step,allowed)
    need(p["step"]==step and g.digest(p["vocab"])==vocab and p["encoding"]==2 and
         g.weights(clone)==p["weights"]==g.weights(m) and evaluate(clone)==stats==p["metrics"],"reload")
    for index,state in o.state_dict()["state"].items():
        need(all(torch.equal(t,new.state_dict()["state"][index][k]) for k,t in state.items()),"moments")
    write(folder/f"metrics-{step}.json",dict(step=step,sha256=sha(path),weights=p["weights"],**stats))
    print(folder.name,step,stats["weighted"],stats["macro"],flush=True)
    return stats


def losses(m):
    z=logits(m,train)
    finite(z[train[3]])
    target=train[-1]
    ce=torch.nn.functional.cross_entropy(z,target,reduction="none")
    stats={"ce":ce.mean()}
    if study.startswith("M"):
        front=torch.tensor([x["menu"][x["index"]][-1]=="frontal" for x in subset])
        need(int(front.sum())==337 and len(front)==408,"class sizes")
        stats["balanced"]=(ce[front].mean()+ce[~front].mean())*.5
        loss=stats["balanced"] if study=="M2" else stats["ce"]
    else:
        end=torch.tensor([next(i for i,u in enumerate(x["menu"]) if u["kind"]=="pass") for x in subset])
        stop=end==target
        cont=z.scatter(1,end[:,None],-torch.inf).logsumexp(1)
        chosen=z.gather(1,target[:,None]).flatten()
        gate=z.logsumexp(1)-torch.where(stop,chosen,cont)
        cond=torch.where(stop,0.,cont-chosen)
        need(torch.allclose(gate+cond,ce,atol=1e-6),"factorization")
        stats.update(gate=gate.mean(),conditional=cond.mean())
        loss=(2*gate+cond).mean() if study=="P2" else stats["ce"]
    finite(loss)
    return loss,stats


def independent(stats):
    if study.startswith("M"):
        return stats["train"][MODE]["balanced_ce" if study=="M2" else "nll"]
    return avg([-math.log(x["exact"])-(math.log(x["end"] if x["truth"]=="pass"
                else x["continuing"]) if study=="P2" else 0.)
                for x in stats["decoding"] if x["split"]=="train"])


def guard(n,spent):
    need(not spent and 0<=n<budget,"authorization")


def run(folder,allowed):
    random.seed(37001)
    np.random.seed(37001)
    torch.manual_seed(37001)
    m,o=initialize(allowed)
    verify(m,o,0,allowed)
    zero=checkpoint(folder,m,o,0,allowed)
    best=independent(zero)
    selected=0
    with (folder/"steps.jsonl").open("xb") as stream:
        for step in range(1,budget+1):
            guard(step-1,False)
            scope(m,o,allowed)
            old={k:t.detach().clone() for k,t in m.named_parameters() if k in allowed}
            o.zero_grad(set_to_none=True)
            loss,parts=losses(m)
            print(folder.name,"backward",step,flush=True)
            loss.backward()
            grad={}
            for k,t in m.named_parameters():
                if k in allowed:
                    finite(t.grad)
                    grad[k]=t.grad.norm().item()
                else:
                    need(t.grad is None,"frozen")
            print(folder.name,"Adam",step,flush=True)
            o.step()
            verify(m,o,step,allowed)
            with torch.no_grad():
                after,per_type=losses(m)
            changes={k:(m.state_dict()[k]-v).norm().item() for k,v in old.items()}
            record=dict(step=step,backward=step,adam=step,weights=g.weights(m),before=loss.item(),
                        weighted=after.item(),train={k:v.item() for k,v in per_type.items()},
                        gradients=grad,change=changes,frozen=True,finite=True,
                        moments={k:[o.state[t][a].norm().item() for a in ("exp_avg","exp_avg_sq")]
                                 for k,t in m.named_parameters() if k in allowed})
            stream.write(json.dumps(record,allow_nan=False).encode()+b"\n")
            stream.flush()
            if step in nodes:
                check_inputs()
                obs=checkpoint(folder,m,o,step,allowed)
                value=independent(obs)
                need(abs(value-after.item())<2e-6,"objective")
                if value<best-1e-10:
                    selected,best=step,value
    check_inputs()
    write(folder/"result.json",dict(backward=step,adam=step,stop="budget",nll_screen=selected,
                                    deploy=False,rollback="unchanged R34",reload=True))


def freeze(code,refs):
    write(dest/"baseline.json",refs)
    for name,allowed in studies.items():
        folder=dest/("R39-"+name)
        folder.mkdir()
        write(folder/"plan.json",dict(code=code,source=sha(Path(__file__)),inputs=pins,
            torch=str(torch.__version__),seed=37001,threads=1,device="cpu",optimizer=adam,
            initial=origin,output=folder.name,allowed=sorted(allowed),objective=name,
            batch="408 attack_mode" if name.startswith("M") else "65 main_action",validation=327,nodes=nodes,limit=budget,
            stop="budget; quarantine on any data, scope, finite, budget, integrity or reload failure",
            screen="minimum node training objective, first tie, diagnostic only; no promotion"))


def execute(code,refs):
    need(git("rev-parse","HEAD")==git("rev-parse","@{u}")==code and git("rev-parse","HEAD^")==initial
         and git("branch","--show-current")=="feat/independent-engine-parity"
         and not git("status","--porcelain") and git("diff","--name-only",initial)==
         "tools/bc_experiment.py","freeze")
    freeze(code,refs)
    for name,allowed in studies.items():
        folder=dest/("R39-"+name)
        spent=folder/"spent.json"
        check_inputs()
        guard(0,spent.exists())
        write(spent,dict(code=code,plan=sha(folder/"plan.json"),authorized=budget))
        try:
            select(name)
            run(folder,allowed)
        except BaseException as e:
            write(folder/"quarantine.json",dict(error=str(e),rollback="R34",usable=False))
            raise


def select(name):
    global study,subset,train
    study=name
    subset=[x for x in training if x["decision"]==(MODE if name.startswith("M") else MAIN)]
    train=batch(subset)


def previous():
    import zipfile
    archive=root/"r38/R38-audit.zip"
    need(sha(archive)=="7f1761739917976a70372899d9e1051b5d24b3f46f6a969fd1283dac295db209","archive")
    result={}
    with zipfile.ZipFile(archive) as z:
        hashes={x["path"]:x["sha256"] for x in json.loads(z.read("manifest.json"))}
    for group in "AB":
        for step in nodes[1:]:
            path=f"r38/R38-{group}/step-{step}.pt"
            need(sha(root/path)==hashes[path],"history")
            obj=load(root/path)
            stats=evaluate(model_of(obj,set()))
            need(stats["logits"]==obj["metrics"]["logits"],"prior")
            result[group+str(step)]=stats["decoding"]
    return result


torch.set_num_threads(1)
rows=dataset()
training=[x for x in rows if x["split"]=="train"]
full=batch(rows)
history=lines(prior/"curve.jsonl")
source=load(root/models["R34"])["model"]
refs=reference()
refs["prior_decoding"]=previous()
for name,allowed in studies.items():
    select(name)
    m,o=initialize(allowed)
    verify(m,o,0,allowed)
    with torch.no_grad():
        need(abs(losses(m)[0].item()-independent(refs["R34"]))<1e-6,"loss")
    for fn,args in [(guard,(budget,False)),(guard,(0,True)),(scope,(m,o,allowed|{"critic.0.bias"}))]:
        try:
            fn(*args)
        except ValueError:
            continue
        raise AssertionError("guard")
print("preflight",refs["train"][MODE],refs["validation"][MODE],flush=True)
if len(sys.argv)>1:
    need(len(sys.argv)==3 and sys.argv[1]=="--once","usage")
    execute(sys.argv[2],refs)
