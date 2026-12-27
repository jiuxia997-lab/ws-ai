"""Development-only choice between natural and game-balanced hierarchical fits."""
from collections import Counter
import sys
import torch
from r180_data import OUT,old,r,read,write,load
from r180_model import fit,public,predict,choose,alternatives
from r180_screen import tune
from r179_raw import play

CFG = dict(width=80,epochs=9,lr=.002,seed=180,patience=2,configs=["natural","game-balanced"],
    choose="single shared checkpoint maximizing dev net + .5 absorbed, then lower loss count",
    method="C only per G1, reject nonpositive conservative advantage or nonpositive cross-category gain")


def train():
    g = read(OUT/"g1.json")
    assert g["upper"]>=.2 and g["selected"]=={"main_action":"C","clock":"C"}
    write(OUT/"training-plan.json",CFG)
    selected = {k:"D" for k in g["selected"]}  # R179 public afterstate input mode
    train,dev = [[z for z in load(tag) if z["kind"] in selected] for tag in ("train","dev")]
    logs,best = {},(-1,)
    for name in CFG["configs"]:
        model = fit(train,dev,CFG["width"],CFG["epochs"],name=="game-balanced")
        opts = [[(j,c,float(a)) for j,c,_,a in alternatives(public(z),o)]
                for z,o in zip(dev,predict(model,dev))]
        cuts = {k:tune(dev,opts,k,"C") for k in selected}
        counts = {k:Counter() for k in selected}
        for z,o in zip(dev,opts):
            k = z["kind"]
            i = z["raw"]
            j = choose(o,i,cuts[k],"C")
            if j!=i:
                counts[k].update(gain=int(j==z["choice"]),lost=int(i==z["choice"]),
                                 absorbed=int(j==z["choice"] and z["high"]),changes=1)
        c = sum(counts.values(),Counter())
        score = (c["gain"]-c["lost"]+.5*c["absorbed"],-c["lost"])
        logs[name] = dict(cuts=cuts,counts=counts,score=score,loss=model["loss"],epoch=model["epoch"])
        if score>best:
            best = score
            ck = dict(name=name,selected=selected,cuts=cuts,model=model,parent=r.digest(r.CHAMP_CKPT))
    path = OUT/"candidate.pt"
    with path.open("xb") as f:
        torch.save(ck,f)
    info = dict(sha=r.digest(path),logs=logs,chosen=ck["name"],parent=ck["parent"],
        parameters=sum(w.numel() for w in ck["model"]["net"].parameters()))
    write(OUT/"frozen.json",info)
    print(info,flush=True)


class Candidate:
    def __init__(self):
        path = OUT/"candidate.pt"
        assert r.digest(path)==read(OUT/"frozen.json")["sha"]
        self.ck = torch.load(path,weights_only=False)
        assert self.ck["parent"]==read(OUT/"plan.json")["parent"]==r.digest(r.CHAMP_CKPT)

    def decide(self,z):
        k,i = z["kind"],z["raw"]
        if k not in self.ck["selected"] or i<0:
            return i,None
        out = predict(self.ck["model"],[public(z)])[0]
        opts = [(j,c,float(a)) for j,c,_,a in alternatives(public(z),out)]
        return choose(opts,i,self.ck["cuts"][k],"C"),out


def smoke():
    old.init()
    candidate = Candidate()
    meter,games = Counter(),[]
    for i,x in enumerate(old.SEEN):
        spec = [1802000000+i,x,old.SEEN[(i+3)%8],1+i%2]
        games.append(play(spec,1+(i//2)%2,candidate,meter))
        if not games[-1]["valid"]:
            break
    write(OUT/"smoke.json",dict(games=games,meter=meter))
    print(len(games),meter,flush=True)
    assert all(g["valid"] and not g["fb"] for g in games)


if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="train":
        train()
    else:
        smoke()
