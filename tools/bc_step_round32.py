"""R32 only. Run from the approved checkout, CPU, no resume or CLI overrides."""
import sys
from pathlib import Path
from hashlib import sha256
import json
import math
import random
import subprocess
import zipfile
from copy import deepcopy

BASE="5a17ce42d2b9ad67c68b9cf4781856a3d3298a7d"
ROOT=Path("D:/temp/ws-d11-native-9bfda18")
RUN=ROOT/"r32"
REPO=Path(__file__).resolve().parents[1]
if __name__!="__main__" or len(sys.argv)!=1:
    raise SystemExit("no import or overrides")
sys.argv.extend(map(str,(REPO,ROOT,RUN/"rebuild")))
import levels_round31 as bc
from audit_round27 import g, arena, torch, inputs, ck

need=g.require
sha=bc.sha
DATA="d003264cbb7e6bc59e0276ae6094a4e19d98fd95ecfe5d4dabb08f586363e78e"
SPLITS={"train":"a196e6c549902657afbd9fbaaa410621f934e8dab758d92911e7b4da18ef3f5d",
        "validation":"218fb7bc5f5a3ecb5849534d467502281c0b26a1cf194a15b7b2516bde8bce4a"}
ORIGINAL="fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e"
WEIGHTS="001cd99c274aa7e61a43ffd156e3e11728362429de58eb03ac7223f88df6b2bf"
VOCAB="1ce1e9efeee48e026b9e49b9693acd3fe20d619d74df71765ccce965a0d4cdf1"
ALLOWED={"action_encoder.0.weight","action_encoder.0.bias","action_bias.weight","action_bias.bias"}
DEST=RUN/"isolated"
LOCK=RUN/"spent.json"
SAVE=DEST/"step1.pt"


def git(*args):
    return subprocess.check_output(["git","-C",REPO,*args]).decode().strip()


def write(path,value):
    with path.open("xb") as f:
        f.write(g.canonical(value))


def hashes(net):
    return {k:sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in net.state_dict().items()}


def finite(x):
    need(torch.isfinite(x).all(),"finite")


def budget(path):
    need(not path.exists(),"spent")


def output(path):
    need(path.resolve()==SAVE and not path.exists() and path.resolve()!=ck.resolve(),"output")


def identity(net):
    need(g.weights(net)==WEIGHTS and g.digest(net.card_vocab)==VOCAB and len(net.card_vocab)==79
         and net.action_encoding==2 and sha(ck)==ORIGINAL,"model")


def groups(net,opt):
    ids=[id(p) for group in opt.param_groups for p in group["params"]]
    allowed={id(p) for k,p in net.named_parameters() if k in ALLOWED}
    need(len(ids)==len(ALLOWED) and set(ids)==allowed and
         all(p.requires_grad==(k in ALLOWED) for k,p in net.named_parameters()),"group")


def configure(net):
    for k,p in net.named_parameters():
        p.requires_grad_(k in ALLOWED)
        need(p.device.type=="cpu" and p.grad is None,"initial")
    opt=torch.optim.Adam([p for p in net.parameters() if p.requires_grad],lr=0.0001)
    groups(net,opt)
    need(not opt.state,"empty")
    return opt


def verify_state(net,opt):
    groups(net,opt)
    need(set(opt.state)=={p for p in net.parameters() if p.requires_grad},"slots")
    for slot in opt.state.values():
        need(slot["step"].item()==1,"step")
        for value in slot.values():
            finite(value)


def train_only(rows):
    need(len(rows)==65 and all(r["split"]=="train" for r in rows)
         and sha256(b"".join(g.canonical(r)+b"\n" for r in rows)).hexdigest()==SPLITS["train"],"batch")


def logits(net,rows):
    s,c,ids,mask=[torch.tensor([r[k] for r in rows]) for k in ("state","candidates","ids","mask")]
    scores=net.score_actions(net.state_encoder(s),c,ids)
    finite(scores)
    return scores.masked_fill(~mask,-torch.inf)


@torch.inference_mode()
def evaluate(net,parts,legal):
    result={}
    for k,rows in parts.items():
        values=bc.preview(rows,net)
        scores=logits(net,rows)
        result[k]=dict(n=len(rows),correct=sum(v["correct"] for v in values),
            reasonable=sum(int(i in legal[r["game"],r["seq"]]) for r,i in zip(rows,scores.argmax(1).tolist())),
            logits_sha=sha256(scores.numpy().tobytes()).hexdigest(),
            **{f:math.fsum(x[f] for x in values)/len(values) for f in ("loss","independent","prob")})
    return result


def frozen(before,after):
    need(before.keys()==after.keys() and all(before[k]==after[k] for k in before if k not in ALLOWED),"frozen")


def equal(a,b):
    if isinstance(a,torch.Tensor):
        need(torch.equal(a,b) and a.dtype==b.dtype,"reload")
    elif isinstance(a,dict):
        need(a.keys()==b.keys(),"reload")
        for k in a:
            equal(a[k],b[k])
    else:
        need(a==b,"reload")


def negative(reason,fn,*args):
    try:
        fn(*args)
    except ValueError as exc:
        need(str(exc)==reason,"unexpected rejection")
        return reason
    raise AssertionError(reason)


def main():
    budget(LOCK)
    output(SAVE)
    need(git("rev-parse","HEAD^")==BASE and git("diff","--name-only",BASE,"HEAD")=="tools/bc_step_round32.py"
         and not git("status","--porcelain") and git("branch","--show-current")=="feat/independent-engine-parity","checkout")
    pack=ROOT/"r31/R31-audit.zip"
    need(sha(pack)=="1e8efe1e43edf28717c3dd41ebc74c412f18d794946e5740e83b9bfc632bc535","archive")
    with zipfile.ZipFile(pack) as z:
        items=json.loads(z.read("manifest.json"))
        need(len(items)==40 and len(z.namelist())==41,"manifest")
        for x in items:
            data=z.read(x["path"])
            need(len(data)==x["size"] and sha256(data).hexdigest()==x["sha256"]==sha(ROOT/x["path"]),"file")
    random.seed(31001)
    torch.manual_seed(31001)
    torch.set_num_threads(1)
    need(sha(Path(bc.__file__))=="48d1743eaef3acdb595c3b90c6e2ca7db22419afaf954dcc2712cb30d36fde90","extractor")
    # Rebuild once more inside the same process from the raw cross-engine evidence.
    bc.out=RUN/"authenticated"
    bc.out.mkdir()
    rows,meta,original=bc.extract()
    lines=(RUN/"rebuild/levels.jsonl").read_bytes()
    need(sha256(lines).hexdigest()==DATA,"dataset")
    bc.check([json.loads(l) for l in lines.splitlines()],rows)
    identity(original)
    need(arena.load_checkpoint(ck)["arena_version"]==3 and not g.APPROVED_PLANS,"format")
    parts={k:[x for x in rows if x["split"]==k] for k in SPLITS}
    sets=[]
    for k,x in parts.items():
        need(sha256(b"".join(g.canonical(r)+b"\n" for r in x)).hexdigest()==SPLITS[k],"split")
        sets.append({r["game"] for r in x})
    need(list(map(len,sets))==[15,5] and sets[0].isdisjoint(sets[1]),"games")
    legal={}
    for item in map(json.loads,(bc.out/"inventory.jsonl").read_bytes().splitlines()):
        matches=[x for x in rows if x["tape"]==item["sha"]]
        if not matches:
            continue
        p=Path(item["path"])
        need(sha(p)==item["sha"],"tape")
        tape=p.read_text(encoding="utf-8-sig").splitlines()
        for x in matches:
            event=json.loads(tape[x["seq"]-1])
            need(event["options"]==x["menu"],"order")
            ranks=[(c["cat"]=="C",c["lv"]) for c in event["menu"]["cards"]]
            legal[x["game"],x["seq"]]=[i for i,v in enumerate(ranks) if v==min(ranks)]
    net=deepcopy(original)
    opt=configure(net)
    before=hashes(original)
    identity(net)
    need(all(a.data_ptr()!=b.data_ptr() for a,b in zip(net.parameters(),original.parameters())),"storage")
    pre=evaluate(net,parts,legal)
    for k,count,loss in (("train",11,1.94823938),("validation",6,1.94495814)):
        need(pre[k]["correct"]==count and abs(pre[k]["loss"]-loss)<1e-6,"baseline")
    train=parts["train"]
    train_only(train)
    other=deepcopy(net)
    other.action_encoding=1
    wrong=type("Fake",(),{"param_groups":[dict(params=list(net.parameters()))]})()
    tests=[negative("batch",train_only,train[:-1]+parts["validation"][:1]),
           negative("batch",train_only,list(reversed(train))),negative("model",identity,other),
           negative("group",groups,net,wrong),negative("output",output,ck),
           negative("frozen",frozen,before,dict(before,**{"critic.0.bias":"bad"})),
           negative("finite",finite,torch.tensor(float("nan"))),
           negative("reload",equal,torch.tensor(1),torch.tensor(2))]
    tests+=bc.negatives(rows)
    paths=["tools/bc_step_round32.py","tools/levels_round31.py","tools/audit_round27.py",
           "trainer/python/features.py"]+["trainer/sim/"+n+".py" for n in
           ("native_replay","native_parity","native_arena","encode","arena","training_gate")]
    plan=dict(code=git("rev-parse","HEAD"),base=BASE,files={n:sha(REPO/n) for n in paths},
        meta=meta,seed=31001,device="cpu",batch=65,backward=1,steps=1,optimizer="Adam",
        defaults=opt.defaults,groups=opt.state_dict()["param_groups"],loss="masked CE mean only",
        allowed=sorted(ALLOWED),frozen=sorted(set(before)-ALLOWED),before=before,pre=pre,
        dataset=DATA,splits=SPLITS,assembly=bc.assembly,format_version=3,training_eligible=False)
    DEST.mkdir()
    write(DEST/"plan.json",plan)
    ticket=sha(DEST/"plan.json")
    train_only(train)
    loss=torch.nn.functional.cross_entropy(logits(net,train),torch.tensor([x["index"] for x in train]))
    finite(loss)
    need(abs(loss.item()-pre["train"]["loss"])<1e-6,"loss")
    groups(net,opt)
    # Durable, exclusive consumption before either irreversible call. Never retry.
    write(LOCK,dict(plan=ticket))
    tests.append(negative("spent",budget,LOCK))
    loss.backward()
    norms={}
    for k,p in net.named_parameters():
        if k not in ALLOWED:
            need(p.grad is None,"gradient leak")
            continue
        need(p.grad is not None,"missing gradient")
        finite(p.grad)
        norms[k]=p.grad.double().norm().item()
    total=math.hypot(*norms.values())
    need(math.isfinite(total) and total>0 and not opt.state,"gradient")
    groups(net,opt)
    write(DEST/"gradients.json",dict(norms=norms,total=total,loss=loss.item(),backward=1))
    opt.step()
    write(DEST/"stepped.json",dict(steps=1))
    verify_state(net,opt)
    identity(original)
    after=hashes(net)
    frozen(before,after)
    delta={}
    for k,p in net.named_parameters():
        finite(p)
        if k in ALLOWED:
            change=p.detach().double()-original.state_dict()[k].double()
            delta[k]=[change.norm().item(),change.abs().max().item(),int(change.count_nonzero())]
    need(any(x[0]>0 for x in delta.values()),"no change")
    post=evaluate(net,parts,legal)
    summary=dict(after=after,parameters=g.weights(net),delta=delta,post=post,tests=tests,
                 plan_sha=ticket,backward=1,steps=1,frozen_equal=True,isolated=True)
    payload=dict(summary=summary,plan=plan,model=net.state_dict(),optimizer=opt.state_dict(),
                 vocab=net.card_vocab,encoding=net.action_encoding)
    output(SAVE)
    with SAVE.open("xb") as fp:
        torch.save(payload,fp)
    restored=torch.load(SAVE,map_location="cpu",weights_only=True)
    equal(payload,restored)
    replica=arena.ArenaNet(restored["vocab"]).eval()
    replica.load_state_dict(restored["model"])
    fresh=configure(replica)
    fresh.load_state_dict(restored["optimizer"])
    verify_state(replica,fresh)
    equal(fresh.state_dict(),opt.state_dict())
    need(replica.action_encoding==2 and g.digest(replica.card_vocab)==VOCAB and hashes(replica)==after
         and g.weights(replica)==summary["parameters"] and evaluate(replica,parts,legal)==post,"reload")
    identity(original)
    write(DEST/"verified.json",dict(summary,checkpoint=sha(SAVE),original=sha(ck),reload=True))
    print("verified",summary["parameters"],sha(SAVE))


main()
