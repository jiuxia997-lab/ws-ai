"""Small public-menu health checks and rejection paths. No optimizer updates."""
import copy
import sys
import torch
from r190_release import OUT, DATA, INDEX, CFG, read, write, batches, parent_model, load_index
from r190_dataset import validate_pairs, Certified, MANIFEST, WINDOWS
from r190_train import Runtime, Trainer
from r190_losses import losses
from test_r190_training import reject


def run(device):
    torch.set_num_threads(1)
    torch.manual_seed(190)
    net = parent_model()
    data = Certified(DATA,MANIFEST,net.card_lookup)
    assert len(data.decks)==372
    m = read(DATA/"manifest.json")
    validate_pairs(m)
    assert not set(m["quarantine"]) & data.decks.keys()
    for gid in m["quarantine"]:
        wrong = copy.deepcopy(m)
        wrong["shards"][0]["id"] = gid
        reject(lambda:validate_pairs(wrong))
    for key,val in [("split","other"),("id","C9999"),("spec",m["shards"][1]["spec"])]:
        wrong = copy.deepcopy(m)
        wrong["shards"][0][key] = val
        reject(lambda:validate_pairs(wrong))
    wrong = copy.deepcopy(m)
    wrong["shards"][0] = wrong["shards"][1]
    reject(lambda:validate_pairs(wrong))
    wrong = copy.deepcopy(m)
    wrong["quarantine"].pop(next(iter(m["quarantine"])))
    reject(lambda:validate_pairs(wrong))
    reject(lambda:Certified(DATA,"0"*64,net.card_lookup))
    cfg = read(CFG/"C.json")
    api,idx = load_index(INDEX,cfg)
    cfg.update(targets=sorted(set(WINDOWS.values())),windows=list(WINDOWS))
    rt = Runtime(device)
    r = Trainer(cfg,data.pins,rt,api.SemanticEncoder(433))
    x,f,y,rows = r.move(next(batches("train")))
    r.net.eval()
    ref = r.parent.policy_distribution(**x)
    out = r.net(x,f)
    assert all(torch.equal(a,b) for a,b in zip(out,ref))
    max_diff = max(abs(z-p) for probs,(_,_,a) in zip(ref[0].exp().tolist(),rows) for z,p in zip(probs,a["prior"]))
    assert max_diff < .0001
    loss,_ = losses(out,ref,x,y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(r.net.parameters(),1.,error_if_nonfinite=True)
    assert norm>0
    z = r.net.encoder(f["tokens"],f["token_mask"],f["dense"],f["present"])[:,0][f["inverse"]]
    raw = {k:v[:,0][f["inverse"]] for k,v in f.items() if k!="inverse"}
    torch.testing.assert_close(z,r.net.encoder(**raw),rtol=1e-4,atol=1e-5)
    with torch.no_grad():
        perm = torch.arange(x["mask"].size(1)-1,-1,-1,device=device)
        xp = {k:v if k=="states" else v[:,perm] for k,v in x.items()}
        lp = r.net(xp,dict(f,inverse=f["inverse"][:,perm]))[0]
        torch.testing.assert_close(lp.exp(),out[0][:,perm].exp(),atol=1e-5,rtol=1e-4)
    result = dict(device=device,torch=str(torch.__version__),loss=loss.item(),norm=norm.item(),
                  prior_error=max_diff,quarantine_rejected=12,menus=len(rows))
    print(result)
    write(OUT/f"health-{device}.json",result)


if __name__=="__main__":
    run(sys.argv[1])
