"""One bounded CPU verification. No calls to play_game, collection or formal training."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from r191_selfplay import p, replay, rollout, train, losses, run
import cards

MODE = "H_yn_all3"
OUT = Path("D:/temp/ws-d11-native-9bfda18/r191-a")
counts = Counter()
metrics = {}


def menu(n=3):
    actions = [dict(kind="play_char",card="unknown" if i else "synthetic",slot=None,ability=None,
                    destination=None,skip=False,source="hand",target=None,instance=i,amount=1)
               for i in range(n)]
    return dict(state=[.1]*128,candidates=[[.1*i]*120 for i in range(n)],categories=[0]*n,
                actions=actions,mask=[True]*n,yesno=None)


def pair(specs, contract, catalog):
    games = []
    for s in specs:
        rows = []
        for i,v in enumerate(s["versions"]):
            x = menu(2)
            r = dict(seq=i,x=x,actor=v,player=i,turn=1,phase="Main",decision="main_action",
                     prior=[.4,.6],critic=.2,pick=1,behavior=.6,source="model",observed=True,
                     executed=x["actions"][1],q=[None,None],coverage=[False]*2,leaf=None)
            r["receipt"] = replay.seal(r)
            rows.append(r)
            counts["records"] += 1
        losses.targets(rows,0)
        games.append(dict(spec=s,models=[catalog[v] for v in s["versions"]],pins=contract,rows=rows,
                          errors=[],ended=True,truncated=False,winner=0,returns={},
                          terminal=dict(winner=0,post_answers=0,conserved=True,tail=[])))
    return games


class Framework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = p.parent()
        cls.current = p.Snapshot.freeze(cls.net,1,MODE)
        cls.old = p.Snapshot.freeze(cls.net,0,MODE)
        cls.catalog = {a.version:replay.manifest(a) for a in (cls.current,cls.old)}
        cls.pool = replay.registry()
        cls.contract = replay.pins(cls.pool)
        cls.specs = list(replay.schedule(cls.pool,cls.current,cls.old,[cls.old],{"history":1},191))
        metrics.update(pins=cls.contract,models=cls.catalog,scheduled_pairs=len(cls.specs))

    def test_schedule(self):
        self.assertEqual(self.specs,list(replay.schedule(self.pool,self.current,self.old,
                                                        [self.old],{"history":1},191)))
        self.assertEqual(len(self.specs),55)
        self.assertEqual(Counter(g["names"][0] for pair in self.specs for g in pair),
                         Counter({k:11 for k in self.pool}))
        for a,b in self.specs:
            self.assertEqual(a["names"],b["names"][::-1])
            self.assertEqual(a["versions"],b["versions"][::-1])
            self.assertEqual(a["seed"],b["seed"])
            self.assertEqual(a["first"],b["first"])
        with self.assertRaises(ValueError):
            replay.registry(["wuyue"])

    def test_returns(self):
        rows = [dict(player=i,critic=.5) for i in (1,0,0)]
        losses.targets(rows,1,gamma=.5)
        self.assertEqual([r["target"] for r in rows],[.25,-.5,-1])
        losses.targets(rows,1,n_step=1)
        self.assertEqual(rows[0]["target"],-.5)
        losses.targets(rows,1,lam=1)
        self.assertEqual(rows[0]["target"],1)
        self.assertEqual(losses.calibration([1,-1],[1,-1])["ece"],0)

    def test_search_evidence(self):
        games = pair(self.specs[0],self.contract,self.catalog)
        r = games[0]["rows"][0]
        r.update(source="v4",behavior=None,q=[0.,.5],coverage=[True,True],
                 branch_version=r["actor"],branch_weights=self.catalog[r["actor"]]["branch_weights"],
                 leaf=[dict(candidate=i,seed=k,value=i*(.75 if k<4 else 0.),terminal=False)
                       for i in range(2) for k in range(6)])
        r["receipt"] = replay.seal(r)
        self.assertAlmostEqual(losses.reliability(r),4/6)
        replay.certify(games,self.contract,self.pool,self.catalog,"train")
        r["leaf"][0]["seed"] = 1234
        r["receipt"] = replay.seal(r)
        with self.assertRaises(ValueError):
            replay.certify(games,self.contract,self.pool,self.catalog,"train")

    def test_driver_boundary(self):
        db = {"x":cards.Card("x"),"y":cards.Card("y",cat="Climax")}
        gs = rollout.live_search.TrackedState(db,[["x","y"]*25]*2,seed=191)
        gs.moves = []
        eng = rollout.training_gate.StrictEngine(gs,191)
        op = gs.players[1]
        from state import Zone
        host = op.deck.top
        gs.move(host,next(iter(op.stage.values())))
        host.markers = Zone("marker",host=host)
        for zone in [op.hand,op.stock,op.memory,host.markers]:
            c = op.deck.top
            gs.move(c,zone,face_up=False)
            with self.assertRaises(ValueError):
                rollout.check_visible(gs,dict(p=1,t="choose",uids=[c.uid]))
        with self.assertRaises(ValueError):
            rollout.check_visible(gs,dict(p=1,t="choose",uids=[op.deck.top.uid]))
        rows = []
        driver = rollout.Driver(eng,self.current,torch.Generator().manual_seed(191),rows,None)
        req = dict(p=1,t="main_action",acts=[dict(kind="pass")],cards=[None],amt=1,opt=0)
        self.assertEqual(driver.answer(req),req["acts"][0])
        self.assertEqual(rows[0]["pick"],0)
        counts["records"] += len(rows)

    def test_snapshot(self):
        net = deepcopy(self.net)
        snap = p.Snapshot.freeze(net,1,MODE)
        prior = snap.infer(menu())
        with torch.no_grad():
            next(net.parameters()).add_(1)
        snap.check()
        self.assertEqual(prior,snap.infer(menu()))
        with torch.no_grad():
            next(snap._net.parameters()).add_(1)
        with self.assertRaises(ValueError):
            snap.check()

    def test_hidden(self):
        db = {"x":cards.Card("x"),"y":cards.Card("y",cat="Climax")}
        gs = rollout.live_search.TrackedState(db,[["x","y"]*25]*2,seed=191)
        eng = rollout.training_gate.StrictEngine(gs,191)
        req = dict(p=1,t="main_action",acts=[dict(kind="pass")],cards=[None],amt=1,opt=0)
        actions = p.arena.enumerate_actions(eng,req)
        op = gs.players[1]
        for zone in [op.hand,op.stock,op.memory]:
            c = op.deck.cards.pop()
            c.face_up = False
            zone.cards.append(c)
        x = p.project(eng,req,actions,self.net)
        for zone in [op.hand,op.stock,op.memory]:
            c = zone.cards[0]
            c.card = db["y" if c.id=="x" else "x"]
        for player in gs.players:
            player.deck.cards.reverse()
        self.assertEqual(x,p.project(eng,req,actions,self.net))
        with self.assertRaises(ValueError):
            self.current.infer(dict(x,winner=1))
        with self.assertRaises(ValueError):
            self.current.infer(dict(x,audit={}))

    def test_mask_and_seed(self):
        x = menu()
        x["mask"][1] = False
        lp,v,mask = p.forward(self.net,[x,menu(5)])
        self.assertEqual(lp.shape,(2,5))
        self.assertFalse(lp.exp()[~mask].any())
        self.assertTrue(torch.isfinite(v).all())
        self.assertEqual(*[p.choose(self.current,x,torch.Generator().manual_seed(191)) for _ in range(2)])
        self.assertTrue(rollout.world_batch.supports_v4(self.current._net))
        backend = rollout.Search(self.current._net,None,[],[])
        self.assertEqual(backend.k_det,6)

    def test_research(self):
        db = SimpleNamespace(cards={"synthetic":cards.Card("synthetic")})
        db.get = db.cards.get
        idx = p.sem.build_semantic_index(db)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"ENGINEERING_ONLY.pt"
            index_path = Path(folder)/"index.json"
            p.sem.save_semantic_index(idx,index_path)
            for mode in p.r190_model.MODES:
                semantic = idx if mode in ("B","C") else None
                cfg = dict(mode=mode,targets=[p.arena.DECISION_GROUP_NAMES[0]],
                           semantic=p.sem.get_semantic_metadata(idx) if semantic else None,
                           index_sha256=p.sha(index_path))
                net = p.construct(cfg,semantic)
                h = dict(version=p.r190_model.VERSION,parent=p.PARENT,width=192,input_schema=2,
                         source=p.SOURCE.name,config=cfg,fingerprint=p.digest(cfg),engineering_only=True,
                         pins=dict(index=cfg["index_sha256"]),card_vocab=self.net.card_vocab,
                         trainable=net.inventory())
                torch.save(dict(header=h,model=net.state_dict()),path)
                loaded,_,index = p.research(path,p.sha(path),index_path,engineering=True)
                snap = p.Snapshot.freeze(loaded,1,mode,index)
                self.assertAlmostEqual(sum(snap.infer(menu())[0]),1,places=5)
                with self.assertRaises(ValueError):
                    p.research(path,p.sha(path),index_path)
            h["version"] = "bad"
            torch.save(dict(header=h,model=net.state_dict()),path)
            with self.assertRaises(ValueError):
                p.research(path,p.sha(path),index_path,engineering=True)

    def test_search_and_kl(self):
        raw = torch.tensor([[1.,0.,5.]],requires_grad=True)
        lp = raw.log_softmax(-1)
        mask = torch.ones_like(lp,dtype=torch.bool)
        r = dict(target=1.,q=[1.,-1.,None],pick=0,source="v4",actor="a",behavior=None)
        loss,m = losses.joint(lp,torch.zeros(1),mask,[r],lp,dict(policy=1,rank=1))
        loss.backward()
        self.assertLess(abs(raw.grad[0,2]),1e-6)
        self.assertLess(raw.grad[0,0],0)
        self.assertEqual(m["kl"],0)
        kl,_ = losses.joint(lp,torch.zeros(1),mask,[r],(-raw).log_softmax(-1),dict(kl=1))
        self.assertGreater(kl,0)
        with self.assertRaises(ValueError):
            losses.joint(lp,torch.zeros(1),mask,[r],lp,dict(pg=1),on_policy="a")

    def test_gradients_checkpoint(self):
        for scope in (["actor"],["critic"],["actor","critic","backbone"]):
            net = deepcopy(self.net)
            settings = dict(rates={k:1e-4 for k in scope},unfreeze=["critic_encoder","query"])
            opt = losses.optimizer(net,**settings)
            before = {k:t.detach().clone() for k,t in net.named_parameters()}
            weights = dict(policy=float("actor" in scope),value=float("critic" in scope))
            row = dict(x=menu(),target=1.,q=[1.,-1.,None],pick=0)
            m = train.update(net,None,self.net,[row],opt,weights,self.current.version)
            counts["updates"] += 1
            changed = {k for k,t in net.named_parameters() if not torch.equal(before[k],t)}
            self.assertEqual(any(k.startswith("critic") for k in changed),"critic" in scope)
            self.assertEqual(any(not k.startswith("critic") for k in changed),"actor" in scope)
            self.assertTrue(all(v>0 for v in m["norms"].values()))
        metrics["joint"] = m
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"ENGINEERING_ONLY.pt"
            key = train.save(path,net,dict(mode=MODE),None,2,self.contract,opt,1,settings,engineering=True)
            restored,_,opt2 = train.restore(path,key,self.contract,None,engineering=True,resume=True)
            self.assertEqual(p.state_hash(net),p.state_hash(restored))
            self.assertEqual(len(opt.state),len(opt2.state))
            for sha,pins in [(key,{}),("bad",self.contract)]:
                with self.assertRaises(ValueError):
                    train.restore(path,sha,pins,None,engineering=True)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as root:
            def load(split="train"):
                return replay.Replay(root,self.pool,self.catalog,split,4,p.ENGINEERING)
            store = load()
            games = pair(self.specs[0],self.contract,self.catalog)
            store.add(games)
            store = load()
            self.assertEqual(store.sample(4,self.current,2,fresh=.5),store.sample(4,self.current,2,fresh=.5))
            self.assertEqual(len(store.sample(2,self.current,2,objective="pg")),2)
            with self.assertRaises(ValueError):
                store.sample(4,self.current,2,fresh=.5,max_age=0)
            with self.assertRaises(ValueError):
                store.add(games)
            for split in replay.SPLITS[1:]:
                with self.assertRaises(ValueError):
                    load(split).add(games)
            store.add(pair(self.specs[1],self.contract,self.catalog))
            self.assertEqual(len(store.entries),1)
            self.assertEqual(store.stats()[self.current.version]["games"],2)
            (store.root/store.entries[0]["file"]).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                load()

    def test_quarantine(self):
        with tempfile.TemporaryDirectory() as root:
            store = replay.Replay(root,self.pool,self.catalog,"train",100,p.ENGINEERING)
            for change in (dict(truncated=True),dict(ended=False),dict(pins={}),dict(terminal=None),
                           dict(errors=["rule exception"]),dict(errors=["zone residue"])):
                games = pair(self.specs[0],self.contract,self.catalog)
                games[1].update(change)
                with self.assertRaises(ValueError):
                    store.add(games)
            for field,bad in (("source","teacher"),("source","fallback"),("pick",42),
                              ("behavior",None),("observed",False),("target",3),("actor","unknown")):
                games = pair(self.specs[1],self.contract,self.catalog)
                r = games[1]["rows"][0]
                r[field] = bad
                r["receipt"] = replay.seal(r)
                with self.assertRaises(ValueError):
                    store.add(games)
            self.assertFalse(store.entries)

    def test_plan(self):
        cfg = json.loads(Path(__file__).with_name("r191_config.json").read_bytes())
        self.assertEqual(run(cfg,"plan")["pairs"],55)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(191)
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and torch.get_num_threads()==1
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Framework))
    assets = json.loads((OUT.parent/"r133/before.json").read_text("utf-8-sig"))
    bad = []
    for name,key in assets.items():
        with (OUT.parent/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=key:
                bad.append(name)
    passed = result.wasSuccessful() and len(assets)==85 and not bad
    metrics.update(passed=passed,tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                   counts=counts,seed=191,torch=torch.__version__,protected=len(assets)-len(bad),
                   mismatches=bad,usage=p.ENGINEERING,games=0,gpu=False)
    print(counts,passed)
    first = OUT/"initial"/"summary.json"
    if first.exists():
        old = json.loads(first.read_bytes())["counts"]
        metrics["cumulative"] = dict(counts+Counter(old))
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(metrics,f,indent=2)
    raise SystemExit(int(not passed))
