# 借鉴 AlphaDefect（arXiv:2611.31076）的详细实施计划

> 目标：把 AlphaDefect 中"实体 ID embedding + 引擎计算后果特征 + 分类型头 + PPO + 测试时搜索"逐项落到
> 本项目的真实文件上。每一步给出：改哪个文件/函数、怎么改、怎么测、验收标准。
> 路径以工作区 `D:\Weiss Schwarz CH-0.6` 为根。

参考论文要点与我们的短板对照：

| 论文要点 | 论文证据 | 我们的现状 | 优先级 |
|---|---|---|---|
| 卡/遗物/敌人的可学习 ID embedding | 去掉后**胜率 0** | `features.py` 用 32 维 hash，信息有损 | P0 |
| 引擎计算"后继后果"特征 | 去掉后低 8.3pp | 无；牌库浓度等只有状态级 | P0 |
| 按决策类型分打分/价值头 | 分离信用分配 | 单 Scorer 通吃，dict+context 双项 | P1 |
| PPO + 价值头 + 特权 critic | 主训练算法 | REINFORCE + EMA 基线，方差大 | P1 |
| 测试时搜索 top-k rollout | 再涨 4–6pp | 没有 | P2 |
| 13–67 亿决策/角色 | 规模 | ~1000 万决策（1.6 万局） | P2（先提速） |

---

## 阶段 0：基线与评测固化（0.5 天）

### 0.1 固化当前基线（不再重复跑，只读记录）
- 记录到 `trainer/BASELINE.md`：引擎启发式 52.3%；dict RL 32768 局 57.8%；context+联赛 16386 局 **85.0%**；真实游戏 `rl_ctx1.bc.pt` 44 局 27.3%；BC bcv10 val top-1 0.5596。
- 文件名与 ckpt：`bcv10.pt`、`rl_mp_v2.pt`、`rl_ctx1.pt`、`rl_ctx1.bc.pt`。

### 0.2 写统一评测脚本 `trainer/sim/eval_ckpt.py`
- 参数：`--ckpt <path>`、`--games N`、`--opponent heuristic|league:<path>`、`--temp 0.02`、`--workers 8`。
- 输出：胜率 + 95% Wilson CI + 平均决策数 + 平均局长；写到 `trainer/sim/EVALS.md` 追加一行。
- 验收：用 `rl_ctx1.pt` 跑 3000 局，结果落在 85.0% ± 2% 内（复现基线）。

### 0.3 加"决策类型分布"统计
- 在 `eval_ckpt.py` 里统计各类 `t` 的次数与占比（确认 level/clock/climax_play/attack_choice/end_discard/main_action/attack_mode 都被覆盖）。
- 验收：输出 7 类计数，`main_action`/`attack_mode` 占比 > 0（验证 §2 的扩展决策真的在用）。

---

## 阶段 1：卡 ID 可学习 embedding（P0，1–3 天）

### 1.1 建卡牌词表 `trainer/sim/vocab.py`（新文件）
- `build_vocab(cards_root) -> dict`：扫描 `CardDB` 全部 id（约 43k），生成 `{"ids": [...], "index": {id: i}, "version": 1}`；预留：
  - 0 = `<pad>`，1 = `<unknown>`，2 = `<placeholder>`（无卡面）。
- `save(path)` / `load(path)`；`index_of(card_id)`：规范化（大写、去尾部 S/f/R）→ 查表 → 缺失回退 `<unknown>`。
- 生成 `trainer/models/card_vocab.json`（预计 < 2 MB）。
- 验收：对 Emilia 50 张卡、ShionAqua、Mushoku 全部能查到 index；未知 id 返回 1。

### 1.2 卡 JSON 增加 `cid` 字段
- 改 `trainer/sim/encode.py` 的 `card_json()`：增加 `d["cid"] = vocab.index_of(card.id)`。
- 改 `trainer/sim/rules.py` 的 `_act_card()`：透传 `cid`（伪卡用 0/1）。
- 改 `trainer/plugin/RemoteAI.cs` 的 `CardJson()`：增加 `"cid"`——**但插件不知道 Python 词表**，所以只加 `"id"` 即可（Python 侧按 id 查表），插件可不动。
- 验收：引擎请求里每个 card dict 都有 `cid`；`bridge_server.py` 收到真实游戏请求时用 `vocab.index_of(card["id"])` 补 `cid`。

### 1.3 网络加 embedding `trainer/sim/rl.py`
- `Net.__init__(state_dim, card_dim, hidden=128, vocab_size=0, emb_dim=32)`：新增 `self.id_emb = nn.Embedding(vocab_size, emb_dim)`；`forward(s, c, cidx=None)`：`card_h = self.card_enc(c) + self.id_emb(cidx)`（cidx 为空/旧 ckpt 时跳过）。
- `load_net(path, card_dim=None)`：读 ckpt 里的 `vocab_size/emb_dim`；旧 ckpt（无 vocab）→ 不建 embedding（保持兼容）。
- 保存格式升级：`{"state_dict","state_dim","card_dim","vocab_size","emb_dim","vocab_index"?}`；`trainer/models` 里新模型带 `vocab` 引用（词表文件单独存，避免 ckpt 变大）。
- 验收：`load_net(rl_ctx1.pt)` 仍能加载（无 embedding）；新模型可加载。

### 1.4 采样路径 `rl.py CardPolicy.act`
- `encode.build()` 返回的 `cards` 列表同时返回 `cidx`（或由 `CardPolicy` 从 `req["cards"][i]["cid"]` 聚合）。
- `CardPolicy._tensors` 返回 `(s, c, cidx)`；`act`/`update`/`forward` 全链路透传。
- `update()` 批量 pad 时 `cidx` 也 pad 0。

### 1.5 BC 训练路径 `trainer/python/train_bc.py`
- `make_example()` 给每个候选卡补 `cid`（用 vocab）；`Scorer.forward` 接受 cidx；`train_bc` 保存 ckpt 时写 `vocab_size/emb_dim`。
- 注意：旧数据只有 `id`，需要 `vocab.index_of`，不重新采集数据也能训练。
- 验收：`python -X utf8 trainer/python/train_bc.py --data trainer/data/decisions_dual.jsonl --out trainer/models/bcv_emb.pt` 能跑通；val top-1 ≥ 0.5596（bcv10）为及格，>0.58 为通过。

### 1.6 真实游戏 policy 兼容 `trainer/python/policy.py`
- 加载 ckpt 时读 `vocab_size/emb_dim`；`_score` 计算 embedding；未知卡用 `<unknown>`。
- `_fit` 处理旧/新 card_dim。
- 验收：`-Mode model -Model bcv_emb.pt -Gate 0` 能正常对局 10 局不崩。

### 1.7 消融实验（论文里"没有 ID = 0 胜"的复现）
- 训练 3 组（各 16k 局、8 worker、同 seed）：A=hash（现状）、B=hash+embedding、C=仅 embedding。
- 记录 eval 曲线到 `trainer/sim/EVALS.md`。
- 验收：B 或 C 在同等局数下 > A 至少 2pp；若没有，查 vocab 覆盖/emb_dim/学习率。

### 1.8 风险
- 43k 词表 embedding 会稀疏（我们只用 ~100 张）→ 先只用卡组涉及的 id 建"小词表"，未知回退 `<unknown>`；也可用 `nn.Embedding` + 冻结行？不冻结，允许少样本学习。
- 与 BC 数据的 id 大小写/后缀不一致 → `index_of` 必须做规范化。

---

## 阶段 2：引擎计算的后继后果特征（P0，2 天）

### 2.1 定义特征（每候选卡 16 维，`trainer/python/features.py` 新增 `consequence_features(conseq)`）
- 字段（均由引擎/桥接计算）：
  1. `exp_dmg`：本次攻击预计造成伤害（直击 soul+1；正面 soul−facing 等级；side soul−level）。
  2. `p_cancel`：按当前牌库浓度 `c/n`，k 点伤害全被取消/部分取消概率（k=exp_dmg，`1-(1-c/n)^k`）。
  3. `exp_net_dmg`：`exp_dmg*(1-p_cancel)`。
  4. `post_stock`：支付费用后的费用区数量。
  5. `post_power`：打出后该卡攻击力（含静态加成）。
  6. `post_level`：打出后等级。
  7. `opp_clock`：对手当前时计/等级（是否逼近升级/败北）。
  8. `my_clock`、`my_level`：自己时计/等级（刷新风险）。
  9. `deck_after`：行动后牌库张数。
  10. `refresh_risk`：`deck_after < 3` 的指示。
  11. `can_reverse`：对手正面角色攻击力 vs 我方攻击力比较（-1/0/1）。
  12. `is_lethal`：此次攻击是否可能直接击倒对手（对手 level=3 且 clock 接近 7）。
  13. `side_allowed`：侧面攻击是否可行（等级>0）。
  14. `trigger_odds`：当前牌库触发图标（若可选）——用卡面 trigger 统计。
  15. `hand_after`：出牌后手牌数。
  16. `unused`：保留位。
- 归一化：除以 10/20 等常数，确保量纲 ~1。

### 2.2 引擎侧计算 `trainer/sim/rules.py`
- 新增 `def consequence(self, p, card=None, slot=None, mode=None) -> dict`：
  - 用 `self.attacking` 上下文、`p.opponent`、`card.power()`、`p.deck.size`、`p.dkclimax`（引擎里从 deck 统计）等计算上面 16 项。
- 在 `_act_card()` 里填 `d["conseq"] = self.consequence(...)`（伪卡用 0 向量）。
- 在 `main_phase`/`attack_phase` 的请求构建处调用（候选多时只算被选卡的即可——**先只对每张候选算，性能实测**；若太慢改成只对 top-1 算，用 0 占位）。
- 验收：引擎单局 192 决策、无异常；单局耗时增加 < 20%。

### 2.3 真实游戏桥接 `trainer/python/bridge_server.py`
- `_prepare_req(req)`：对 `req["cards"]` 每张卡，用 `req["me"]/op` 现算 `conseq` 的子集（exp_dmg/p_cancel/post_stock/post_power/opp_clock/refresh_risk），写入 `card["conseq"]`。
- 需要卡面属性（cat/soul/level）：从卡 id 查 `trainer/data/cards_rezero` 的卡库（或直接 `features` 里解析的卡表）。
- 验收：真实游戏 10 局不崩；决策日志里 `conseq` 非零。

### 2.4 特征接入 `features.py`
- `CARD_DIM += 16`；`card_features()` 末尾 append `consequence_features(card.get("conseq"))`。
- 旧数据（无 conseq）补 0 → 兼容。

### 2.5 消融
- 训练 A=无后果特征（现状 embedding 版）、B=有后果特征；同 16k 局。
- 验收：B 比 A 高 ≥ 2pp；论文是 +8.3pp，我们若只有 +1~2pp 也接受，但需记录。

### 2.6 风险
- 引擎的 `p_cancel` 依赖牌库浓度，但真实游戏对手牌库不可见 → 桥接里用 `op.dkclimax/op.dk`（我们日志已有），别用隐藏信息。
- 性能：候选卡每张算 16 维，8 worker 下可能掉 10–30% throughput，先测。

---

## 阶段 3：分决策类型的打分头/价值头（P1，2–3 天）

### 3.1 引擎打标
- `rules.py` 每类请求加 `"dtype"` 字段：`mulligan/level/clock/climax_play/attack_choice/attack_mode/main_action/end_discard/yesno/...`（现有 `t` 已区分，直接用 `t`）。
- 验收：`t` 覆盖 7 类，且与 `LEARN_TYPES` 一致。

### 3.2 网络改造 `rl.py`
- `Net` 增加 `type_emb = nn.Embedding(num_types, 8)`；`card_h = card_enc(c) + id_emb(cidx) + type_emb(tidx)`（tidx 由请求 `t` 映射）。
- 可选（更重要）：`score_heads = nn.ModuleDict({type: Linear(hidden,1)})`，每类一个打分头；共享 encoder。
- 验收：新 ckpt 可加载；`eval_ckpt.py` 正常；训练不崩。

### 3.3 价值头（为阶段 4 的 PPO 铺路）
- `value_head = MLP(hidden*2, hidden, 1)`（state+pooled cards）。
- `CardPolicy.act` 同时返回 `v`（不参与采样，只记录）。
- 验收：value 输出在 [-1,1] 附近（终局 ±1），与胜负相关系数 > 0.3（用 1000 局统计）。

### 3.4 消融
- A=单头（现状）、B=类型头；同 16k 局。
- 验收：B ≥ A（允许 ±1pp，主要看稳定性）；若掉点则回退。

---

## 阶段 4：PPO + GAE（P1，3–5 天）

### 4.1 轨迹结构
- `HTTP` 不需要；`CardPolicy.traj` 每条增加 `v`（价值）与 `dtype`。
- 终局奖励：`R=±1`（p1 视角）；GAE `gamma=1.0, lambda=0.95`；每局独立计算。

### 4.2 更新 `rl.update()` → `ppo_update()`
- 旧 logp 存在 traj；新 forward 得 new logp；`ratio=exp(new-old)`；`loss=-min(ratio*adv, clip(ratio,0.8,1.2)*adv)`；价值损失 `0.5*(v-R)^2`；熵奖励 `0.01`；总 loss 加 BC 蒸馏项（`-logp_teacher * w`，w 从 0.7 线性降到 0.1）。
- epoch=2–4，minibatch=256，Adam lr 3e-4。
- 验收：训练 16k 局不崩；loss 曲线正常（不 NaN）；eval ≥ 85%（至少不降）。

### 4.3 特权 critic（可选）
- 引擎侧生成 `"priv"` 字段（真实抽牌顺序、未来遭遇）只给 value 头；真实游戏不提供，部署时置零。
- 验收：eval 提升 ≥1pp 才保留；否则删掉。

### 4.4 对照
- 同 16k 局：REINFORCE（现状）vs PPO；记录两条 eval 曲线、训练耗时。
- 验收：PPO 在同局数下 ≥ REINFORCE +2pp，或达到同胜率少 30% 局数。

---

## 阶段 5：测试时搜索（P2，2–3 天）

### 5.1 引擎快照/克隆
- `state.py` 的 `GameState.clone()`：深拷贝 zones + 玩家 + RNG（`random.Random` 的 state）。
- 验收：clone 后各跑 100 步，结果可复现（同 seed 同结果）。

### 5.2 根搜索 `trainer/sim/search.py`
- 对关键决策（`attack_choice`/`attack_mode`/`main_action` 且候选 ≤ 8）：对每个候选 clone 状态，用当前策略 rollout 到局末（或 50 步截断），平均胜负价值；`argmax`。
- 预算：每决策 ≤ 32 次 rollout；rollout 用 temp=0.9 增加多样性。
- 验收：`eval_ckpt.py --search` 在 1000 局上 +3pp（论文 4–6pp）。

### 5.3 真实游戏不可用
- 真实游戏无快照接口 → 搜索只在引擎评估/离线分析中使用。

---

## 阶段 6：扩大规模（P2，持续）

### 6.1 提速
- 目标 8 worker ≥ 150 局/s（现状 50–90）。
- 手段：① 卡牌对象池/减少 `CardInst` 分配；② `features` 缓存已做，再 profile；③ 用 `multiprocessing.shared_memory` 共享卡库；④ 考虑 16 worker（内存允许时）。
- 验收：`bench_rl.py` 达 150 局/s。

### 6.2 长训练
- 10 万局一段：`--games 100000 --eval-every 5000`，产出 `rl_ctx2.pt`。
- 每 5k 局存联赛快照（已实现）。
- 验收：eval 曲线持续上升至 ≥90%（引擎内），或出现平台后分析。

---

## 阶段 7：真实游戏迁移（P1，按需）

### 7.1 导出与门控扫描
- `export_rl.py` → `*.bc.pt`；`eval_once.ps1 -Gate 0/0.2/0.4 -Minutes 12`。
- 验收：gate 0.2 下 ≥ 45.6%（V6 基线），gate 0.4 下 ≥ 50%。

### 7.2 DAgger 微调
- 用真实游戏收集（`-Mode model -Gate 0.3`，p1 引擎策略、p2 V6），`dagger_data.py` 合并进 BC，`train_bc.py` 微调（lr 1e-4，2 epoch）。
- 验收：真实游戏胜率 ≥ 52%（CI 与 50% 不重叠）。

### 7.3 部署检查
- `-Mode model -Model <ckpt>` 3 实例 20 局无崩溃、决策日志含新特征字段。

---

## 里程碑与依赖

| 里程碑 | 内容 | 预计 |
|---|---|---|
| M1 | 阶段 0 + 阶段 1（embedding）通过验收 | 3 天 |
| M2 | 阶段 2（后果特征）通过验收 | 5 天 |
| M3 | 阶段 3+4（分头 + PPO）通过验收 | 8 天 |
| M4 | 阶段 5（搜索）+ 6（提速） | 12 天 |
| M5 | 阶段 7（真实游戏 ≥52%） | 15 天 |

依赖：M2 依赖 M1 的 ckpt 格式；M3 依赖 M2 的特征；M5 依赖 M4 的模型。

## 每阶段的"完成定义"（DoD）
1. 代码提交/落盘，`python -X utf8 trainer/sim/test_engine.py` 全过；
2. `eval_ckpt.py` 3000 局有数字且写入 `EVALS.md`；
3. 消融对照有表（A/B 两行）；
4. 若没达到验收线，写一段"为什么没达到/下一步"到 `EVALS.md`。

## 不要做的事
- 不要先做 MCTS/自博弈搜索（论文也是先 PPO 再搜索）；
- 不要在真实游戏上扫超参（吞吐太低，先在引擎做）；
- 不要为了"看起来强"只调门控 gate（真实游戏 gate 会掩盖模型差异）；
- 不要删掉 hash 特征再换 embedding——先保留 hash 做 A/B，确认收益后再删。

---

## 附：源码级补充（基于 `hmty-CHEN/AlphaDefect-Public` 仓库，2026-12-08 学习）

详见 `trainer/NOTES_ALPHADEFECT_SOURCE.md`。以下是需要并入各阶段的**具体**增补：

### 阶段 0.4（新增）：数值与梯度卫生
- `trainer/sim/rl.py` 的 `update()` 前后加：
  - `torch.isfinite(grad).all()` 不成立 → 跳过该 batch（学名 non-finite guard，他们 v68,160 全参数 NaN）；
  - 保存前检查 `all(torch.isfinite(p).all() for p in net.parameters())`；
  - 我们已因 Gumbel NaN 白跑过 6000 局——这一步是必需的，不是可选的。

### 阶段 0.5（新增）：配对评测
- `eval_ckpt.py` 增加 `--seeds-file` 与 `--vs <ckpt>`：同一批种子跑两个 ckpt，输出**配对**胜率差与 Wald CI（他们的评测方法论：1000 seeds 才分辨 ~4pp；不要挑单次峰值）。

### 阶段 1a/1b 拆分
- 1a：`trainer/sim/vocab.py` 建 append-only 词表（`id → index`，容量 4096，未知→0/`<unk>`），**零初始化** embedding（从 bcv10 热启动时新层输出 0，行为不变）。
- 1b：`trainer/sim/card_prior.py` 建内容先验表：每张卡一行（费用/等级/攻击/魂/触发/颜色/类别/关键词/49 命令 0-1 签名/trait 数/combo 搭档数），经 `nn.Linear(prior_dim, d, bias=False)` 零初始化加到 embedding；`CardDB` 解析时顺手生成。旧 ckpt 打开 1b 输出逐位不变。
- 对应 `model.py:zero_new_vocab` 的 was_unk 细节：旧数据里 `<unk>` 的卡换新 ID 时，保留 `<unk>` 行而不是清零。

### 阶段 2 的候选后果特征清单（对齐他们 v19 的 per-candidate preview）
`consequence_features(card)` 至少 12 维：`exp_damage`、`p_cancel`（用双方当前浓度）、`post_stock`、`post_hand`、`post_battlefield`、`opp_clock_after`、`opp_level_after`、`refresh_risk`（dk≤阈值）、`kills_facing`、`soul_overflow`（soul − level）、`combo_hits_now`、`is_lethal`（攻击后对方时计 ≥7 或 dk 空）。这些引擎全能算，真实游戏桥接只要用公开字段。

### 阶段 3 分头的最小版
- `rl.Net` 共享 state 塔，打分头按 3 组分开：`card`（level/clock/discard/add_hand/climax）、`attack`（attack_choice/attack_mode）、`event`（mulligan/yesno/multi）；每组一个 2 层 MLP，输出维度 1。类型嵌入拼进打分输入。

### 阶段 4 的两条链（先做简化版）
- 引擎已有 `LEARN_TYPES`；PPO 前把轨迹按"链"分组：链 1 = 回合内（main/attack/climax/clock/level/discard），链 2 = 跨回合（mulligan/level/clock 的早期决策）。先按链 1 逐步 GAE + 链 2 semi-MDP（中间奖励折到下一个链 2 决策），两组 advantage 分别标准化。这是他们 +16.8pp 附近的方法学。

### 阶段 4.5：特权 critic（低成本）
- 价值头额外输入"真实牌库顺序 one-hot/位置编码"（引擎知道，真实游戏不知道）；策略输入排序后的牌库（保持与我们现在的信息边界一致）。训练时既有，评估/部署时价值头可置零该输入。

### 阶段 6 的吞吐目标
- 他们 8 actors × 42 engines = 336 并行；我们先把 `rl_mp.py` 稳定在 8 worker × 20 局/s ≈ 160 局/s，再谈扩大。
