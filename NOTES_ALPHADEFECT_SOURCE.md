# AlphaDefect 公开源码学习笔记

仓库：`https://github.com/hmty-CHEN/AlphaDefect-Public`（MIT，2026-11-21 公开，sha `51b6ccba…`）。
本地副本：`.tools\AlphaDefect-Public\AlphaDefect-Public-main\`（76.4 MB，3375 条目）。
论文：arXiv 2611.31076。本笔记只记录**能从源码里直接验证**、且对「Weiss Schwarz 无头引擎 + 策略学习」有迁移价值的东西；每条尽量给文件/行号。

---

## 0. 最值得抄的 10 件事（按性价比排序）

| # | 做法 | 在他们项目里的证据 | 我们对应改动 |
|---|---|---|---|
| 1 | 决策 = 一个模型序列 + 候选列表，候选打分 softmax | `docs/04`、`Observation.cs`、`protocol.py` | 已有（我们的 double-tower 打点积），可保留 |
| 2 | 每个实体一个**append-only 词表 ID**，换游戏版本零成本 | `model.py:30` `vocab_size=4096`、`zero_new_vocab` 834–847 | 新增 `trainer/sim/vocab.py`（计划阶段 1） |
| 3 | **内容先验表**（4096×1072 静态属性）经零初始化线性层加到 ID embedding | `docs/04 §2`、`catalog.py`、`python/sts2rl/content.py` | 用 `CardData.txt` 构建卡牌属性/效果签名表 |
| 4 | 每次扩展都用**零初始化手术**（新层权重 0，旧输出逐位不变） | `model.py` 里每个 `obs_vNN` 开关、`zero_new_vocab`、`zero_new_vocab` 的 `was_unk` 处理 | 在 bcv10 上加 ID embedding / 新特征时照做，可继续训练 |
| 5 | **特权价值头**：隐藏信息只喂 critic，策略看不到 | `docs/04 §4.5`、`ModelConfig.future_content` | 引擎里真实洗牌顺序只喂价值头（我们从工程上就能拿到） |
| 6 | **两条 advantage 链**：战斗逐步 GAE；局外决策沿"局外决策序列"做 semi-MDP 并分别标准化 | `docs/05 §2` | 我们的 `main_action`/`mulligan`/`level` 链与 `attack_cycle` 链分开算 |
| 7 | **分段提交 + 陈旧度 6 + 背压**：长回合也把每一步送进 learner | `docs/05 §3`（+16.8pp） | 引擎目前每局一次性送回，改成每 N 步提交 |
| 8 | 熵系数按决策类型分开（战斗 0.01 / 局外 0.05） | `docs/05 §1` | 我们的 attack/mulligan 等类型分别设 |
| 9 | **非有限梯度守卫** + 每次评估前 `torch.isfinite` 检查参数 | `docs/05 §4`、`train.py` | 我们已经有 NaN 事故（Gumbel bug），加一道防线 |
| 10 | 评测必须**大样本、固定种子、配对**；1000 seeds 才分辨 4pp | `docs/06`、`docs/13 §11` | 我们 40–136 局的 CI 有 ±10pp，不能靠它下结论 |

---

## 1. 仓库结构与阅读路径

```
data/        训练日志、能力测试报告(HTML)、评测历史、replay 审计
docs/        01–26 设计文档（04 观测/模型、05 训练/奖励/课程、13 经验教训最重要）
engine/      Sts2Headless（C# 无头宿主，含 Observation.cs 权威编码器）、Sts2SimServe
python/sts2env/  帧协议解析（protocol.py、env.py、sim_client.py）
python/sts2rl/   model.py(76KB) features.py(26KB) train.py(137KB) actor.py(108KB) curriculum.py(22KB) ...
game-v0.111.0/  旧版本系统（含 rollout search / PIMC）
rust-engine/    已撤回的 Rust 重写，但 rust-engine/docs/ 有逐字节 diff 报告——反面教材
tools/          future/（信息集树搜索）、solver/、winprob/、clone/、obs113/...
weights/        manifest + 校验和（权重是 release asset，不在仓库）
zh/             中文原始记录：观测格式.md、每角色决策日志、研究报告
```

读源码的顺序（我的建议）：`docs/04` → `model.py` 的 `ModelConfig`/`PolicyValueNet` → `features.py` 的 `collate_*` → `docs/05` → `train.py` 的 PPO/GAE → `docs/13` → `zh/观测格式.md`。

---

## 2. 观测与动作（`docs/04`、`engine/.../Observation.cs`、`python/sts2env/protocol.py`）

- **一个决策 = 一帧二进制**：header（格式 19 时 34 个 int32）+ 实体记录 + 候选列表。
- 实体记录 = **5 个 int（kind、vocab ID、zone、owner 记录号、aux ID）+ 20 个 float 特征**；20+ 种 kind（global/creature/power/card/relic/potion/orb/map node/event option/monster move/route summary/combat counters/encounter pool/…）。
- 候选 = 动作类型 + 最多两条记录引用（A/B：如"哪张牌"+"哪个敌人"）+ 候选 vocab ID + 12 个候选特征。
- **所有决策都是单选**；多选被拆成"选一个、重复、再确认"（这样 π = softmax over candidates，训练/推理统一）。
- 规模：战斗步占 ~86%，约 12 条核心记录 + 5 个 pooled 槽；局外 7–16 条；地图路由可到 60–80 条。
- **信息边界**：抽牌堆按 ID 排序（不暴露顺序）；怪物行动预览只给概率；隐藏信息（真实抽牌顺序、预抽遭遇、未来内容）**只出现在训练采集、只喂价值头**；搜索永远不读真实种子。每批都做"把特权输入清零后策略输出不变"的探针。

对我们：我们的 `req` 已经是"候选 + 状态"的列表，天然同构；差别在于他们的候选带**动作类型 + 双引用**，可以让我们把"攻击目标"这种二元动作建模成 (attacker, defender) 两个引用——比我们现在的扁平候选更紧凑。

---

## 3. 词表与内容先验（`model.py:29`、`catalog.py`、`content.py`）

- `ModelConfig.vocab_size = 4096`（实际用 2286），**append-only**；游戏更新后新 ID 追加到尾部，**新 ID 的 embedding 行清零**（`zero_new_vocab`，834–847）；旧版本里是 `<unk>` 的新 ID 改取 `<unk>` 行（否则老模型输出会变）。
- 内容先验：每个 ID 一行静态属性（费用/类型/稀有度/目标类型/关键词/数值变量/**效果签名**：覆盖哪些 hook、调用哪些命令、引用了哪些其他模型/牌），后来追加附魔表（27 种）与升级增量（92 列）。表大小 **4096 × 1072**，经**零初始化**线性层加到 ID embedding 上。
- 好处：新卡零样本可表示；平衡性改动（只改数值）模型立刻"看见"。
- `catalog.py` 的 `Catalog` 读 `engine/catalog/<version>/catalog.json`（entities 带 `signature`、`pool`、`rarity`），`vocab.txt` 是词表。`content.py` 构建先验矩阵。

**对我们的映射（可直接做）**：`CardData.txt` 已有 `Character:/Event:/Climax:`、`Cont/Auto/Act` 块、命令词、`Combo`/`Auto: OnSpecificClimaxPlay`、traits/color/level/cost/power/soul。可以建：

```python
# trainer/sim/card_prior.py
FEATURES = [
  "is_character","is_event","is_climax",
  "level","cost","power","soul","trigger",
  "color_r","color_g","color_b","color_y",
  "n_traits","n_keywords",
  "n_auto","n_cont","n_act",
  "has_draw","has_search","has_burn","has_mill","has_paycost","has_gainpower",
  "has_combo","has_change","has_encore","has_brainstorm","has_choice",
  "n_commands","n_targets","n_optional",
  "combo_partner_count", ...
]
prior[vocab_id] = normalize(features + effect_signature_bag)
```
效果签名可以用 49 个命令的 0/1 向量（我们已普查过）——正好 4096×~90 表，成本和收益都很低。

---

## 4. 网络结构（`model.py:PolicyValueNet`，`docs/04 §3`）

```
e(r) = id_emb + aux_emb + kind_emb + zone_emb + Linear(numeric)
     + 后续格式的零初始化映射 + content_prior(id, aux)
power 记录 → residual MLP → 加到 owner creature；move 预览 → MLP → 加到 monster
global += boss 嵌入 + 遭遇历史 + 出怪池
5 个 pooled 槽（抽/弃/消耗/牌库/遗物）：每条记录 residual MLP → mean → + 槽嵌入 + log(1+count)
核心记录 + 5 槽 → 6 层 Transformer（d=256、4 头、FFN1024、pre-LN、无位置编码）→ LayerNorm
ctx(r)；g = 有效记录均值 + 决策类型嵌入 + 模式嵌入
score(i) = MLP([ctx(A), ctx(B), 动作类型嵌入 + 候选 ID 嵌入 + 候选特征, g])  1024→512→1
π = softmax 本决策候选；V = MLP([g, 特权摘要]) 512→512→1
```

学生 e 共 19,407,368 参数（其中 10.5M 是 10 张 4096×256 嵌入表；编码器只有 4.74M）。**分离战斗/局外打分头与价值头**（回报尺度与时间跨度不同）。**零初始化手术**贯穿所有扩展；还有函数保持生长（4 层 FFN512 → 6 层 FFN1024，59 个真实状态上最大差异 3.8e-6）。

对我们：我们的双塔（state 99 维 + card 90 维）在 WS 这种"候选 ≤ 10 张、状态小"的场景够用；但**卡 ID embedding + 内容先验**是论文里消融最狠的一项（去掉 ID → 0% 胜率），必须做。分类型头可以做小：一个共享 state 塔 + 每个决策类型一个 card 打点头（或一个 type embedding 拼进打分 MLP）。

---

## 5. 训练算法（`docs/05`、`train.py`）

- PPO clipped（ε=0.2），2 epochs，`target_kl=0.02`（近似 KL 超 1.5× 则早停，实际很少触发，KL≈0.002–0.006）。
- GAE：γ=1、λ=0.95；**两条链**：战斗逐步；局外沿"局外决策序列"（中间战斗的奖励折到前一个局外决策），两组 advantage 分别标准化。
- 熵：战斗 0.01、局外 0.05（局外早期熵≈0.16，近确定性，需要更大系数）。
- 优化器：Adam(eps 1e-5, fused) + bf16 autocast + TF32；梯度裁剪 2.0；**非有限梯度整批跳过**；参数里出现 NaN 不保存。
- EMA 0.999（后来发现与 raw 无差别，评估改回 raw）。
- LR：3e-4 → 1.5e-4 → 2.25e-4 → **1.1e-4**；每版 **131,072 steps**，minibatch 2,048 × 累积 16；"卡住就 LR 减半、batch 加倍"（Beukman 2026）。
- **分段提交**：actor 每攒够 64 步就切一段送回（在下一个地图决策前切），截断处用下一段第一个 value bootstrap；Act-1 入训率 34%→77%，配对 +16.8±3.1pp。
- **陈旧度**：步级限制 6 个版本（原来 3），ratio clip。
- **背压**：队列容量 0.75 batch，满则 actor 阻塞；入训率 92.7%→100%。

对我们：我们现在的 REINFORCE 无 value 基线（EMA baseline）、无 GAE、无 ratio/clip。计划阶段 4 的 PPO 要照这个来；但**先做阶段 1–3**（质量比算法更缺）。

---

## 6. 奖励与课程（`docs/05 §7–8`）

- 原则：目标是通关；塑形只是冷启动贷款，逐项删除。
- 最终奖励：通关 +2；击败最后一个 Act-3 boss 再 +2；层 +0.02、Act1/2/3 boss +0.5/+0.5/+1.5（DR #271 后 ramp 到 0，通关时一次性返还）；浪费药水 −0.1；战斗练习赢 +1 / 输 −1（boss 输按打掉的血给 0.5 折扣）。
- 删掉的塑形：升级/遗物/药水/HP/稀有卡/牌组大小/胜率势能/牌组价值势能——理由：手工塑形改变最优策略；校准实验（扰动一个资源回放）显示高估 2–6×；学习出来的塑形（牌组评分头）一千版内把训练带偏。
- 课程：整局比例 0.75；真实快照（在地图决策处存玩家状态，战斗练习用它）；boss 练习 0.06:0.27:0.67；Act-3 连战；可学性加权 [p̂(1−p̂)]³；求解器过滤（已停）。

对我们：我们的奖励 v2 有 22 个键，属于"塑形很多"的形态——**至少要能一键关掉塑形做对照**（现在 win 主导，shaping clip 0.9，尚可）。WS 没有"楼层/boss"结构，通关即胜，最终奖励保持 ±1 即可；塑形应限于**浓度/取消**这类有规则含义的量。

---

## 7. 评测方法论（`docs/06`、`docs/13 §11–12`）

- 只信**大样本、固定种子、配对**比较；1000 seeds 才能分辨 ~4pp；平台期后的真实差异是 1–2pp。
- 不要从一次评估里挑最佳快照（评估峰值有 3–6pp 运气）；不要看到 p=0.034 就停（后来 p=0.55）。
- 训练/评估种子严格分离；评估只用空闲资源。
- 复现：`paper/scripts/paper_stats.py` 算 Wilson/配对 Wald/精确 McNemar。

对我们的现状：我们 44 局迁移评估的 CI 是 16–42%，只能说明"没到 45%"，不能说明具体差多少；对照实验应固定种子、配对跑（同一批种子下两配置各跑一遍）。

---

## 8. 工程与性能（`docs/03`、`model.py` packed attention）

- C# 无头宿主 + 原地状态克隆（in-place cloning）；Python 端 `sts2env` 通过 socket 拉帧；8 actors × 42 engines。
- `packed_meta()`（model.py:114）在组批线程用 numpy 算好注意力偏移，避免前向里 `nonzero()`/求最长序列导致主机等显卡。
- 观测格式从 1 迭代到 29，每个版本由 replay 审计/独立评审发现缺口驱动；**每个版本都有版本号和开关**，旧 checkpoint 照常读新帧（新列补 0）。

对我们：引擎 `trainer/sim/` 已有 seed、可克隆（纯 Python 状态，`copy.deepcopy(GameState)` 即可）；多进程 `rl_mp.py` 已经在做"actor 常驻 + 父进程批量更新"；可以按他们的思路加 `meta` 打包与 `torch.compile`（谨慎）。

---

## 9. 最重要的教训：**保真度压倒速度**（`docs/13 §1`）

> "The Rust rewrite was 30–50× faster and agreed on 98–99% of random combat steps, yet diverged almost immediately on real Act-3 boss states — exactly where it was needed."

这正是我们刚踩的坑：引擎内 RL 85% → 真实游戏 27.3%。原因不是算法，是**引擎对真实规则的保真度**（效果近似、时序差异、随机源不同）。所以：

1. 回放校验（计划阶段 0.2）不是"锦上添花"，是**准入条件**；
2. 在保真度 <99% 之前，不要指望"加大训练量"能迁移；
3. 他们用真实游戏做最终评测（866 局直播 vs 期望 642.5），我们用真实游戏做最终评测（我们已经有这个能力，这是相对优势）。

---

## 10. 对我们计划的修订（按优先级）

1. **阶段 0 再加一项**：`eval_ckpt.py` 支持 `--seeds-file` 与配对比较（同一批种子跑两个 ckpt），输出配对 Wald CI。成本 0.5 天。
2. **阶段 1 拆成 1a/1b**：1a 卡 ID 词表 + embedding（零初始化，从 bcv10 热启动）；1b 内容先验表（费用/类型/关键词/49 命令签名），零初始化线性层。先做 1a，1b 可以同批做，因为表很小。
3. **阶段 2 增加"候选级后果特征"清单**（引擎可算）：打出后费用/手牌/场面变化、攻击后对方时计/取消概率变化、被反击概率、下回合可攻击角色数——参考他们 v19 的"per-candidate survival preview"。
4. **阶段 3 分类型头**：至少把"攻击选择/攻击方式"和"出牌/时钟/抽弃"分成两组打分头，共享 state 塔。
5. **阶段 4 PPO 前先补两条链**：把 `main_action` 链与 `attack/level/clock` 链分开算 GAE；先做单链 PPO 也可以，但要留开关。
6. **阶段 4.5 特权 critic**：价值头输入真实牌库顺序（引擎知道），策略输入排序后的牌库——这是他们信息边界的直接移植，成本低。
7. **阶段 0.4 非有限守卫**：`rl_mp.py` 更新前后检查 `torch.isfinite(param).all()`，不满足则跳过该 batch 并记录（我们已经被 NaN 坑过一次）。

## 11. 不要照抄的部分

- 他们的"战斗/局外"两分法：WS 的一局是"回合循环"，没有 node/room 概念；对应物是"每回合决策链"而不是"战斗/非战斗"。
- 课程里的"真实快照"：WS 没有地图/存档点，替代方案是"固定开局牌序 + 固定卡组"的种子集。
- 他们的 1.3–6.7B 决策规模：我们目前 ~10M，差 2 个数量级；先保真+embedding，再谈规模。
- 他们的搜索（信息集树 + PIMC）：依赖"可克隆 + 可前向模拟"的引擎，而我们引擎的保真度还不够，先不做。
- 他们的 HL-Gauss 价值头/辅助头：在论文里"没有可测的胜率收益"，不要先做。

---

## 12. 一句话总结

AlphaDefect 的核心不是 PPO 调参，而是：**用真实规则的无头引擎保证保真度 + append-only 实体词表 + 内容先验 + 零初始化手术 + 大样本配对评测**。我们的引擎已经有 76 条命令、10 局/秒，缺的正是这几件事；先做回放校验与卡 ID embedding，再谈 PPO 与搜索。
