# WS-AI R45 独立技术审查报告

- **审查日期**：2026-12-15
- **审查方式**：严格只读独立审查与对抗复验（0 次源码/配置修改、0 次 Git 提交/推送、0 次 BC/PPO/Adam 更新、0 次新增自然对局、历史模型与数据零改动）
- **审查对象**：分支 `feat/bc-cold-start-r45`（基线 `a7d1a517918036c294bb43dd60e9f1fe29dbd281`）、实验目录 `D:\temp\ws-d11-native-9bfda18\r45\`、审计包 `R45-audit.zip`、报告 `reports/native-parity-issue30/round45.md`
- **总体裁决**：**PARTIAL（BC 冷启动核心结论 PASS；但存在 3 项进入 PPO 参数更新前必须解决的 P1 前置风险——未覆盖动作类别压制、共享编码器漂移导致 Critic 未校准、以及 `RLTransition` 缺 `candidates`/`card_ids`）**

---

## 一、Git 与审计包完整性核验 — **PASS**

| 核验项 | 独立实测结果 | 判定 |
|---|---|---|
| 当前分支与基线 | `feat/bc-cold-start-r45`，HEAD = `a7d1a517918036c294bb43dd60e9f1fe29dbd281`；远程 `origin/feat/arena-hierarchical-policy` = `a7d1a517918036c294bb43dd60e9f1fe29dbd281`（完全一致） | **PASS** |
| 工作区新增/修改 | 仅 4 个未跟踪 R45 文件（`bc_pipeline.py`、`test_bc_pipeline.py`、`tools/r45_bc_experiment.py`、`reports/native-parity-issue30/round45.md`），0 个意外修改；`stash@{0}` 保留；`main` 未动 | **PASS** |
| 历史模型保护 | `r19-test-v2.pt` SHA256 = `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`（零变动）；`r44_init_frozen.pt` SHA256 = `2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3`（零变动） | **PASS** |
| `R45-audit.zip` 完整性 | 文件大小 = `2,315,338 bytes`、SHA256 = `af43be3e78304c7c061cd6baf1e812607da7582541880c5fe0bdc3a97b0ec07a`（与报告逐字符一致）、`testzip() = None`（23 个文件全部完好，含计划、日志、验证与 16 局自然对局 JSON） | **PASS** |

---

## 二、实际审查范围及文件清单

实际读取并独立复验的文件：
- 代码：`trainer/sim/bc_pipeline.py`、`trainer/sim/test_bc_pipeline.py`、`tools/r45_bc_experiment.py`、`trainer/sim/arena.py`、`trainer/sim/rules.py`、`trainer/sim/training_gate.py`、`trainer/sim/rl_contract.py`、`trainer/sim/players.py`
- 报告与计划：`reports/native-parity-issue30/round45.md`、`r45_bc_plan.json`、`pilot_summary.json`、`dataset/dataset_summary.json`、`training_summary.json`、`training_steps.json`、`natural_eval/natural_eval_summary.json`
- 模型与数据：`r19-test-v2.pt`、`r44_init_frozen.pt`、`r45_bc_best.pt`、`r45_bc_final.pt`、`dataset/train_demos.json`（6,667 条）、`dataset/val_demos.json`（1,757 条）、`natural_eval/{r44_init,r45_bc_best}/*.json`（16 局）

---

## 三、80 局教师数据独立复核 — **PASS（附 2 项须披露说明）**

独立读取 `train_demos.json` 与 `val_demos.json` 全量复算：
- **数量与哈希**：训练集 64 局 / **6,667 条**（SHA256 与 `r45_bc_plan.json` 完全一致），验证集 16 局 / **1,757 条**（SHA256 完全一致）；对局重叠 = `0`、种子重叠 = `0`；唯一 `(episode_id, raw_seq)` = `8,424 / 8,424`（无重复计入）；非法动作 = `0`；单候选强制决策 = `0`（已全部过滤）。
- **必须披露的细节 1（试采集种子复用）**：8 局试采集种子（`450001–450008`）被作为 80 局正式采集的前 8 局纳入**训练集**（`pilot_seeds_in_train = 8`, `pilot_seeds_in_val = 0`），无重复计入、无泄漏至验证集，但应在报告中明确说明而非模糊处理。
- **必须披露的细节 2（BC 示范准入 ≠ 完整 RL 轨迹准入）**：`demonstration_rows` 不含模型采样 `behavior_log_prob` 与 `value`，仅适用于监督 BC，绝不可冒充 RL `actor_rows`。

### 六类决策独立分布统计（全量 80 局 = 8,424 条）

| 决策类型 | 训练条数 | 验证条数 | 唯一状态数 | 平均候选数 | 多候选(>2)占比 | 教师选索引 0 占比 | 席位分布 | 选中类别分布 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `main_action` | 2,211 | 584 | 2,795 | 23.71 | 100.0% | **10.7%** | `{1:1384, 2:1411}` | `play_char:1871`, `pass:924` |
| `attack_choice` | 1,706 | 453 | 2,159 | 2.95 | 64.2% | **100.0%** | `{1:1080, 2:1079}` | `attack_select:2159` |
| `attack_mode` | 1,205 | 313 | 1,518 | 2.00 | 0.0% | 69.8% | `{1:763, 2:755}` | `attack_front:1060`, `attack_side:458` |
| `clock` | 730 | 191 | 921 | 6.13 | 99.2% | **16.9%** | `{1:461, 2:460}` | `clock_card:921` |
| `climax_play` | 458 | 126 | 584 | 2.69 | 47.3% | **100.0%** | `{1:301, 2:283}` | `climax_card:584` |
| `level` | 357 | 90 | 447 | 7.00 | 100.0% | **24.8%** | `{1:220, 2:227}` | `level_select:447` |

---

## 四、420 次参数更新与共享编码器 Critic 漂移核验 — **PASS（捕获重要 Critic 漂移证据）**

- **计划一致性**：`training_steps.json` 共记录 **420 步**（4 epochs × 105 batches），与 `r45_bc_plan.json` 严格一致；`nonfinite = 0`，最大梯度范数 `1.1939`；`r45_bc_best.pt`（epoch 4）与 `r45_bc_final.pt` 权重指纹完全一致；验证集未参与任何梯度计算。
- **模块参数变化**：`action_encoder` (+7.030)、`state_encoder` (+6.038)、`category_head` (+2.750)、`card_embedding` (+2.472)、`action_bias` (+2.025) 实际接受梯度；`critic` 全部 4 个权重张量 L2 变化严格为 **`[0.0, 0.0, 0.0, 0.0]`**。
- **关键独立发现（Critic 输出漂移）**：尽管 `critic` 权重未变，但由于共享 `state_encoder` 发生大幅更新（L2 变化 6.038），在 1,757 条验证集状态上实测 Critic 输出已显著漂移：
  - `mean |V_best - V_init| = 0.0754`，`max |V_best - V_init| = 0.1898`；
  - 输出均值由 `-0.0342` 漂移至 `+0.0340`（`std = 0.0542`，几乎退化为近零常数）；
  - 与真实终局胜负（`+1/-1`）的相关系数由 `0.4912` 降至 **`0.2530`**，MSE 恶化为 **`0.9762`**（接近零基线 `1.0000`）。
  - **结论**：`r45_bc_best.pt` 的 Critic **绝对不具备直接做 GAE 自举的校准精度**，R46 必须先执行 Critic Warm-up 或首轮采用 Monte-Carlo 回报预热 Critic。

---

## 五、验证集学习收益独立复算与六类分项指标 — **PASS**

独立重载 `r44_init_frozen.pt` 与 `r45_bc_best.pt` 在 1,757 条留出验证集上无梯度复算（与报告数值逐位吻合）：
- **基线对照**：均匀合法候选基线 `NLL = 1.7626`，期望 `Top-1 = 25.76%`。
- **整体 Micro**：`NLL 1.8097 → 0.4247`，`Top-1 25.10% → 84.86%`，`CatAcc 38.82% → 94.93%`。
- **六类 Macro Average**：`NLL 1.6802 → 0.5038`，`Top-1 23.70% → 80.44%`，`CatAcc 54.36% → 95.58%`。
- **按对局聚类收益（16 局独立验证对局）**：16/16 局 NLL 全部显著下降，单局 NLL 降幅 `min = 1.2976`、`median = 1.3769`、`mean = 1.3876`、`max = 1.5282`。

| 决策类型 | NLL (R44→R45) | Top-1 (R44→R45) | CatAcc (R44→R45) | 多数类 Cat 基线 | 平衡类别召回率 | 独立技术点评 |
|---|---:|---:|---:|---:|---:|---|
| `main_action` | 2.7853 → **0.5400** | 32.4% → **84.6%** | 15.4% → **97.8%** | 66.6% | **97.6%** | 23.71 候选下真正学到出牌与及时结束 |
| `attack_mode` | 0.7152 → **0.5133** | 32.9% → **75.7%** | 32.9% → **75.7%** | 70.0% | **62.3%** | 学到正面/侧面战力差区分，但侧面召回偏低 |
| `clock` | 2.3012 → **0.7065** | 0.5% → **76.4%** | 30.4% → **100.0%** | 100.0% | 100.0% | 6.13 候选下真正学到选低战力非高潮卡 |
| `level` | 1.9608 → **0.8085** | 6.7% → **63.3%** | 100.0% → **100.0%** | 100.0% | 100.0% | 7.00 候选下学到选低战力卡升级 |
| `climax_play` | 1.0308 → **0.4387** | 53.2% → **82.5%** | 100.0% → **100.0%** | 100.0% | 100.0% | 教师 100% 选索引 0，易被顺序偏置推高 |
| `attack_choice` | 1.2878 → **0.0157** | 16.6% → **100.0%** | 47.5% → **100.0%** | 100.0% | 100.0% | **教师 100% 选索引 0**，100% 仅为顺序模仿，不代表攻序理解 |

---

## 六、P0 动作类别压制根因与探索恢复方案比较 — **PARTIAL（P1 级 R46 前置风险）**

### 1. 根因定性（动作类别压制，而非灾难性遗忘）
- R44 初始随机模型从未具备 `move`/`play_event`/`use_act` 竞技能力，因此该现象应准确定义为**未示范动作类别压制（Action-Category Suppression）**。
- 根因三重叠加：① `HeuristicDriver` 对 `main_move`、`main_play_event`、`main_use_act`、`attack_stop`、`clock_skip`、`climax_skip` 的示范数为 **0**；② `category_head` 交叉熵竞争将未示范类别 logit 大幅拉负（`KL_from_R44 = 1.05–1.24`）；③ `ent_coef = 0.05` 在类别层约束过弱。
- **非掩码错误/非数值下溢证实**：全量验证集上 8 个类别的 `exact0` 计数均为 **0**（最小概率 `1.34e-5`–`6.42e-4`），全部保持合法且正概率。

### 2. 条件类别概率分布统计（仅在存在合法候选时）

| 类别 | 合法出现次数 | R44 均值 | R45 均值 | 中位数 | 最小值 | P5 | P25 | P75 | P95 | 条件类别熵 | KL(R45‖R44) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `main_move` | 532 | 0.3366 | **0.00222** | 0.00024 | `1.34e-5` | 0.00003 | 0.00010 | 0.00059 | 0.01068 | 0.209 | 1.052 |
| `main_play_event` | 127 | 0.2327 | **0.00208** | 0.00060 | `4.11e-5` | 0.00011 | 0.00024 | 0.00092 | 0.00962 | 0.281 | 1.236 |
| `main_use_act` | 228 | 0.2368 | **0.00140** | 0.00036 | `1.88e-5` | 0.00004 | 0.00016 | 0.00078 | 0.00621 | 0.282 | 1.107 |
| `attack_stop` | 453 | 0.5037 | **0.00084** | 0.00071 | `3.76e-4` | 0.00044 | 0.00056 | 0.00092 | 0.00176 | 0.007 | 0.695 |
| `clock_skip` | 191 | 0.5140 | **0.00095** | 0.00069 | `3.62e-4` | 0.00042 | 0.00052 | 0.00090 | 0.00334 | 0.007 | 0.717 |
| `climax_skip` | 126 | 0.4530 | **0.00127** | 0.00111 | `6.42e-4` | 0.00071 | 0.00090 | 0.00140 | 0.00268 | 0.010 | 0.595 |

### 3. 五种探索恢复方案离线定量对照与推荐

| 方案 | Val NLL | Val Top-1 | Val CatAcc | `move` (均值/最小) | `play_event` (均值/最小) | `use_act` (均值/最小) | 综合评价 |
|---|---:|---:|---:|---|---|---|---|
| 基线 R45 BC（原始） | 0.4247 | 0.8486 | 0.9493 | `0.0022 / 1e-5` | `0.0021 / 4e-5` | `0.0014 / 2e-5` | 未覆盖动作几乎无法被采到 |
| 方案 A：类别温度 `T=2.0` | 0.4794 | 0.8435 | 0.9493 | `0.0231 / 0.0036` | `0.0251 / 0.0063` | `0.0218 / 0.0042` | 极端负 logit 处下限仍偏低，且微损 Top-1 |
| **方案 B：合法类别混合 `eps=0.10`（推荐）** | **0.4701** | **0.8486** | **0.9493** | **`0.0328 / 0.0200`** | **`0.0261 / 0.0201`** | **`0.0272 / 0.0200`** | **零 Top-1/CatAcc 损失、严格数学下界 $\ge \epsilon/C_{\text{legal}}$、`move` 约 3.3% 无循环风险** |
| 方案 C：分层熵约束 | — | — | — | — | — | — | 仅作优化目标，无法在采样首轮立刻拉起 `0.0014` 概率 |
| 方案 D：R44/R45 混合 `a=0.10` | 0.4706 | 0.8492 | 0.9499 | `0.0357 / 0.0206` | `0.0251 / 0.0178` | `0.0249 / 0.0166` | 需永久绑定旧随机网络权重，运维复杂度高于方案 B |
| 方案 E：纯 PPO 熵奖励 | — | — | — | — | — | — | 概率低至 `0.0014` 时 64 局批内几乎零采样，熵梯度难以启动 |

**最终推荐：方案 B（作为可微目标策略内置层的合法类别均匀混合，初始 $\epsilon = 0.10$）**
- **数学定义**：$\pi_{\text{mix}}(c \mid s; \theta, \epsilon) = (1 - \epsilon)\,\pi_\theta(c \mid s) + \epsilon\, U_{\text{legal}}(c \mid s)$，其中 $U_{\text{legal}}(c \mid s) = \mathbb{1}[c \in \mathcal{C}_{\text{legal}}(s)] / |\mathcal{C}_{\text{legal}}(s)|$；最终动作对数概率为 $\log \pi_{\text{mix}}(a \mid s) = \log \pi_{\text{mix}}(c(a) \mid s) + \log \pi_\theta(a \mid c(a), s)$。
- **PPO Ratio 严格一致**：`behavior_log_prob`（采集时）与 PPO 更新时的 `new_log_prob` **均使用同一 $\epsilon$ 的 $\log \pi_{\text{mix}}(a \mid s)$**，不存在用混合分布采样却记未混合 `log_prob` 的 off-policy 偏差。
- **衰减与退出条件**：每完成 2 轮有效 PPO 更新线性衰减 $\epsilon$（如 `0.10 → 0.05 → 0.02 → 0.0`），当 `main_move`/`main_play_event`/`main_use_act` 在无混合 $\pi_\theta$ 下的自然均值概率稳定高于 `0.02` 或策略进入稳定收敛期时退出。

---

## 七、自然对局评价复核（`459001–459008`） — **PASS（附边界提醒）**

独立解析全部 16 份原始自然对局 JSON：
- **配置与隔离**：8 种子与训练/验证集完全零重叠，两模型配置 100% 一致，冻结权重未变，全部 16 局 0 截断、100% 自然终局。
- **对局缩短的真实原因**：Self-play 平均回合从 `40.50 → 10.75` **确实来自有效攻击与出牌**——每回合学习席攻击次数暴增 **4.6 倍**（`0.25/turn`、`50.0%` 接受率 $\to$ **`1.15/turn`、`100.0%` 接受率**），正面攻击从 `10 → 50`，主阶段 `pass` 时遗留未打出 `play_char` 的比例从 `88.6%` 降至 `31.7%`。
- **诚实局限**：R45 在 8 局中仅执行 `0` 次 `play_event`、`0` 次 `use_act`、`1` 次 `move`（在 41 次 `pass` 中放弃了 22 次合法 `use_act` 与 10 次合法 `play_event`），且 `1/4` 胜启发式样本量过小，**不可宣称统计显著胜率提升**。

---

## 八、PPO 数据契约缺口（F2）与 R46 最小实施方案

### 1. F2 缺口核实（P1，阻塞实际 PPO 更新）
- `rl_contract.py:RLTransition` 缺少 `candidates`、`card_ids`（及 `candidate_identity`），脱离原始 JSON 后无法独立重算 PPO 更新中的 `new_log_probs`。R46 管道开发阶段必须补齐，并建立独立的 `recompute_ppo_log_prob` 单元测试（误差 $\le 10^{-5}$）。

### 2. R46 首次受控 PPO 实验最小预算建议（待独立授权后方可启动更新）
- **初始模型**：`r45_bc_best.pt`（冻结副本作为基准）
- **Critic 处理（强制）**：首轮 PPO 更新前先冻结 Actor（仅更新 `critic` 线性层，或 `lr_critic=1e-3` 跑 5–10 epochs）用首轮采集的完整终局回报拟合 Critic，直至 Critic 验证 MSE 显著低于 `0.90` 后再解锁 Actor 更新
- **探索机制**：方案 B 合法类别混合 $\epsilon = 0.10$（内置于可微目标策略，与 `behavior_log_prob` 严格同定义）
- **冻结对手**：70% `HeuristicDriver` + 30% `r45_bc_best.pt` 冻结快照（与最终冻结原版 V6 验收对手完全解耦）
- **采集规模**：最低准入门槛 **64 局完整可信对局**（最大尝试 80 局，拒绝任何截断局；注明 64 局仅是工程门槛而非胜率统计显著性充分条件）
- **PPO 超参数**：`ppo_epochs = 3`、`batch_size = 64`、`lr = 3e-4`、`clip_eps = 0.2`、`gamma = 0.99`、`gae_lambda = 0.95`、`vf_coef = 0.5`、`ent_coef = 0.01`、`target_kl = 0.03`（超限早停）、`max_grad_norm = 0.5`、单轮最大 Adam 更新上限 ≤ 300 步
- **独立评价与回滚**：固定 ≥ 32 局独立留出种子（对 `HeuristicDriver` 与 `r45_bc_best.pt` 对比）；若 60 步截断率 > 2%、KL 发散、或对启发式胜率/合法性退化，立即回滚至 `r45_bc_best.pt`。

---

## 九、独立回归测试结果 — **PASS**

| 测试套件 | 执行结果 | 失败/跳过 |
|---|---|---|
| 正式规则测试 `trainer/sim/test_engine.py` | **95 / 95 PASS** | 0 / 0 |
| 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`） | **256 / 256 PASS** | 0 / 0 |
| Layered-v2 门禁验证 `tools/verify_round42.py` | **12 / 12 PASS** | 0 / 0 |

---

## 十、全部发现及严重程度汇总

| 编号 | 严重程度 | 位置 | 问题描述 |
|---|---|---|---|
| R45-F1 | **P1** | `r45_bc_best.pt` (`category_head`) | 未覆盖动作类别被压制至 `0.0014–0.0022`，进入 PPO 更新前必须引入方案 B 合法类别混合探索 |
| R45-F2 | **P1** | `r45_bc_best.pt` (`critic` + `state_encoder`) | 共享编码器更新导致 Critic 输出漂移且相关性降至 `0.2530`（MSE `0.9762`），PPO 更新前必须做 Critic Warm-up |
| R45-F3 | **P1** | `trainer/sim/rl_contract.py` | `RLTransition` 缺 `candidates`/`card_ids`（遗留 F2），阻塞独立 PPO 多 epoch 重算 `new_log_probs` |
| R45-F4 | **P2** | `tools/r45_bc_experiment.py` | 8 局试采集种子（`450001–450008`）复用于正式训练集前 8 局（未重复、未入验证集，但应在报告显式披露） |
| R45-F5 | **P2** | `reports/native-parity-issue30/round45.md` | `attack_choice` 100% Top-1 主要源于教师 100% 选索引 0，报告中应避免将其与真实战力判断混为一谈 |

---

## 十一、九项最终必答问题明确结论

1. **R45 BC 是否真正取得可信监督学习收益？** **是（PASS）**。16/16 独立验证对局 NLL 全部显著下降（`1.8097 → 0.4247`），`main_action`/`clock`/`level`/`attack_mode` 均显著超过多数类与均匀基线，自然对局每回合有效攻击提升 4.6 倍。
2. **R45 模型是否值得保留？** **是**。`r45_bc_best.pt` 隔离保存、可重载复算、历史模型零污染，应保留作为 R46 PPO 的冷启动起点。
3. **是否出现已学习能力遗忘，还是主要出现未覆盖动作类别压制？** **主要为未覆盖动作类别压制**（R44 随机初始化从未学过这些能力），而非灾难性遗忘；但实测效果上同样会导致 PPO 探索停滞，必须显式恢复。
4. **探索恢复应该采用哪一种方案？** **方案 B：内置于可微目标策略的合法类别均匀混合** $\pi_{\text{mix}}(c|s)=(1-\epsilon)\pi_\theta(c|s)+\epsilon U_{\text{legal}}(c|s)$（初始 $\epsilon=0.10$，随 PPO 迭代线性衰减），兼顾零 Top-1 损失、严格探索下界（$\ge 0.02$）与 PPO ratio 精确一致。
5. **Critic 是否需要单独处理？** **必须单独处理**。因共享 `state_encoder` 更新导致 Critic 输出漂移（与胜负相关性仅 `0.2530`、MSE `0.9762`），R46 PPO 启动 Actor 更新前必须先执行 Critic Warm-up。
6. **R45 是否可以封板？** **可以封板**。`feat/bc-cold-start-r45` 代码干净、全量回归 95 + 256 + 12 全部通过、`R45-audit.zip` 完好，封板提交时附注 R45-F4/F5 说明即可。
7. **R46 是否具备开始 PPO 管道开发的条件？** **是**。可立即授权 R46 开发阶段：补齐 F2（`RLTransition` 增加 `candidates`/`card_ids`）、实现方案 B 探索层、Critic Warm-up 逻辑及受控 PPO 更新器与单元测试。
8. **R46 是否已经具备执行实际 PPO 更新的条件？** **否**。在 R45-F1（方案 B 探索层）、R45-F2（Critic Warm-up）与 R45-F3（F2 `candidates`/`card_ids` + PPO 更新器独立单测）全部实现并通过审查前，**不得执行实际 PPO 参数更新**。
9. **是否存在必须停止当前路线的严重问题？** **不存在（无 P0 阻塞）**。分层架构 + 轻量 BC 冷启动 + 方案 B 探索恢复 + Critic Warm-up + PPO-Clip 是当前通向可信 RL 闭环并战胜冻结原版 V6 的最短有效路线。
