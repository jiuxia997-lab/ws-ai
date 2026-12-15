# WS-AI R44 开发与独立验证报告：ArenaNet 分层策略架构改造与 RL 数据契约定型

- **日期**：2026-12-15
- **开发分支**：`feat/arena-hierarchical-policy`（自已封板基线 `394d79fcad51f5995f31be47a817d008c7f45628` 创建）
- **历史基线分支**：`feat/independent-engine-parity`（已封板并推送至远程 `origin/feat/independent-engine-parity`，`b5879d3..394d79f`）
- **历史冻结模型**：`D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt`（SHA256 `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`，全程未修改）
- **R44 冻结实验模型**：`ArenaNet(policy_arch_version="hierarchical_v1", feature_schema_version=2)`，`init_seed=44000`，权重指纹 `1d14d2e72016ca30ab01462f122fc96a60fa87e6687c2528a0176079c2af97f8`（**0 次参数更新**）
- **R44 实验产物**：`D:\temp\ws-d11-native-9bfda18\r44\`（8 局原始 JSON + `summary.json`，未触碰 `r42/`、`r43/` 任何历史资料）

---

## 一、R42/R43 基线独立复核与 Git 封板记录

1. **工作区核实**：
   - 确认本地分支 `feat/independent-engine-parity` 位于 `b5879d38466e93db2f5584b70d221fa634cc87b3`，未触碰历史 `stash@{0}`，未触碰 `main`，未修改 C# 插件或冻结 V6。
   - 核实 R42 与 R43 修改文件完全正交可分离：
     - **R42 提交 `2fecbe0`**：`effects.py`、`players.py`、`training_gate.py`、`test_layered_v2.py`、`tools/verify_round42.py`、`reports/native-parity-issue30/round42.md`（6 files, +1267/-30）。
     - **R43 提交 `394d79f`**：`rules.py`、`test_continuous_gate.py`、`reports/native-parity-issue30/round43.md`（3 files, +272）。
2. **远程同步与新分支创建**：
   - 确认远程不存在 `feat/arena-hierarchical-policy` 分支，且远程 `origin/feat/independent-engine-parity` 位于 `b5879d3`。
   - 以非强制 fast-forward 推送 `feat/independent-engine-parity` 至远程（`b5879d3..394d79f`），随后从 `394d79f` 创建并切换至 `feat/arena-hierarchical-policy`（未修改 `main`，未推送 R44 分支）。

---

## 二、P0 规则门禁缺口修复证据

### 任务 A：`cost_plan` 三值结构化结果（`VALID / INSUFFICIENT / UNSUPPORTED`）
- **实现位置**：`trainer/sim/effects.py`（新增 `CostStatus` 枚举与冻结数据类 `CostPlanResult(status, stock, plan, reason)`）。
- **解析顺序保障**：先解析校验全部费用子句（含 `&&&` 复合费用），遇到任何未知费用关键字或非法区域立即写入 `rule_audit[f"{key} unsupported cost: {spec}"] += 1` 并返回 `CostStatus.UNSUPPORTED`——**即使库存为 0 也不会被误掩盖为 `INSUFFICIENT`**；全部语法已知但资源不足时返回 `CostStatus.INSUFFICIENT`（不触发 L1）；全部满足时返回 `CostStatus.VALID`。
- **全量调用点审查与更新**：`effects.py:_pay_effect_cost`、`rules.py:supported_main_acts`、`native_parity.py:273`、`native_replay.py:838`、`training_gate.py:StrictEffects.cost_plan` 全部改为显式判定 `.is_valid` / `.status`，不再以 `None` 混淆三种状态。
- **L1 接入**：`training_gate.py:l1_violations` 拦截 `" unsupported cost: "`，同时放行 `INSUFFICIENT`。
- **测试证据**：`trainer/sim/test_r44_gates.py`（4 项费用测试覆盖合法费用、零库存、部分资源不足、未知语法+零库存、复合费用、多次支付、失败状态不变性）全部通过。

### 任务 B：动态 `Act` 授予门禁
- **实现位置**：`trainer/sim/training_gate.py:StrictEngine.legal_main_actions` 与 `l1_violations`。
- **机制**：遍历舞台卡全部活跃 `static_grants` 与未过期 `timed_grants`，仅对 `label == "Act"` 的动态授予核对 `python_acts.bound_blocks`（支持直连块及 `static_grant_instances` 模板映射）；未绑定动态 `Act` 写入 `unverified dynamic act grant: {c.id} {arg}` 并触发 L1 整局拒绝；非 `Act` 的 `Cont`/`Auto` 授予继续保留诊断日志 `unverified grants` 而不误拒。
- **`STS/W140-001` 专项核验**：`test_r44_gates.py::test_sts_w140_001_bound_self_grant_act_passes_l1` 验证 `STS/W140-001` 的已绑定自授 `Act` 正常枚举、正常执行且 L1 违规为 0；未绑定静态/限时动态 `Act` 授予均被 L1 准确拦截。

---

## 三、ArenaNet 分层策略架构与状态编码升级

### 1. 分层策略架构（`policy_arch_version = "hierarchical_v1"`）
- **数学定义**：
  $$P(a \mid s) = P(c \mid s) \times P(a \mid c, s), \quad \log P(a \mid s) = \log P(c \mid s) + \log P(a \mid c, s)$$
- **网络结构**（`trainer/sim/arena.py`）：
  - `state_encoder(states)` $\to s \in \mathbb{R}^{96}$。
  - **第一层 Category Policy Head**：`category_head(s)` $\to \mathbb{R}^{21}$，**完全仅由状态编码 $s$ 产生，不依赖任何候选数量，也不使用候选分数 `logsumexp`**；通过 `scatter_add_` 构造活跃类别掩码 `cat_mask`，屏蔽无合法候选的类别后归一化得到 $\log P(c \mid s)$。
  - **第二层 Candidate Policy Head**：`score_actions(s, candidates, card_ids)` 仅在同一类别的合法候选子集内做 `log_softmax`，得到 $\log P(a \mid c, s)$。
- **阶段条件化动作大类（21 类，绝不混淆跨阶段停止动作）**：
  - `main_action`：`main_play_char`、`main_play_event`、`main_use_act`、`main_move`、`main_pass`、`main_hand_action`
  - `clock`：`clock_card`、`clock_skip`
  - `climax_play`：`climax_card`、`climax_skip`
  - `attack_choice`：`attack_select`、`attack_stop`
  - `attack_mode`：`attack_front`（映射 `"frontal"`/`"front"`）、`attack_side`、`attack_direct`
  - `level`：`level_select`（另有非实时决策独立类别 `end_discard_select`、`yesno_accept`、`yesno_decline`、`choose_select`、`choose_skip`）

### 2. 新旧架构与 Checkpoint 兼容性
| 维度 | 旧架构（`flat_v1`） | 新架构（`hierarchical_v1`） |
|---|---|---|
| `arena_version` | 1 / 2 / 3（`r19-test-v2.pt` 为 3） | 4（`HIERARCHICAL_FORMAT_VERSION`） |
| `feature_schema_version` | 1（`STATE_DIM`, `ACTION_DIM`） | 2（`STATE_DIM_V2 = STATE_DIM + 2`, `ACTION_DIM_V2 = ACTION_DIM + 1`） |
| `policy_arch_version` | `"flat_v1"` | `"hierarchical_v1"` |
| 候选数量偏差 | 20 `move` vs 1 `pass` 时近均匀策略 $P(\text{move}) \approx 95.2\%$ | **严格不变**：1 / 20 / 100 `move` vs 1 `pass` 时 $P(\text{move} \mid s)$ 差值 $\le 10^{-6}$ |
| 跨版本加载保护 | 旧模型以 `flat_v1` 原样加载，不可静默加载至 `hierarchical_v1` | `load_checkpoint` 严格校验 `feature_schema_version`、`policy_arch_version` 及张量维度 |

### 3. 状态编码升级（`feature_schema_version = 2`）
- `rules.py:Engine` 追踪三个真实执行计数/状态，在 `play_turn()` 与 `main_phase()` 入口重置，仅在动作**实际成功执行**后更新（支付失败不计入）：
  1. `main_actions_this_turn / 60.0`（追加至 `state` 向量）
  2. `stage_moves_this_turn / 10.0`（追加至 `state` 向量）
  3. 候选特征 `is_reverse_of_last_move`（追加至每个候选向量，精确识别单卡往返 `A→B / B→A` 与双卡互换还原 `A↔B`，非移动动作或回合切换立即清零，**仅作模型输入，绝不屏蔽合法动作**）。

### 4. 离线验证（Phase 5，14 项要求全部通过）
`trainer/sim/test_hierarchical_policy.py`（8 个测试方法覆盖全部 14 项）：单类别、多类别、20/100 `move` vs 1 `pass` 候选数量不变性（误差 $\le 10^{-6}$）、类别数变化、全候选概率与 `log_prob` 独立复算（误差 $\le 10^{-5}$）、Mask 屏蔽、Layered-v2 确定性 RNG 重放、新旧 Checkpoint 隔离、状态计数重置、单/双卡逆向移动识别、六类决策阶段条件化分类全部通过。

---

## 四、PPO-Clip + GAE 数据契约与多席位奖励归属

- **实现位置**：`trainer/sim/rl_contract.py` + `trainer/sim/test_rl_contract.py`（4/4 通过，纯数据结构与数学验证，无正式参数更新）。
- **13 项行级字段 + 9 项轨迹元数据**：完整定义于 `RLTransition` 与 `RLEpisodeMeta`，`validate_transition` 强制校验有限性、合法 Mask、`behavior_log_prob <= 0`、终局 `next_state=None` 与非终局 `next_state` 维度一致、禁止截断步。
- **多席位与辅助教师决策区间**：`build_learner_trajectory` 仅抽取 `source=="model"` 且 `seat==job["seat"]` 且 `seat_role=="learner"` 的行；将两个相邻学习席决策之间的对手动作、辅助教师动作和强制动作折叠为一个决策区间（记录 `interval_steps`），`next_state` 严格指向**学习席下一次模型决策状态**（绝不误用下一条原始 JSON 行），辅助教师与 `actor_rows` 严格物理隔离。
- **PPO-Clip + GAE 数学与门禁**：实现 `compute_gae`（严格拒绝截断轨迹）与 `ppo_clip_loss`（验证 `ratio`、`clip_fraction`、`approx_kl`、`total_loss`）；`validate_ppo_batch` 强制 ≥ 64 局完整准入对局、重算 GAE 误差 $\le 10^{-5}$，并输出唯一种子数、对手分布、胜负分布、策略版本分布及按对局聚类的有效样本量（Kish ESS）。

---

## 五、HeuristicDriver 冷启动质量审查（R45 前置）

经静态审查 `trainer/sim/players.py` 及 4 种子（`420001–420004`）`HeuristicDriver vs HeuristicDriver` `StrictEngine` 实测：
- **实测结果**：4/4 自然终局（10–13 回合）、0 次 L1 违规、100% 确定性（同种子重放终局状态哈希完全一致）、0 次移动/0 次移动循环、每局产出 86–118 条合法六类示范决策。
- **隐私与规则合规**：仅读取公开盘面与当前请求提供的己方合法候选，**未使用任何隐藏信息**，不直接修改游戏状态。
- **必须正视的策略局限**：`HeuristicDriver._main_action` 从不执行 `move`、`play_event`、覆写已有槽位或 `bd2/xingta` 的 `use_act`。因此 R45 BC 冷启动**必须轻量（限 epoch + 熵正则/标签平滑）**，且示范数据必须写入独立的 `demonstration_rows`（明确标注 `source="bc_teacher"`，绝不混入 RL `actor_rows`），以确保后续 PPO 阶段仍保留对 `move`/`play_event`/`use_act` 的探索能力。

---

## 六、八局固定种子自然验证（沿用 R42 全部 8 个原始种子）

使用 `tools/verify_round44.py` 从 `r42/summary.json` 读取完全相同的 8 个种子与对阵配置（冻结 `hierarchical_v1` 随机初始化权重，`init_seed=44000`，0 次更新，60 步上限不变，全部合法移动保留）：

### 1. R42 基线 vs R44 分层架构总览对比

| 指标 | R42 基线（`flat_v1`，6 局准入） | R44 新架构（`hierarchical_v1`，8/8 全部准入） | 变化 |
|---|---:|---:|---|
| 准入局数 / 总局数 | 6 / 8 | **8 / 8** | +2 局（100% 准入） |
| 自然终局数 | 6 / 8 | **8 / 8** | 100% 自然终局 |
| 60 步上限截断数 | 1 / 8（`R42-S3`，另 `R43-H1` 亦截断） | **0 / 8** | **彻底清零** |
| 学习席主阶段动作总数 | 618（均值 103.0 / 局） | **326（均值 40.8 / 局）** | -60.4% / 局 |
| 学习席移动动作总数 | 449 | **95** | -78.8% |
| **主阶段移动占比** | **72.7%** | **29.1%** | **-43.6 个百分点** |
| 主动结束（`pass`）次数 | — | **96** | 每回合正常结束 |
| 相邻 2 步状态往返 | 47 | **6** | **-87.2%** |
| 3 步以上状态循环 | 45 | **3** | **-93.3%** |
| 同状态重复移动 | 59 | **2** | **-96.6%** |
| 概率/log_prob 最大复算误差 | `4.77e-7` | **`9.54e-7`** | 远低于 `1e-5` |
| PPO 数据契约通过局数 | 0 / 6（缺 `value` 等） | **8 / 8（586 条完整转移）** | 100% 满足契约 |

### 2. R44 逐局明细（全部 `verify_layered_v2(..., replay=True)` 通过）

| 对局 | 模式 | 种子 | 学习席 | 胜者 | 回合 | 准入 | 截断 | 学习席动作 | 主阶段 | 移动（占比） | `pass` | 2步往返 | 3步+循环 | 重复移动 | 最大 `log_prob` 误差 | PPO 契约 |
|---|---|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| R44-H1 | heuristic | 420001 | 1 | 2 | 12 | ✅ | ❌ | 50 | 33 | 14 (42.4%) | 6 | 2 | 3 | 1 | `4.77e-7` | ✅ (50) |
| R44-H2 | heuristic | 420002 | 2 | 1 | 13 | ✅ | ❌ | 24 | 11 | 3 (27.3%) | 6 | 0 | 0 | 0 | `2.38e-7` | ✅ (24) |
| R44-H3 | heuristic | 420003 | 1 | 2 | 13 | ✅ | ❌ | 32 | 15 | 1 (6.7%) | 6 | 1 | 0 | 0 | `1.19e-7` | ✅ (32) |
| R44-H4 | heuristic | 420004 | 2 | 1 | 16 | ✅ | ❌ | 43 | 21 | 5 (23.8%) | 8 | 0 | 0 | 0 | `9.54e-7` | ✅ (43) |
| R44-S1 | selfplay | 420101 | 1 | 1 | 30 | ✅ | ❌ | 103 | 62 | 20 (32.3%) | 15 | 1 | 0 | 1 | `4.77e-7` | ✅ (103) |
| R44-S2 | selfplay | 420102 | 2 | 1 | 32 | ✅ | ❌ | 79 | 35 | 7 (20.0%) | 15 | 1 | 0 | 0 | `4.77e-7` | ✅ (79) |
| R44-S3 | selfplay | 420103 | 1 | 1 | 39 | ✅ | ❌ | 117 | 64 | 15 (23.4%) | 19 | 0 | 0 | 0 | `4.77e-7` | ✅ (117) |
| R44-S4 | selfplay | 420104 | 2 | 2 | 42 | ✅ | ❌ | 138 | 85 | 30 (35.3%) | 21 | 1 | 0 | 0 | `4.77e-7` | ✅ (138) |

> 注：随机初始化下的自然对局仅验证分层架构已从结构上消除候选数量偏差与 60 步截断，不代表未训练权重已具备竞技水平（4 局对启发式 0 胜 4 负属正常预期，且 Self-play 平均回合较长，说明需要 R45 BC 冷启动建立基础出牌与进攻节奏）。

---

## 七、全量回归测试与安全约束证明

| 测试项目 | 结果 | 说明 |
|---|---:|---|
| 正式规则测试 `trainer/sim/test_engine.py` | **95 / 95** | 0 失败，0 跳过 |
| 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`） | **252 / 252** | 较 R43（233）新增 19 项（`test_r44_gates.py` 7 + `test_hierarchical_policy.py` 8 + `test_rl_contract.py` 4） |
| Layered-v2 门禁验证 `tools/verify_round42.py` | **12 / 12** | 历史严格门禁与 `arena.update()` 禁止均无回归 |
| R44 八局自然验证 `tools/verify_round44.py` | **8 / 8** | 0 截断，最大 `log_prob` 误差 `9.54e-7` |
| 参数更新次数 | **0 次** | `arena.update()` 仍抛出 `PermissionError` |
| 模型权重保护 | **100% 未变** | `r19-test-v2.pt` SHA256 与 R44 模型权重指纹前后完全一致 |

---

## 八、九项必答问题明确结论

1. **是否从数学上消除了候选数量对类别总概率的直接影响？** **是**。`category_head(s)` 仅以状态编码为输入，1 / 20 / 100 个 `move` 候选对 1 个 `pass` 时 $P(\text{main\_move} \mid s)$ 严格不变（差值 $\le 10^{-6}$）。
2. **是否保留了全部合法移动候选？** **是**。未删除或屏蔽任何合法 `move`，所有合法动作均保留且概率和为 1。
3. **是否正确区分不同阶段的停止动作？** **是**。`main_pass`、`attack_stop`、`climax_skip`、`clock_skip`、`yesno_decline`、`choose_skip` 为 6 个独立类别。
4. **新状态特征是否正确重置？** **是**。`main_actions_this_turn`、`stage_moves_this_turn`、`last_main_move` 仅在实际执行后更新，并在回合与主阶段入口重置。
5. **旧模型是否得到完整保护？** **是**。`r19-test-v2.pt` 字节与 SHA256 零变动，新旧 Checkpoint 严格按版本与维度隔离。
6. **60 步截断是否消失？** **是**。8 局固定种子自然验证（含原截断局 `seed=420103` 与 `seed=420001`）实现 **0/8 截断、8/8 自然终局**。
7. **新架构是否具备进行 BC 冷启动的条件？** **是**。结构性移动循环已消除、前向/概率/重放/门禁均通过，且 `HeuristicDriver` 4/4 自然终局且确定性通过。
8. **PPO-Clip + GAE 是否已经具备完整数据契约？** **是**。13 项行级字段、9 项元数据、多席位区间 `next_state`、GAE/PPO-Clip 数学及 64 局聚类门禁均已实现并通过测试，且 8/8 自然对局全部通过契约构建。
9. **是否可以申请 R45？** **是**。

---

## 九、尚未解决的问题与 R45 BC 冷启动实施申请

### 尚未解决的问题
1. 随机初始化分层模型在 Self-play 中平均回合偏长（30–42 回合）且对启发式 0/4 胜，尚未具备基础竞技出牌/进攻能力。
2. `HeuristicDriver` 不演示 `move`/`play_event`/`bd2-xingta use_act`，R45 BC 必须加熵正则或标签平滑防止类别头坍缩。
3. R44 分支 `feat/arena-hierarchical-policy` 的代码尚未提交与推送，等待独立审查意见。

### R45 实施申请（待独立审查批准）
- **目标**：在独立分支与独立输出目录，使用冻结 `HeuristicDriver` 在 Layered-v2 门禁下采集 64–128 局完整可信示范（写入独立 `demonstration_rows`），对 `ArenaNet(hierarchical_v1, feature_schema_version=2)` 执行受控轻量 BC 冷启动（保留 `r19-test-v2.pt` 不动，产出新 v4 checkpoint），并用固定评估种子池验证胜率、回合长度与各类别非零探索熵，为 R46 首次正式 PPO-Clip + GAE 训练奠定起点。
