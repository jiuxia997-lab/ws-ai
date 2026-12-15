# WS-AI R44 独立技术审查报告

- **审查日期**：2026-12-15
- **审查方式**：严格只读独立审查与对抗复验（0 次代码修改、0 次 Git 提交/推送、0 次参数更新、0 次新增自然对局、历史模型与数据零改动）
- **审查对象**：分支 `feat/arena-hierarchical-policy`（基线 `feat/independent-engine-parity @ 394d79f`）、报告 `reports/native-parity-issue30/round44.md`、实验资料 `D:\temp\ws-d11-native-9bfda18\r44\` 与 `r42\`
- **总体裁决**：**PARTIAL（架构与门禁主体 PASS，发现 3 项非阻塞但须在封板或 R46 前修补的具体实现缺陷；可附带条件进入 R45 受控 BC 冷启动）**

---

## 一、审查范围与实际读取文件

实际逐行核查了以下源码、测试与实验证据：
- 规则与门禁：`trainer/sim/effects.py`、`trainer/sim/rules.py`、`trainer/sim/training_gate.py`、`trainer/sim/native_parity.py`、`trainer/sim/native_replay.py`、`trainer/sim/python_acts.py`
- 策略与契约：`trainer/sim/arena.py`、`trainer/sim/rl_contract.py`、`trainer/sim/players.py`
- 测试与工具：`trainer/sim/test_r44_gates.py`、`trainer/sim/test_hierarchical_policy.py`、`trainer/sim/test_rl_contract.py`、`tools/verify_round44.py`、`reports/native-parity-issue30/round44.md`
- 原始实验资料：`D:\temp\ws-d11-native-9bfda18\r42\*.json`（8 局）、`D:\temp\ws-d11-native-9bfda18\r44\*.json`（8 局 + `summary.json`）、冻结模型 `D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt`

---

## 二、Git 状态与版本核验 — **PARTIAL**

| 检查项 | 独立核验结果 | 判定 |
|---|---|---|
| R42/R43 独立提交并推送 | `feat/independent-engine-parity` 含独立提交 `2fecbe0`（R42）与 `394d79f`（R43），远程 `origin/feat/independent-engine-parity` 为 `394d79fcad51f5995f31be47a817d008c7f45628`，本地与远程 SHA 完全一致 | **PASS** |
| R44 分支基线 | `feat/arena-hierarchical-policy` 基于 `394d79f` 创建，远程无同名分支 | **PASS** |
| 历史 stash 与 `main` 保护 | `stash@{0}` 完整保留；`main` 未修改；冻结模型 `r19-test-v2.pt` SHA256 仍为 `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e` | **PASS** |
| R44 工作区提交状态 | `feat/arena-hierarchical-policy` 当前有 8 个已修改文件 + 6 个未跟踪文件，**尚未提交封板**（符合停止审查要求，但正式封板前需补修小缺陷并形成提交） | **PARTIAL** |

---

## 三、R44 各项成果独立验证总表

| 交付项 | 判定 | 关键证据与保留意见 |
|---|---|---|
| 1. R42/R43 基线封板 | **PASS** | `2fecbe0`、`394d79f` 已独立提交并 fast-forward 同步远程 |
| 2. `cost_plan` 三值语义修复 | **PASS** | `VALID/INSUFFICIENT/UNSUPPORTED` 先解析语法再判资源，零库存不掩盖未知语法；`test_r44_gates.py` 7/7 独立复验通过 |
| 3. 动态 `Act` 授予门禁 | **PASS** | 未绑定静态/限时动态 `Act` 触发 L1 拒绝；`STS/W140-001` 合法路径正常通过 |
| 4. ArenaNet 分层策略架构 | **PASS** | 数学公式、候选数量不变性、无 `NaN` 反向梯度、概率复算均通过独立复验；仅 `arena.diagnostic_loss()` 缺少对 `hierarchical_v1` 的显式防御报错（P2） |
| 5. `feature_schema_version=2` 状态编码 | **PASS** | 计数重置、单/双卡逆向移动识别、新旧 Checkpoint 隔离通过独立复验；存在 1 处低危边界（`play_event` 计数在 `pay_cost` 之前，P2） |
| 6. 八局固定种子自然验证 | **PASS** | 8 种子/配置 100% 一致，独立磁盘重放 `R44-H1`/`R44-S3` 均比特级通过；报告将 R42 6 局子集与 R44 8 局全集并列存在口径瑕疵，但对齐至严格同 6 局子集后改善反而更显著（72.7% → 28.8%） |
| 7. PPO-Clip + GAE 数据契约 | **PARTIAL** | 13 行级字段与 9 元数据齐全，但仅是契约/校验库而非可运行 PPO 训练器；独立对抗测试发现 2 项真实缺口：`validate_ppo_batch` 在 `use_env_step_discount=True` 下报错（P1 Bug），且 `RLTransition` 缺 `candidates`/`card_ids` 无法直接支撑 PPO 多 epoch 重算 `new_log_probs`（P1 契约缺口） |
| 8. `HeuristicDriver` 质量审查 | **PASS** | 无隐藏信息、100% 确定性、4/4 自然终局、0 移动循环；但不覆盖 `move`/`play_event`/`bd2-xingta use_act`，仅适合轻量带熵正则的冷启动 |

---

## 四、分层策略数学正确性深度核查 — **PASS**

对 `trainer/sim/arena.py` 中 `hierarchical_log_probs` 与 `ArenaNet.policy_distribution` 进行逐行数学与梯度对抗复验：
1. **严格满足 $P(a \mid s) = P(c \mid s) \times P(a \mid c, s)$**：
   - `cat_logits = self.category_head(s)` 为 `nn.Linear(96, 21)`，完全仅依赖状态表示 $s$，未对候选打分做任何 `logsumexp` 或池化汇总，从数学结构上彻底切断了候选数量对类别概率的直接影响。
   - `cat_mask` 使用 `scatter_add_` 统计每个类别的合法候选数（`> 0`），不存在同一类别内掩码候选覆盖合法候选的缺陷。
   - 类内归一化 `within_log_probs` 仅对 `same_cat & mask` 子集计算 `logsumexp`，非法候选与空类别严格输出 `0.0` 概率。
2. **反向传播数值稳定性（对抗新增复验）**：
   - 独立在含屏蔽候选、屏蔽类别与单类别的合成批次上执行 `loss.backward()`（包含策略项、熵项、Critic 项，未调用 `step()`）：`loss=1.3426`，**全部参数梯度非空且有限（`nan_or_missing_grads=[]`）**。
3. **跨阶段停止动作区分与全合法动作保留**：
   - `main_pass`、`attack_stop`、`climax_skip`、`clock_skip`、`yesno_decline`、`choose_skip` 对应 6 个独立类别 ID；全部合法 `move` 完整保留。
4. **真实历史 Checkpoint 隔离复验**：
   - `arena.load_checkpoint("r19-test-v2.pt")` 正确识别为 `arch=flat_v1, schema=1, enc=2`；尝试加载至 `hierarchical_v1` 立即抛出 `RuntimeError`。
5. **发现的 P2 隐患**：`arena.diagnostic_loss()` 仍直接调用扁平 `model(states, candidates, card_ids)`，未拦截 `policy_arch_version == "hierarchical_v1"`；若后续脚本误调会产出错误扁平 loss，建议补 2 行 `if model.policy_arch_version != POLICY_ARCH_FLAT_V1: raise ValueError(...)`。

---

## 五、八局自然验证的真实性与可比性 — **PASS（附口径修正）**

直接读取 `D:\temp\ws-d11-native-9bfda18\r42\*.json` 与 `r44\*.json` 独立交叉核对：
1. **配置一致性**：8 局的 `seed`、`seat`、`first`、`opponent_mode`、`decks` 100% 逐项一致，无更换种子或删除失败局。
2. **独立磁盘重放复验**：直接从磁盘加载 `R44-H1.json` 与 `R44-S3.json` 执行 `verify_layered_v2(..., replay=True)`：
   - `R44-H1`：PASS，`actor=50`，`max_p_err=0.000e+00`，`max_lp_err=4.768e-07`。
   - `R44-S3`：PASS，`actor=117`，`max_p_err=0.000e+00`，`max_lp_err=4.768e-07`。
3. **口径与混淆变量严格拆分（R44 报告需修正之处）**：
   - R44 报告原表将 **R42 的 6 局准入子集**（618 主阶段、449 移动、72.7%）与 **R44 的 8 局全集**（326 主阶段、95 移动、29.1%）直接并列，口径未严格对齐。
   - **严格同口径对齐对照**：
     - **同 6 局子集（`H2/H3/H4/S1/S2/S4`）**：R42 `618 主阶段 / 449 移动 (72.7%) / 47 两步往返 / 45 三步+循环 / 59 重复移动` $\to$ **R44 `229 主阶段 / 66 移动 (28.8%) / 4 两步往返 (-91.5%) / 0 三步+循环 (-100%) / 1 重复移动 (-98.3%)`**。
     - **全 8 局原始统计（含 `H1/S3`）**：R42 `824 主阶段 / 618 移动 (75.0%)` $\to$ **R44 `326 主阶段 / 95 移动 (29.1%)`**。
   - **区分架构收益与其他变量**：
     - `R44-H1` 不再报 `continuous: cache` 归功于 **R43** 的缓存失效修复（非 R44 架构）；而 `R44-H1` 与 `R44-S3` 消除 60 步截断（对比 `R43-H1-reverify` 与 `R42-S3` 均触达 60 步截断）则归功于 **R44 分层架构**。
     - R44 8 局主阶段平均活跃类别数为 **3.46**（理论均匀类别概率 $1/3.46 = 28.9\%$），实测选中类别概率 `move=0.3159`、`pass=0.3395`，证明移动占比降至 `28.8%–29.1%` **确实来自类别归一化本身，而非随机初始化碰巧偏爱 `pass`**。

---

## 六、PPO-Clip + GAE 数据契约评价 — **PARTIAL**

1. **已证明的部分**：
   - 13 项行级字段与 9 项元数据完整，`build_learner_trajectory` 正确跨对手/辅助教师/强制行构建学习席决策区间，`next_state` 严格指向学习席下一次模型决策状态，严禁截断局入批，64 局下限与 Kish 聚类有效样本量统计正确。
2. **独立发现的 2 项真实问题（必须区分“契约已定型”与“PPO 可运行”）**：
   - **P1 缺陷（Bug）**：`rl_contract.py:validate_ppo_batch()` 重算 GAE 时硬编码 `interval_discounts=None`（按单决策步折扣），独立测试确认当轨迹使用 `build_learner_trajectory(..., use_env_step_discount=True)` 构建时，`validate_ppo_batch` 直接抛出 `ValueError: GAE advantage/return recomputation mismatch`。最小修复：`RLTrajectory` 增加 `use_env_step_discount: bool = False` 并在 `validate_ppo_batch` 同步传入对应 `interval_discounts`。
   - **P1 契约缺口（阻塞 R46 PPO，不阻塞 R45 BC）**：`RLTransition` 未包含 `candidates` 与 `card_ids`（仅有 `state`、`action`、`action_mask`、`categories`），因此无法仅凭 `RLTrajectory` 在 PPO 多 epoch 更新中重算 `new_log_probs = model.policy_distribution(states, candidates, card_ids, ...)`；此外 `interval_rewards` 目前硬编码仅支持终局稀疏奖励，尚未开放中间步奖励累加接口。
   - **明确界定**：当前完成的是 **PPO-Clip + GAE 的数据契约与离线数学验证**，**尚未具备可直接运行的 PPO 训练闭环**。

---

## 七、HeuristicDriver 教师质量评价 — **PASS（附边界限制）**

- **安全与合规性**：逐行核查 `players.py:29-144`，确认不使用任何隐藏信息、零随机性（100% 确定性）、4/4 自然终局、0 次 L1 违规、0 次移动循环。
- **策略覆盖短板**：`HeuristicDriver` 绝不是高水平教师——它在主阶段永远不选 `move`、`play_event`、覆写已有舞台槽位及 `bd2/xingta` 的 `use_act`，且 `clock`/`climax_play`/`attack_choice` 策略极其朴素。
- **对 R45 BC 的意义**：足够胜任**轻量冷启动**（教会分层模型把字符牌下到空槽、合理结束主阶段、缩短 Self-play 回合长度、打破 0/4 败绩），但**严禁重度过拟合 BC**，必须通过限制训练轮数 + 类别头熵下限/标签平滑保留对 `move`/`play_event`/`use_act` 的非零探索概率，且示范数据必须与 RL `actor_rows` 严格分离（写入独立 `demonstration_rows`）。

---

## 八、独立复验命令与输出汇总

1. `git status / branch / log / stash / ls-remote / Get-FileHash`：确认 `feat/independent-engine-parity` 与远程一致（`394d79f`），`r19-test-v2.pt` SHA256 不变，`stash@{0}` 完整。
2. 独立合成对抗脚本（反向梯度 + Checkpoint 隔离 + R42/R44 同口径对齐 + `rl_contract` 边界）：
   - 反向梯度 `nan_or_missing_grads=[]`（PASS）
   - `r19-test-v2.pt` 跨架构加载被 `RuntimeError` 拦截（PASS）
   - R42 vs R44 同 6 局子集确认 72.7% → 28.8%（PASS）
   - 捕获 `validate_ppo_batch` 在 `use_env_step_discount=True` 下报错（P1 Bug）
3. 独立磁盘重放 `R44-H1`、`R44-S3`：均 PASS，`max_lp_err=4.768e-07`。
4. 独立重跑 R44 全部 3 个新增测试集：
   - `test_r44_gates.py`：**7 / 7 PASS**（0 失败）
   - `test_hierarchical_policy.py`：**8 / 8 PASS**（0 失败）
   - `test_rl_contract.py`：**4 / 4 PASS**（0 失败）

---

## 九、发现的问题清单与严重程度

| 编号 | 严重程度 | 位置 | 问题描述 | 最小修复方案 | 是否阻塞 R45 BC |
|---|---|---|---|---|---|
| F1 | **P1（中）** | `rl_contract.py:249` | `validate_ppo_batch` 未透传 `use_env_step_discount`，导致按环境步折扣构建的轨迹校验失败 | `RLTrajectory` 记录 `use_env_step_discount` 并在 `validate_ppo_batch` 同步构造 `interval_discounts` | 否（阻塞 R46 PPO，建议封板前顺手修） |
| F2 | **P1（中）** | `rl_contract.py:72` | `RLTransition` 缺少 `candidates` 与 `card_ids`，无法脱离原始 JSON 独立重算 PPO `new_log_probs` | 为 `RLTransition` 补齐 `candidates`/`card_ids`（或在 R46 PPO 加载器中强制绑定） | 否（阻塞 R46 PPO） |
| F3 | **P2（低）** | `rules.py:595` | `main_actions_this_turn += 1` 位于 `play_event` 内部 `pay_cost` 检查之前 | 仅在 `play_event` 实际支付成功后递增计数 | 否 |
| F4 | **P2（低）** | `arena.py:470` | `arena.diagnostic_loss()` 未拦截 `hierarchical_v1` 模型，误调会算扁平 logits | 在 `diagnostic_loss()` 入口校验 `policy_arch_version == POLICY_ARCH_FLAT_V1` | 否 |
| F5 | **P2（低）** | `round44.md` 第六节 | 对比表将 R42 6 局子集与 R44 8 局全集并列，未注明同 6 局子集数值与 R43 缓存修复归因 | 已在本独立审查报告第五节补正 | 否 |

---

## 十、R45 准入判断（8 项必答问题）

1. **R44 是否可以正式封板？** **附条件可以**。核心分层架构、状态编码与两项规则门禁均已独立验证通过；建议在封板 commit 前先用 ~20 行补修 F1、F3、F4（或至少在 R45 启动前完成封板 commit），再将 `feat/arena-hierarchical-policy` 提交锁定。
2. **分层策略架构是否值得保留？** **是，强烈建议保留**。它在零训练、零删合法动作、零改 60 步上限的条件下，将移动占比压降至 28.8%–29.1% 并彻底消除 60 步截断，是决定性的结构突破。
3. **是否已经解决候选数量造成的概率偏差？** **是**。已从数学结构（`category_head(s)` 仅依赖状态）、离线测试（1/20/100 移动误差 $\le 10^{-6}$）和自然对局（活跃类别均值 3.46、实测类别概率 ~0.32）三重独立验证。
4. **移动循环改善是否具有可信证据？** **是**。严格对齐至完全相同的 6 局子集后，移动占比 72.7% → 28.8%、两步往返 47 → 4、三步+循环 45 → 0、重复移动 59 → 1，且独立磁盘重放完全复现。
5. **HeuristicDriver 是否适合开展 BC？** **适合做轻量冷启动，不适合做重度模仿**。其零隐藏信息、100% 确定性、0 截断特性很安全，但因不覆盖 `move`/`play_event`/`bd2-xingta use_act`，必须严格限制拟合强度并加熵保护。
6. **是否需要先补充其他教师示范？** **R45 阶段不需要**。先用 `HeuristicDriver` 做轻量 BC 打通“能正常出牌与进攻、不陷入长回合”的第一步即可，后续 `move`/`play_event`/`use_act` 应交由 R46+ 的 PPO 强化学习在真实胜负反馈下自主探索习得，避免在规则启发式上过度工程化。
7. **是否可以申请 R45？** **是（批准申请，附带条件）**。前提：先将 R44（含 F1/F3/F4 微修）提交封板；R45 仍保持 `arena.update()` 门禁隔离，仅授权独立的受控 BC 预训练脚本产出新 v4 Checkpoint，绝不触碰 `r19-test-v2.pt`。
8. **R45 应当采用什么训练范围和安全预算？**
   - **数据范围**：在 Layered-v2 严格门禁下使用冻结 `HeuristicDriver` 采集 **64–128 局**（平衡先手/席位/牌组）写入独立 `demonstration_rows`（严禁混入 RL `actor_rows`）。
   - **训练安全预算**：轻量 BC（建议 2–5 epochs、小学习率如 `3e-4`–`1e-3`、加入类别头熵正则或 label smoothing `0.05–0.1`），明确监控指标：① 类别头在 `main_move`/`main_play_event`/`main_use_act` 上保留非零概率地板（如 $\ge 0.02$）；② 独立留出种子池（≥ 16–32 局）上对 `HeuristicDriver` 胜率显著高于随机基线、0 次 60 步截断、Self-play 平均回合数显著收敛；③ `r19-test-v2.pt` 与历史数据 SHA256 零变动。
