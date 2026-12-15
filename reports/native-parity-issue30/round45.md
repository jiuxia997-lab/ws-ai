# WS-AI R45 开发与首次受控 BC 冷启动实验报告

- **日期**：2026-12-15
- **开发分支**：`feat/bc-cold-start-r45`（自已封板 R44 提交 `a7d1a517918036c294bb43dd60e9f1fe29dbd281` 创建）
- **R44 封板分支**：`feat/arena-hierarchical-policy`（已同步远程 `origin/feat/arena-hierarchical-policy`，SHA `a7d1a517918036c294bb43dd60e9f1fe29dbd281`）
- **历史冻结模型**：`D:\temp\ws-d11-native-9bfda18\r19\r19-test-v2.pt`（SHA256 `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`，全程零改动）
- **R44 冻结初始模型**：`D:\temp\ws-d11-native-9bfda18\r45\r44_init_frozen.pt`（`init_seed=44000`，权重指纹 `1d14d2e72016ca30ab01462f122fc96a60fa87e6687c2528a0176079c2af97f8`，全程零改动）
- **R45 隔离 BC 模型**：`D:\temp\ws-d11-native-9bfda18\r45\r45_bc_best.pt`（SHA256 `2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe`，权重指纹 `25660495e173a384734e2ee72b5c9822f660b18bc0dfac0f192d784ef8eb979e`）
- **审计包**：`D:\temp\ws-d11-native-9bfda18\r45\R45-audit.zip`
- **重要边界**：本轮仅执行一次隔离的监督行为克隆（BC）冷启动；**0 次 PPO 更新、0 次正式 RL 更新**，`arena.update()` 继续抛出 `PermissionError`。

---

## 一、R44 独立审查问题修复与基线封板

### 1. R44 审查问题修复
- **F1（`rl_contract.py`）**：`RLTrajectory` 新增 `use_env_step_discount: bool = False`，`build_learner_trajectory` 透传该标志，`validate_ppo_batch` 按对应折扣模式独立重算 GAE；新增 `test_validate_ppo_batch_env_step_discount_mode` 验证开启/关闭两种模式均精确通过且默认行为不变。
- **F3（`rules.py`）**：`play_event()` 支付失败返回 `False`、支付并结算返回 `True`，`main_phase()` 仅在 `played is True` 时递增 `main_actions_this_turn` 并清空 `last_main_move`；新增 `test_f3_play_event_failed_payment_does_not_increment_counter` 验证支付失败时状态与计数完全不变。
- **F4（`arena.py`）**：`diagnostic_loss()` 显式拦截 `policy_arch_version != "flat_v1"`（抛出 `ValueError`），防止新旧架构静默混用，历史 checkpoint 完全兼容；新增 `test_f4_diagnostic_loss_rejects_hierarchical_model`。
- **F2（登记为 R46 PPO 前置事项）**：`RLTransition` 仍缺 `candidates` 与 `card_ids` 字段，需在 R46 PPO 实施前补齐以便多 epoch 重算 `new_log_probs`；本轮 BC 使用独立 `demonstration_rows`（已显式包含 `candidates`、`ids`、`categories`、`action_mask`），不受 F2 影响。

### 2. Git 封板记录
- R44 及 F1/F3/F4 修复合并封板于 `feat/arena-hierarchical-policy` 提交 `a7d1a517918036c294bb43dd60e9f1fe29dbd281` 并推送至远程（本地与远程 SHA 完全一致，非强制推送，未修改 `main`，历史 `stash@{0}` 保留）。
- 自 `a7d1a51` 创建并切换至 `feat/bc-cold-start-r45` 开展 R45 实验。

---

## 二、HeuristicDriver 教师质量复核与独立 BC 数据集

### 1. 8 局小规模试采集（`pilot_summary.json`，seeds `450001–450008`）
- **准入率**：8/8 自然终局、0 次 L1 违规、0 次移动/0 次移动循环、752 条有效示范、631 个唯一状态哈希（状态多样性充足）。
- **覆蓋特征**：覆盖全部 6 类实时决策（`main_action` 254、`attack_choice` 188、`attack_mode` 121 含 90 正面/31 侧面、`clock` 85、`climax_play` 60、`level` 44），确认未演示 `move`、`play_event`、`bd2/xingta use_act`。

### 2. 80 局完整独立 `demonstration_rows` 数据集（`dataset_summary.json`，seeds `450001–450080`）
- **采集与准入**：80 局请求、**80/80 全部通过 StrictEngine + Layered-v2 L1 准入**（0 局拒绝，0 次 L1 违规，0 次移动循环，耗时 12.5s），全部存入独立 `demonstration_rows`（`source="bc_teacher"`，绝不混入 RL `actor_rows`）。
- **按完整对局 80/20 严格划分（零对局重叠）**：
  - **训练集**：64 局完整对局，**6,667 条示范**，SHA256 `42944adfe7a8adc4c9b1a58b1324fd426acdf01ad088bacb23c44db25aaf460d`
  - **验证集**：16 局完整对局，**1,757 条示范**，SHA256 `6686c116ef53477eba5898da934e5370786c5379f7b373aa5f4c16593a935083`
- **训练集决策分布**：`main_action` 2,211（`main_play_char` 1,482 / `main_pass` 729）、`attack_choice` 1,706、`attack_mode` 1,205（`attack_front` 841 / `attack_side` 364）、`clock` 730、`climax_play` 458、`level` 357。

---

## 三、冻结 BC 训练计划与单次受控训练结果

### 1. 冻结训练计划（`r45_bc_plan.json`，SHA256 `97c5e2bfaba6d3f0c7621e3e74c451a44d3e3905eb6c3bd6c539dfa95cdbf7f6`）
- 架构：`hierarchical_v1` + `feature_schema_version=2`（从冻结 `r44_init_frozen.pt` 深拷贝隔离副本）
- 损失：$\mathcal{L}_{\text{BC}} = -\log P_\theta(a_{\text{teacher}} \mid s) - 0.05\, H(P_\theta(\cdot \mid s))$（仅在合法候选上计算）
- 优化器与预算：`Adam(lr=1e-3, weight_decay=1e-4)`，`batch_size=64`，`epochs=4`，`train_seed=45100`，梯度裁剪 `max_norm=5.0`
- **计划与实际执行完全一致**：`planned_backward_steps = actual_backward_steps = 420`，`planned_adam_steps = actual_adam_steps = 420`（严格 1 次实验，未超预算，未重复调参）。

### 2. 训练曲线与参数变化审计
| Epoch | Train NLL | Train Entropy | Val NLL | Val Top-1 Acc | Val Cat Acc | Val Entropy |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (R44 Init) | 1.8091 | 1.5170 | **1.8097** | **25.10%** | **38.82%** | 1.5190 |
| 1 | 1.0481 | 1.2277 | 0.7358 | 78.77% | 90.55% | 0.9734 |
| 2 | 0.6476 | 0.8647 | 0.5488 | 82.53% | 91.92% | 0.7475 |
| 3 | 0.5245 | 0.6992 | 0.4731 | 83.95% | 94.82% | 0.6217 |
| **4 (Best)** | **0.4578** | **0.6073** | **0.4247** | **84.86%** | **94.93%** | **0.5555** |

- **参数 L2 变化量**：`action_encoder.0.weight` (+7.030)、`state_encoder.0.weight` (+6.038)、`category_head.weight` (+2.750)、`card_embedding.weight` (+2.472)、`action_bias.weight` (+2.025)；**`critic` 全部 4 个张量 L2 变化量均为 `0.0`**（未被 BC 污染）。
- **Checkpoint 重载复验**：通过 `arena.load_checkpoint("r45_bc_best.pt", deck_signature=...)` + `build_model_from_checkpoint()` 重新加载，权重指纹精确一致，验证集 NLL 复算误差 `0.0000`（$\le 10^{-5}$）；`r19-test-v2.pt` 与 `r44_init_frozen.pt` SHA256 前后零变动。

---

## 四、独立验证集表现与能力遗忘审查（16 局留出，1,757 条）

### 1. 各决策类型对照（R44 冻结初始模型 vs R45 BC 最佳模型）
| 决策类型 | 样本数 | R44 NLL → R45 NLL | R44 Top-1 → R45 Top-1 | R44 Cat Acc → R45 Cat Acc | R44 Ent → R45 Ent | 合法率 |
|---|---:|---:|---:|---:|---:|---:|
| `main_action` | 584 | 2.7853 → **0.5400** | 32.36% → **84.59%** | 15.41% → **97.77%** | 2.4737 → 0.8884 | 100% |
| `attack_choice` | 453 | 1.2878 → **0.0157** | 16.56% → **100.00%** | 47.46% → **100.00%** | 0.9724 → **0.0644** | 100% |
| `attack_mode` | 313 | 0.7152 → **0.5133** | 32.91% → **75.72%** | 32.91% → **75.72%** | 0.6914 → 0.5330 | 100% |
| `clock` | 191 | 2.3012 → **0.7065** | 0.52% → **76.44%** | 30.37% → **100.00%** | 1.4466 → 0.6798 | 100% |
| `climax_play` | 126 | 1.0308 → **0.4387** | 53.17% → **82.54%** | 100.00% → **100.00%** | 0.9199 → 0.4317 | 100% |
| `level` | 90 | 1.9608 → **0.8085** | 6.67% → **63.33%** | 100.00% → **100.00%** | 1.9450 → 0.8548 | 100% |
| **总计** | **1,757** | **1.8097 → 0.4247** | **25.10% → 84.86%** | **38.82% → 94.93%** | **1.5190 → 0.5555** | **100%** |

- **攻击方式状态相关区分**：`attack_mode` 混淆矩阵 `front->front: 210`、`front->side: 9`、`side->front: 67`、`side->side: 27`（确实学到基于战力差的状态相关区分，非单一常类别预测）。

### 2. 能力遗忘与未覆盖动作压制审查（关键诚实发现）
- 在验证集 `main_action` 存在对应合法候选时，R45 BC 模型分配的类别概率均值为：
  - `main_play_char`：`0.8446`（范围 `0.1058–0.9999`）
  - `main_pass`：`0.3303`（范围 `0.0001–0.9997`）
  - **`main_move`：`0.0022`**（范围 `0.0000–0.1588`）
  - **`main_play_event`：`0.0021`**（范围 `0.0000–0.0521`）
  - **`main_use_act`：`0.0014`**（范围 `0.0000–0.0299`）
- **明确结论**：`ent_coef=0.05` 虽使 `main_action` 总体熵维持在 `0.8884`，但**未能阻止未被教师覆盖的三个动作大类（`move`/`play_event`/`use_act`）概率被压低至 `0.14%–0.22%`**，且 `attack_choice` 熵降至 `0.0644`。因此绝不可宣称熵正则自动保证了探索底线；进入 R46 PPO 时**必须引入显式探索恢复机制**（如采样期类别头温度/重中心化或混合先验探索），以重新激活 `move`/`play_event`/`use_act` 的探索。

---

## 五、独立留出种子自然对局评价（8 局 `seeds 459001–459008`，零重叠）

| 指标 | R44 冻结初始模型 | R45 冻结 BC 最佳模型 | 行为变化说明 |
|---|---:|---:|---|
| Layered-v2 准入 / 自然终局 | 8 / 8 | **8 / 8** | 100% 合法终局 |
| 60 步上限截断 | 0 / 8 | **0 / 8** | 零截断 |
| 对启发式胜局（仅 4 局趋势） | 0 / 4 | **1 / 4** | 首次对启发式自然取胜（样本小，不宣称统计显著胜率） |
| 对启发式平均回合数 | 13.00 | **10.50** | 节奏更接近正常对局 |
| **Self-play 平均回合数** | **40.50** | **10.75** | **-73.5%，彻底告别随机拖延局** |
| 学习席主阶段动作数 | 315 | **137** | 决策效率大幅提升 |
| 移动动作（占比） | 100 (31.8%) | **1 (0.7%)** | 印证 `main_move` 被压制，0 次 2步/3步+/重复循环 |
| 最大 `log_prob` 复算误差 | `4.77e-7` | **`1.01e-6`** | 远低于 `1e-5` |

---

## 六、全量回归测试结果与六项必答问题

### 回归测试结果
- `trainer/sim/test_engine.py`：**95 / 95** 通过（0 跳过）。
- 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**256 / 256** 通过（较 R44 的 252 新增 4 项：F1/F3/F4 测试 3 项 + `test_bc_pipeline.py` 1 项，0 失败，0 跳过）。
- `tools/verify_round42.py`：**12 / 12** 通过（`arena.update()` 继续抛出 `PermissionError`）。

### 六项必答问题明确回答
1. **HeuristicDriver 是否足以提供有效 BC 监督？** **足以提供冷启动监督，但不足以替代后续 RL**。它成功教会模型将验证 NLL 从 1.8097 降至 0.4247、将 Self-play 长度从 40.5 回合压缩至 10.75 回合，但因缺失 `move`/`play_event`/`use_act` 示范，只能作为冷启动起点。
2. **BC 是否真正改善了策略？** **是**。除验证集 NLL 与 Top-1（25.1% → 84.9%）大幅改善外，在完全独立的 8 局留出种子自然对局中，Self-play 回合数从 40.5 降至 10.75，对启发式首次取得自然胜局（1/4），证明模型真正学到了状态相关决策。
3. **是否发生多任务能力退化？** **在覆盖的 6 类决策上全部提升，但在未覆盖动作大类上出现明显概率压制**（`move`/`play_event`/`use_act` 均值降至 `0.14%–0.22%`，`attack_choice` 熵降至 `0.0644`），必须在 R46 PPO 采样前显式恢复探索。
4. **分层策略架构是否得到进一步验证？** **是**。在 420 步受控 BC 更新后，新架构梯度稳定、验证集类别准确率达 94.93%、16 局自然对局 100% 准入、0 截断且 `log_prob` 复算误差 $\le 1.01\times 10^{-6}$。
5. **新模型是否值得保留？** **是**。`r45_bc_best.pt` 独立隔离保存且完整可重载复算，应保留作为 R46 PPO 的冷启动起点（历史 `r19-test-v2.pt` 与 `r44_init_frozen.pt` 均完整保留）。
6. **是否具备申请 R46 首次 PPO 更新的条件？** **尚需先完成 2 项明确前置后才可正式触发首次 PPO 更新**：
   - ① 补齐 F2：`RLTransition` 增加 `candidates` 与 `card_ids` 字段并实现受控 PPO 更新器（含多席位奖励归属独立复核）；
   - ② 设计 R46 探索恢复机制（针对被 BC 压低至 ~0.2% 的 `move`/`play_event`/`use_act` 类别概率），并明确 ≥ 64 局/批的完整准入批次与独立冻结评估对手池。
