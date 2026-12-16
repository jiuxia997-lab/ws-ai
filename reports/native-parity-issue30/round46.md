# WS-AI R46 开发与合成验证报告：探索恢复、Critic Warm-up 与 PPO-Clip + GAE 更新管道

- **日期**：2026-12-15
- **开发分支**：`feat/ppo-pipeline-r46`（自已封板 R45 提交 `2b96ec7aa368390be832fef0d995c663d4fd4c50` 创建）
- **R45 封板分支**：`feat/bc-cold-start-r45`（已同步远程 `origin/feat/bc-cold-start-r45`，SHA `2b96ec7aa368390be832fef0d995c663d4fd4c50`）
- **历史与项目模型保护（全程零改动，0 次真实模型参数更新）**：
  - `r19-test-v2.pt`：`fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`
  - `r44_init_frozen.pt`：`2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3`
  - `r45_bc_best.pt`：`2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe`
  - `r45_bc_final.pt`：`fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51`
- **审计包**：`D:\temp\ws-d11-native-9bfda18\r46\R46-audit.zip`
- **重要边界**：本轮仅完成 PPO 管道开发与**隔离临时合成模型测试**；未对任何真实项目模型执行 Critic Warm-up 或 PPO 更新，`arena.update()` 继续抛出 `PermissionError`。

---

## 一、R45 基线封板与修改文件清单

1. **Git 封板**：将 R45 新增文件（`bc_pipeline.py`、`test_bc_pipeline.py`、`tools/r45_bc_experiment.py`、`round45.md`、`round45-independent-review.md`）正式提交为 `2b96ec7aa368390be832fef0d995c663d4fd4c50` 并推送至 `origin/feat/bc-cold-start-r45`（本地与远程 SHA 精确一致，非强制推送，`stash@{0}` 保留，`main` 未动）；随后创建 `feat/ppo-pipeline-r46`。
2. **R46 修改与新增文件**：
   - 修改 `trainer/sim/arena.py`：在 `hierarchical_log_probs`、`ArenaNet.policy_distribution`、`ArenaDriver` 实现可微合法类别均匀混合 $\pi_{\text{mix}}(c|s)=(1-\epsilon)\pi_\theta(c|s)+\epsilon U_{\text{legal}}(c|s)$（默认 `category_mix_eps=0.0` 完全向后兼容，`flat_v1` 显式拒绝 `>0`）。
   - 修改 `trainer/sim/training_gate.py`：在 `layered_v2_job`、`collect_layered_v2`、`choose`、`verify_layered_v2` 全链路记录并复算 `category_mix_eps`。
   - 修改 `trainer/sim/rl_contract.py`：升级 `RLTransition` 至完整 20 字段独立契约（补齐 `candidates`、`card_ids`、`menu`、`category_mix_eps`、`episode_id`、`seat`、`feature_schema_version`、`policy_arch_version`），新增 `to_dict`/`from_dict` 序列化往返与 `recompute_transition_log_prob()`、`policy_version_tag()`。
   - 新增 `trainer/sim/ppo_trainer.py`：实现 `run_critic_warmup()`、`evaluate_critic()`、`PPOConfig`、`PPOUpdateGateError` 与 `PPOUpdater`（13 项安全门禁、类别熵与完整动作熵显式分离、KL 早停、参数白名单、自动回滚、v4 Checkpoint 读写）。
   - 新增 `trainer/sim/test_r46_ppo_pipeline.py`：覆盖 P1-A、P1-B、P1-C 与隔离合成 PPO 更新/回滚/门禁测试。

---

## 二、三大 P1 修复与 PPO 管道验证证据

### 1. P1-A：可微合法类别均匀混合探索（`category_mix_eps`）
- **数学定义**：仅对 `cat_mask == True` 的合法活跃类别执行 $\pi_{\text{mix}}(c|s)=(1-\epsilon)\pi_\theta(c|s)+\epsilon U_{\text{legal}}(c|s)$，完整动作概率为 $\pi(a|s)=\pi_{\text{mix}}(c|s)\pi_\theta(a|c,s)$；空类别保持严格 `0.0`，通过 `safe_for_log = torch.where(cat_mask, mixed_probs.clamp_min(1e-12), 1.0)` 保证反向梯度零 `NaN`。
- **对冻结 `r45_bc_best.pt` + R45 验证集的只读离线复算（$\epsilon = 0.10$）**：
  - Val Top-1 = `0.8486`、Val CatAcc = `0.9493`（**零精度损失**）；
  - `main_move`：`0.0022 → 0.0328`（`min = 0.0200`）；
  - `main_play_event`：`0.0021 → 0.0261`（`min = 0.0201`）；
  - `main_use_act`：`0.0014 → 0.0272`（`min = 0.0200`）；
  - Layered-v2 确定性重放（`category_mix_eps=0.10`）通过，`log_prob` 复算误差 $\le 10^{-5}$。

### 2. P1-B：隔离 Critic Warm-up 机制（`ppo_trainer.py:run_critic_warmup`）
- 严格冻结 `state_encoder` 与全部 Actor 模块（`requires_grad=False`），仅训练 `model.critic.*` 专属线性层，并在训练前后对探测批次强制校验 `actor_max_logp_delta == 0.0` 与 `non_critic_max_weight_delta == 0.0`（否则自动回滚并抛错）。
- **合成临时模型验证结果**（绝非真实学习成绩）：合成验证集 Value MSE 从 `0.8215 → 0.2011`，Pearson 相关系数 `> 0.5`，**Actor 输出最大变化严格为 `0.0`**。

### 3. P1-C：完整 20 字段独立 `RLTransition`（`rl_contract.py`）
- 补齐 `candidates`、`card_ids`、`menu`、`category_mix_eps` 等全部 20 字段，支持 `to_dict`/`from_dict` 无损序列化。
- **真实冻结 `R44-H1.json` 只读独立复算**：直接从 `RLTransition` 脱离原始 JSON 独立重算 `behavior_log_prob`（50 条转移），最大误差 **`5.67e-08`**（远低于 `1e-5`）。

### 4. 隔离 PPO-Clip + GAE 更新器与安全门禁（`ppo_trainer.py:PPOUpdater`）
- **13 项安全门禁**：策略版本（含 `category_mix_eps`）、特征版本、架构版本、候选与 Mask 一致性、`behavior_log_prob` 复算 $\le 10^{-5}$、零非法动作、零截断轨迹、最低对局数（默认 64）、参数白名单、有限梯度、KL 早停、最大更新预算、失败自动回滚。
- **合成验证**：验证了 NaN 梯度注入后自动回滚至精确原权重、预算超限自动回滚、错误 `category_mix_eps` / 不足 `min_episodes` 拒绝、参数白名单精确隔离（非白名单参数变化严格 `0.0`）、`action_entropy` 与 `category_entropy` 分离记录、以及 v4 Checkpoint 保存/重载一致性。

---

## 三、全量回归测试结果

| 测试项目 | 结果 | 说明 |
|---|---:|---|
| 正式规则测试 `trainer/sim/test_engine.py` | **95 / 95** | 0 失败，0 跳过 |
| 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`） | **268 / 268** | 含 R46-Fix 四轮新增测试（`test_r46_ppo_pipeline.py` 共 12 项），0 失败，0 跳过 |
| Layered-v2 门禁验证 `tools/verify_round42.py` | **12 / 12** | `arena.update()` 继续抛出 `PermissionError` |
| 真实项目 Checkpoint SHA256 校验 | **4 / 4 不变** | `r19`、`r44_init`、`r45_bc_best`、`r45_bc_final` 零变动 |

> **R46-Fix 补充说明**：已完成四轮最小修复——第一轮修复 P1-A/B/C，第二轮修复 P1-D（`run_critic_warmup` 全流程原子回滚）与 P1-E（`RLTransition.from_dict` 严格类型校验），第三轮修复 `run_critic_warmup` 的 `BaseException` 回滚/参数 `.grad`/逐子模块模式，第四轮将同等 `BaseException` 与 10 项状态原子回滚补齐至 `PPOUpdater.update()`，详见 `reports/native-parity-issue30/round46-fix.md`。

---

## 四、十二项必答问题明确回答

1. **探索恢复机制是否数学正确？** **是**。严格在合法活跃类别子集上混合，非法类别与空类别概率严格为 `0.0`，完整动作概率和为 `1.0`，反向梯度零 `NaN`。
2. **是否解决 R45 未覆盖类别的概率压制？** **是**。$\epsilon=0.10$ 将 `main_move`/`main_play_event`/`main_use_act` 均值从 `0.0014–0.0022` 提升至 `0.0261–0.0328`（严格下界 $\ge 0.0200$），同时保持 R45 验证集 Top-1 `0.8486` 零损失。
3. **混合策略与 PPO importance ratio 是否一致？** **是**。采样 `behavior_log_prob` 与 PPO 更新 `new_log_prob` 使用同一 `category_mix_eps` 的 `policy_distribution()`，且 `category_mix_eps` 纳入 `policy_version` 与更新门禁校验。
4. **Critic Warm-up 是否能够独立完成？** **是**。在合成临时模型上独立完成且 Value MSE 显著下降（`0.8215 → 0.2011`）。
5. **Actor 是否得到严格保护？** **是**。Critic Warm-up 强制冻结 `state_encoder` 与全部 Actor 模块，实测 `actor_max_logp_delta == 0.0`、`non_critic_max_weight_delta == 0.0`。
6. **RLTransition 是否完整？** **是**。全部 20 字段齐备、支持序列化往返，脱离原始 JSON 在 `R44-H1` 上独立复算 `log_prob` 最大误差 `5.67e-08`。
7. **PPO-Clip 是否真正实现？** **是**。`PPOUpdater` 实现完整 mini-batch 多 epoch PPO-Clip、Value Loss、分离的动作/类别熵、KL 早停、梯度裁剪、预算上限与自动回滚。
8. **GAE 是否通过独立复算？** **是**。`compute_gae` 与 `validate_ppo_batch` 通过标量手算与环境步/决策步双折扣模式复验。
9. **合成数据更新是否安全？** **是**。仅在临时内存模型上运行，4 份真实 Checkpoint SHA256 零变动。
10. **更新失败是否能够回滚？** **是**。注入 NaN 梯度与预算超限均触发 `PPOUpdateGateError` 并自动恢复精确原权重。
11. **正式训练入口是否仍然保持关闭？** **是**。`arena.update()` 继续抛出 `PermissionError("parameter updates disabled")`。
12. **是否具备申请首次真实 PPO 更新的条件？** **具备提交独立技术审查并申请 R47 首次受控真实 PPO 更新的条件**（尚存的工程风险：在真实冻结 `r45_bc_best.pt` 上仅凭冻结 `state_encoder` 做 Critic Warm-up 时，若线性 Critic 拟合能力受限，R47 需先检查真实 64 局终局回报上的 Critic 校准度再决定是否解锁共享编码器或增加独立 Critic 编码器）。
