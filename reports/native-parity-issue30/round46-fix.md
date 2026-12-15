# WS-AI R46-Fix 缺陷修复与封板报告

- **日期**：2026-12-15
- **分支**：`feat/ppo-pipeline-r46`（基线 R45 `2b96ec7aa368390be832fef0d995c663d4fd4c50`）
- **依据**：`reports/native-parity-issue30/round46-independent-review.md`
- **重要约束**：全程未执行真实 Critic Warm-up 或真实 PPO 更新，`arena.update()` 继续抛出 `PermissionError`，4 份真实 Checkpoint SHA256 零变动。

---

## 一、三项 P1 缺陷修复清单

| 缺陷编号 | 文件与位置 | 根因 | 修复措施 |
|---|---|---|---|
| **P1-A (`R46-F1`)** | `trainer/sim/rl_contract.py` (`RLTransition.from_dict`) | `d.get("behavior_log_prob", d["old_log_prob"])` 急切求值导致单别名时抛 `KeyError`；且缺失 `seat`/`category_mix_eps`/`policy_arch_version`/`episode_id`/`feature_schema_version` 时静默填默认值 | 改为显式必填校验 `_req(name)`，缺失任何关键字段立即抛 `ValueError`；显式处理 `behavior_log_prob`/`old_log_prob` 与 `value`/`old_value` 兼容别名并拒绝冲突或双缺失；校验类型与取值范围 |
| **P1-B (`R46-F2`)** | `trainer/sim/ppo_trainer.py` (`run_critic_warmup`, `PPOUpdater.update`) | 异常回滚仅恢复模型权重与 `requires_grad`，未恢复 Torch CPU/CUDA RNG、Python/NumPy RNG、外部 Optimizer 状态与更新计数 | 更新前完整快照模型权重、外部 Optimizer `state_dict`、`requires_grad`、Torch CPU/CUDA RNG、Python `random`、NumPy RNG 及 `total_updates_executed`；异常时全部回滚，验证后续随机序列与异常前预期比特级一致 |
| **P1-C (`R46-F3`)** | `trainer/sim/ppo_trainer.py` (`validate_update_inputs`) & `trainer/sim/rl_contract.py` (`recompute_trajectory_values_and_gae`) | `validate_update_inputs()` 丢弃了 `re_v`、未校验 `old_value` 与当前 Critic 一致性，可能静默接受 Critic Warm-up 前陈旧价值估计 | 在 `validate_update_inputs()` 强制校验 `abs(re_v - tr.value) <= 1e-5`（否则抛 `PPOUpdateGateError`）；新增 `recompute_trajectory_values_and_gae()` 供 Critic Warm-up 后显式重算价值与 GAE 并校验 Actor `behavior_log_prob` 不变 |

---

## 二、新增专项测试（`trainer/sim/test_r46_ppo_pipeline.py`）

新增 4 个综合测试方法（覆盖全部 7 项要求，共 8/8 通过）：
- `test_05_p1a_from_dict_rejects_missing_fields_and_alias_edge_cases`：缺失 9 个关键字段全部拒绝；仅 `behavior_log_prob` / 仅 `old_log_prob` 兼容通过；双缺失与别名冲突全部拒绝。
- `test_06_p1b_full_rollback_restores_torch_rng_optimizer_and_update_count`：step 0 已更新权重与外部 Adam 状态、step 1 注入 NaN 梯度触发回滚，验证模型权重、外部 Optimizer `state_dict`、更新计数、`torch.get_rng_state()` 及后续随机张量序列全部比特级一致。
- `test_07_p1c_old_value_and_critic_warmup_version_consistency`：验证篡改 `old_value` 被拒绝；验证 Critic Warm-up 后直接传入旧轨迹被拒绝；验证经 `recompute_trajectory_values_and_gae()` 显式刷新后精确通过校验（`max_old_value_err <= 1e-5`）。
- `test_08_kl_early_stop_triggers_and_preserves_valid_updates`：紧阈值 `target_kl=1e-5` 触发 `early_stopped_kl=True`，保留此前有效更新并提前终止剩余 mini-batch 与 epoch。

---

## 三、全量回归与四份真实 Checkpoint SHA256 核验

- `trainer/sim/test_engine.py`：**95 / 95 PASS**（0 失败，0 跳过）
- `trainer/sim/test_r46_ppo_pipeline.py`：**8 / 8 PASS**
- 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**264 / 264 PASS**（保留全部 260 项 + 新增 4 项，0 失败，0 跳过）
- `tools/verify_round42.py`：**12 / 12 PASS**
- 四份真实模型 SHA256 零变动：
  - `r19-test-v2.pt`：`fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`
  - `r44_init_frozen.pt`：`2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3`
  - `r45_bc_best.pt`：`2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe`
  - `r45_bc_final.pt`：`fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51`

---

## 四、九项必答问题明确结论

1. **三个 P1 缺陷是否全部修复？** **是**（P1-A `from_dict`、P1-B 完整回滚含 RNG/Optimizer、P1-C `old_value` 校验与显式重算全部修复）。
2. **RNG 是否实现完整异常回滚？** **是**（Torch CPU/CUDA、Python `random`、NumPy RNG 均在异常时恢复，且验证后续随机序列与异常前预期一致）。
3. **`old_value` 是否具备明确的版本一致性保证？** **是**（`validate_update_inputs` 校验 `abs(re_v - tr.value) <= 1e-5` 拒绝陈旧价值，且提供 `recompute_trajectory_values_and_gae` 供 Critic Warm-up 后显式刷新）。
4. **`RLTransition` 是否能够拒绝不完整数据？** **是**（缺失任何关键字段或别名冲突均明确抛出 `ValueError`）。
5. **KL 早停是否经过独立测试？** **是**（`test_08` 独立验证超 `target_kl` 提前终止并保留有效更新）。
6. **原有 260 项非更新测试是否全部保留并通过？** **是**（264/264 全绿）。
7. **四份真实模型是否保持 SHA256 不变？** **是**（4/4 逐字符一致）。
8. **R46 是否具备封板条件？** **是**（已全部验收通过并独立提交推送至 `feat/ppo-pipeline-r46`）。
9. **是否具备申请 R47 的条件？** **是**（等待独立复审批准后即可按 R46 独立审查建议的阶段 1 真实 Critic Warm-up → 阶段 2 首次 1 轮受控 PPO 更新方案启动 R47）。
