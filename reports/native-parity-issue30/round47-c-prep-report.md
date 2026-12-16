# WS-AI R47-C-Prep：PPO 工程修复、512 局新鲜自然数据采集与 R47-C 准入报告

- **日期**：2026-12-16
- **分支**：`feat/r47-c-prep`（基于 `feat/r47-critic-release-b3` @ `581a43a851a0a3ab7ef7f838d0a0b998e4ffb9aa`）
- **最终结论**：**`PASS`**（17/17 项验收标准全部通过，允许申请 R47-C；本轮零真实 `optimizer.step()`、未进入 R47-C、未推送远程）

## 一、三大 P1 工程修复与快照机制
- **P1-1**：`ppo_trainer.py` 新增 26 项必填正式 Checkpoint 元数据强校验与动态构建，移除硬编码 `["synthetic"]`，显式写入 `independent_critic_encoder`。
- **P1-2**：新增 `partition_actor_critic_params` / `build_dual_optimizers` / `validate_dual_optimizers`；`PPOUpdater.update()` 支持 Actor/Critic 双优化器、双路独立梯度裁剪、双 Scheduler 及 `BaseException` 全状态回滚。
- **P1-3**：补齐 `ratio_mean/min/max`、`explained_variance` 等 28 项监控指标与 10 项显式自动停止门禁。
- **更新前原子快照**：新增 `save_pre_update_snapshot` / `restore_pre_update_snapshot`，已在真实克隆上完成保存与逐 Tensor 重载验证（SHA256 `f6e7affc6c50747a6e1aad26bbd53e810f59313007bf8c553465f37defa78b03`）。

## 二、512 局全新平衡自然对局与 PPO Step-0 Dry-Run
- 种子 `4740001..4740512`（与历史 1,024 局 0 重叠，严禁触碰 192 局测试集），端到端耗时 `130.41s`
- `512/512` 正常终局、`512/512` Layered-v2 准入、`512/512` 确定性重放 PASS（`max_replay_logp_err = 1.431e-06`）
- `27213` 条转移全量校验：`max_rl_logp_err = 6.646e-08`，`max_rl_val_err = 0.0`，`max_gae_adv_err = 0.0`，`max_gae_ret_err = 0.0`
- 正式 Independent Critic 样本外复验：MC MSE **`0.355647`**，Pearson **`+0.642734`**，EV **`0.694173`**
- Step-0 Dry-Run：`ratio = [0.999999, 1.000001]`，`approx_kl = 0.0`，`clip_fraction = 0.0`，双路梯度零串扰，`all_finite = True`

## 三、回归与专项测试（49 / 49 PASS）
- `test_r47_c_prep.py`：9/9 PASS；`test_r47_b3_release.py`：10/10 PASS；`test_r47_collect.py`：5/5 PASS；`test_r46_ppo_pipeline.py`：13/13 PASS；`verify_round42.py`：12/12 PASS。
- 正式 `r45_bc_best.pt`、`r47_critic_independent_encoder.pt` 及 5 份历史 Checkpoint SHA256 全部零变化。
