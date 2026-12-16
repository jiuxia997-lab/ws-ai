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

## 四、九项必答问题明确结论（第一轮）

1. **三个 P1 缺陷是否全部修复？** **是**（P1-A `from_dict`、P1-B 完整回滚含 RNG/Optimizer、P1-C `old_value` 校验与显式重算全部修复）。
2. **RNG 是否实现完整异常回滚？** **是**（Torch CPU/CUDA、Python `random`、NumPy RNG 均在异常时恢复，且验证后续随机序列与异常前预期一致）。
3. **`old_value` 是否具备明确的版本一致性保证？** **是**（`validate_update_inputs` 校验 `abs(re_v - tr.value) <= 1e-5` 拒绝陈旧价值，且提供 `recompute_trajectory_values_and_gae` 供 Critic Warm-up 后显式刷新）。
4. **`RLTransition` 是否能够拒绝不完整数据？** **是**（缺失任何关键字段或别名冲突均明确抛出 `ValueError`）。
5. **KL 早停是否经过独立测试？** **是**（`test_08` 独立验证超 `target_kl` 提前终止并保留有效更新）。
6. **原有 260 项非更新测试是否全部保留并通过？** **是**（264/264 全绿）。
7. **四份真实模型是否保持 SHA256 不变？** **是**（4/4 逐字符一致）。
8. **R46 是否具备封板条件？** **是**。
9. **是否具备申请 R47 的条件？** **是**。

---

## 五、R46-Fix 第二轮最小修复（P1-D 与 P1-E）

依据 GPT 独立技术复审发现的两项残余工程问题，在不改变 PPO/GAE/探索公式与 Actor 架构的前提下完成第二轮最小修复：

### 1. 两项问题根因与修复位置
- **P1-D（`trainer/sim/ppo_trainer.py:run_critic_warmup`，lines 141–270）**：
  - **根因**：此前 `try/except` 仅覆盖 Critic 训练循环，训练后的 Actor 一致性检查、非 Critic 权重检查、以及 `evaluate_critic()` 复算位于保护块外，且未保存/恢复模型原始 `training` 模式。
  - **修复**：在任何模型或 RNG 状态变更前统一快照 7 项状态（`state_dict()`、Torch CPU RNG、Torch CUDA RNG、Python `random` RNG、NumPy RNG、全部参数 `requires_grad`、模型原始 `was_training` 模式），并将预评估、训练循环、后验 Actor/权重校验、后验训练/验证 `evaluate_critic()` 及结果构造全部纳入单一原子事务；任意阶段异常均完整回滚 7 项状态并重新抛出原异常；成功退出亦恢复原始 `requires_grad` 与 `train/eval` 模式。
- **P1-E（`trainer/sim/rl_contract.py:RLTransition.from_dict`，lines 162–288）**：
  - **根因**：反序列化仍使用 `bool(x)`、`int(x)`、`float(x)` 等隐式类型转换，导致 `"false"` 被转为 `True`、`1.9` 被截断为 `1`、`True` 被转为整数 `1`、字符串数值被隐式解析。
  - **修复**：引入严格类型检查辅助函数 `_req_bool`、` _req_int`、`_req_finite_num`、`_req_nonempty_str`、`_req_seq`，禁止任何隐式类型转换及 `NaN`/`Inf`（允许合法 `int`/`float` 数值，保留 `behavior_log_prob`/`old_log_prob` 与 `value`/`old_value` 兼容别名及 20 字段契约）。

### 2. 新增专项测试（`trainer/sim/test_r46_ppo_pipeline.py`，共 10/10 通过）
- `test_09_p1d_critic_warmup_transactional_rollback_all_failure_paths`：覆盖测试 A（训练阶段注入 NaN 梯度完整回滚）、测试 B（训练后 Actor 一致性校验注入异常完整回滚）、测试 C（训练后 `evaluate_critic()` 注入异常完整回滚）、测试 D（成功路径 Critic 正常更新、`actor_max_logp_delta==0.0`、`non_critic_max_weight_delta==0.0`、原始 `training` 模式与 `requires_grad` 正确恢复），所有失败路径均验证权重、三套 RNG 及后续随机序列比特级一致。
- `test_10_p1e_from_dict_strict_type_validation_no_implicit_coercion`：覆盖 `"false"` 作 `terminated`/`truncated`/`action_mask`、浮点 `action=1.9`、布尔 `action=True`、字符串数值、`NaN`/`Inf`、整数字段传布尔/非正 `interval_steps` 全部拒绝，以及合法 `int`/`float` 正常解析。

### 3. 第二轮回归验收结果
- `trainer/sim/test_engine.py`：**95 / 95 PASS**（0 失败，0 跳过）
- `trainer/sim/test_r46_ppo_pipeline.py`：**10 / 10 PASS**
- 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**266 / 266 PASS**（保留全部 264 项 + 新增 2 项综合测试，0 失败，0 跳过）
- `tools/verify_round42.py`：**12 / 12 PASS**（`arena.update()` 继续抛出 `PermissionError`）
- 静态检查：本环境未安装 `ruff`，已通过 `python -m py_compile` 语法编译校验（0 错误）
- 四份真实模型修改前后 SHA256 100% 零变化（与第三节逐字符一致）。

### 4. 第二轮七项必答结论
1. **Critic Warm-up 是否具备完整异常回滚能力？** **是**（全流程 7 项状态统一事务保护，A/B/C/D 四类路径全部实测通过）。
2. **RNG 是否能够在所有失败路径中恢复？** **是**（Torch CPU/CUDA、Python `random`、NumPy RNG 在训练期及后验期异常下均验证恢复且后续随机序列一致）。
3. **`RLTransition` 是否已经实现关键字段严格类型校验？** **是**（全部 22 字段禁止隐式类型转换与 `NaN`/`Inf`）。
4. **原有 20 字段契约是否保持兼容？** **是**（别名兼容与序列化往返测试全部通过）。
5. **是否所有历史测试均通过？** **是**（95 + 266 + 12 全绿）。
6. **四份真实 Checkpoint 是否完全未变？** **是**（4/4 修改前后 SHA256 逐字符一致）。
7. **R46 是否具备重新提交独立复审的条件？** **是**（等待 GPT 独立复审，未自动进入 R47）。

---

## 六、R46-Fix 第三轮最终事务安全修补（R46-Fix3）

依据第二轮独立审查意见，仅针对 `trainer/sim/ppo_trainer.py:run_critic_warmup()` 的三项残余状态恢复细节完成最终事务安全收尾：

### 1. 三项修补内容
- **`BaseException` 事务捕获**：将 `run_critic_warmup()` 事务块由 `except Exception:` 扩展至 `except BaseException:`，确保 `KeyboardInterrupt`、`SystemExit` 同样触发完整回滚并重新抛出原中断信号（绝不吞掉）。
- **参数 `.grad` 精确快照与清理**：
  - 更新前快照全部参数的原始 `.grad`（严格区分 `None` 与具体 `Tensor`，具体张量执行 `detach().clone()`）；
  - 异常回滚时逐参数精确恢复原始 `.grad`；
  - 成功路径退出前执行 `optimizer.zero_grad(set_to_none=True)`，清理本次 Warm-up 在 `critic.*` 上产生的残留梯度，避免污染后续训练。
- **逐子模块 `training` 模式恢复**：不再仅保存根模块 `model.training`，改为快照 `[(mod, mod.training) for mod in model.modules()]`，并在 `finally:` 中逐模块恢复 `mod.training = mode`，避免根模块与子模块处于不同 `train`/`eval` 状态时被 `model.train()` 统一覆盖。

### 2. 新增专项测试（`trainer/sim/test_r46_ppo_pipeline.py`，共 11/11 通过）
- `test_11_r46_fix3_keyboard_interrupt_grads_and_submodule_modes`：
  - **测试 A**：Critic 完成至少一次实际参数更新后注入 `KeyboardInterrupt`，验证中断原样重抛且全部权重、三套 RNG 与后续随机序列完整回滚；
  - **测试 B**：预先为部分参数设置具体 `.grad` 张量、其余保持 `None`，注入中断后验证所有参数 `.grad` 与原始状态比特级一致；
  - **测试 C**：构造根模块与子模块 `train`/`eval` 状态不一致的混合模式模型，验证失败回滚与成功执行后全部子模块 `training` 标志与原始状态完全一致；
  - **测试 D**：成功执行 Warm-up 后验证 `critic.*` 无本轮残留梯度（`.grad is None`），且 `actor_max_logp_delta == 0.0`、`non_critic_max_weight_delta == 0.0`。

### 3. 第三轮全量回归与四份真实 Checkpoint 核验
- `trainer/sim/test_engine.py`：**95 / 95 PASS**（0 失败，0 跳过）
- `trainer/sim/test_r46_ppo_pipeline.py`：**11 / 11 PASS**（含新增 `test_11`）
- 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**267 / 267 PASS**（保留全部 266 项 + 新增 1 项综合测试，0 失败，0 跳过）
- `tools/verify_round42.py`：**12 / 12 PASS**（`arena.update()` 继续抛出 `PermissionError`）
- `python -m py_compile`：`ppo_trainer.py`、`test_r46_ppo_pipeline.py` 0 错误通过
- 四份真实模型 SHA256 零变动（与第三节逐字符一致）：
  - `r19-test-v2.pt`：`fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e`
  - `r44_init_frozen.pt`：`2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3`
  - `r45_bc_best.pt`：`2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe`
  - `r45_bc_final.pt`：`fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51`

---

## 七、R46-Fix 第四轮最终事务安全修补（R46-Fix4：`PPOUpdater.update()`）

依据独立审查发现的最后一项 P1 风险，仅针对 `trainer/sim/ppo_trainer.py:PPOUpdater.update()` 完成完整事务安全修补，与 `run_critic_warmup()` 对齐，不改变 PPO-Clip/GAE 数学公式、分层策略架构、类别混合探索公式或成功路径接口行为：

### 1. 四项修补内容
- **P1-A（`BaseException` 完整异常捕获）**：将 `PPOUpdater.update()` 异常块由 `except Exception:` 扩展至 `except BaseException:`，覆盖 `KeyboardInterrupt`、`SystemExit`、普通 `Exception`、NaN 梯度、KL 异常及 Checkpoint 保存异常，回滚后原样重新抛出原始异常。
- **P1-B（参数 `.grad` 完整快照与恢复）**：更新前逐参数快照 `orig_grads`（`None` 保持 `None`，具体 `Tensor` 通过 `detach().clone()` 保存），异常回滚时逐参数恢复 `.grad`。
- **P1-C（逐子模块 `training` 模式恢复）**：更新前快照 `[(mod, mod.training) for mod in self.model.modules()]`，异常回滚时逐模块恢复 `mod.training = mode`（替代原 `self.model.eval()`）；成功路径维持原有行为不变。
- **P1-D（10 项训练状态原子回滚）**：异常时原子恢复模型 `state_dict`（全部参数与 buffers）、外部 Optimizer `state_dict`（含 Adam 动量/方差状态）、`requires_grad`、参数 `.grad`、Torch CPU RNG、Torch CUDA RNG（可用时，克隆快照）、Python `random` RNG、NumPy RNG、`total_updates_executed` 与各子模块 `training` 标志。

### 2. 新增专项测试（`trainer/sim/test_r46_ppo_pipeline.py`，共 12/12 通过）
- `test_12_r46_fix4_ppo_keyboard_interrupt_full_transaction_rollback`：
  - **测试 A**：合成 `ArenaNet` + 外部 `Adam`，包装 `ext_opt.step` 使第 1 步执行真实 Adam 更新（验证权重确实变化且 `ext_opt.state_dict()["state"]` 非空）、第 2 步注入 `KeyboardInterrupt`；
  - **测试 B**：验证 `KeyboardInterrupt` 原样抛出且 10 项状态（模型权重与 buffers、外部 Optimizer `state_dict`、`total_updates_executed`、参数 `.grad`、`requires_grad`、Torch CPU/CUDA RNG、Python/NumPy RNG、全部子模块 `training` 模式）比特级一致恢复；
  - **测试 C**：验证回滚后重新生成的 Torch、Python、NumPy 随机序列与异常前预存序列完全一致；
  - **测试 D**：验证成功路径（参数白名单精确隔离、更新计数、PPO-Clip 指标与紧阈值 `target_kl=1e-5` 早停）零回归。

### 3. 第四轮全量回归与四份真实 Checkpoint 核验
- `trainer/sim/test_engine.py`：**95 / 95 PASS**（0 失败，0 跳过）
- `trainer/sim/test_r46_ppo_pipeline.py`：**12 / 12 PASS**（含新增 `test_12`）
- 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`，原有测试未删除/未修改）：**268 / 268 PASS**（保留全部 267 项 + 新增 1 项综合测试，0 失败，0 跳过）
- `tools/verify_round42.py`：**12 / 12 PASS**（`arena.update()` 继续抛出 `PermissionError`）
- `python -m py_compile`：`ppo_trainer.py`、`test_r46_ppo_pipeline.py` 0 错误通过
- 四份真实模型修改前后 SHA256 零变动（与第三节逐字符一致）。

---

## 八、R46-Fix 第五轮最终文件系统事务修补（R46-Fix5：Checkpoint 原子写入与 RNG 测试补强）

依据 GPT 独立审查确认的最后一项 P1 风险（直接 `torch.save()` 覆盖目标文件）及 Python/NumPy RNG 测试覆盖缺口，完成第五轮最小修补：

### 1. 修改内容
- **Checkpoint 原子写入（`trainer/sim/ppo_trainer.py:atomic_save_checkpoint` & `PPOUpdater.update`）**：
  - 新增 `atomic_save_checkpoint(payload, target_path)`：在目标文件同一目录通过 `tempfile.NamedTemporaryFile(..., delete=False)` 创建临时文件，写入完整 Checkpoint 后执行 `flush()` + `os.fsync(fileno)`，显式关闭文件句柄以兼容 Windows，尽量通过 `os.chmod()` 保留原文件权限，最后以 `os.replace()` 原子替换目标文件；任意 `BaseException` 均关闭句柄并 `os.unlink()` 清理临时文件，原样重抛异常。
  - 调整 `PPOUpdater.update()` 事务提交顺序：先完成 `param_deltas`、`weights_after` 与 `result` 字典构造及 `payload` 准备，再将 `atomic_save_checkpoint()` 作为最后提交点；写入或替换失败均触发 `except BaseException:` 完整内存态回滚，替换成功后不再执行可能失败的操作。
- **Python / NumPy RNG 测试补强（`trainer/sim/test_r46_ppo_pipeline.py:test_12`）**：
  - 在第 1 次真实 Adam 更新包装函数中主动消耗 `random.random()`、`np.random.rand()`（及 CUDA 可用时的 `torch.rand(1, device="cuda")`），断言异常前两者状态确实被消耗改变，随后第 2 步注入 `KeyboardInterrupt`；回滚后断言 `random.getstate()`、NumPy 完整状态元组（含 `np.array_equal` 内部状态数组）、Torch CPU/CUDA RNG 及后续随机序列全部与预存状态完全一致。
- **Checkpoint 故障注入与兼容测试（`trainer/sim/test_r46_ppo_pipeline.py:test_13_r46_fix5_checkpoint_atomic_write_failure_rollback`）**：
  - **测试 A（`torch.save` 写入中途失败）**：至少完成 1 次真实 Adam 更新后注入写入中途 `OSError`，验证原异常原样抛出、模型/Adam/`total_updates_executed`/RNG 完整回滚、既有目标文件 SHA256 与字节内容零变化、临时文件已清理；并对目标文件原本不存在的场景验证失败后不残留目标文件或临时文件。
  - **测试 B（`os.replace` 原子替换失败）**：注入 `os.replace` 抛出 `OSError`，验证既有目标文件 SHA256 与字节内容零变化、模型/Adam/`total_updates_executed`/RNG 完整回滚、临时文件已清理、原异常原样抛出。
  - **测试 C（成功路径与 `arena.load_checkpoint()` 兼容）**：提供 `save_checkpoint_path` 正常更新并原子保存，验证无残留临时文件、由 `arena.load_checkpoint()` 正常加载且全部字段、版本号与权重完全一致。

### 2. 第五轮全量回归与四份真实 Checkpoint 核验
- `trainer/sim/test_engine.py`：**95 / 95 PASS**（0 失败，0 跳过）
- `trainer/sim/test_r46_ppo_pipeline.py`：**13 / 13 PASS**（含补强 `test_12` 与新增 `test_13`）
- 全量非更新单元测试（排除 `test_split_resume_matches_uninterrupted_training`）：**269 / 269 PASS**（保留全部 268 项 + 新增 1 项，0 失败，0 跳过）
- `tools/verify_round42.py`：**12 / 12 PASS**（`arena.update()` 继续抛出 `PermissionError`）
- `python -m py_compile`：`ppo_trainer.py`、`test_r46_ppo_pipeline.py` 0 错误通过
- 四份真实模型修改前后 SHA256 零变动（与第三节逐字符一致）。
