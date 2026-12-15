# WS-AI R46 独立技术审查与 R47 PPO 准入评估报告

- **审查日期**：2026-12-15
- **审查方式**：严格只读独立审查与对抗复验（0 次源码/配置修改、0 次真实 Critic Warm-up、0 次真实 PPO 更新、0 次 Git 提交/推送、4 份真实 Checkpoint 零改动）
- **审查对象**：分支 `feat/ppo-pipeline-r46`（基线 `2b96ec7aa368390be832fef0d995c663d4fd4c50`）、报告 `reports/native-parity-issue30/round46.md`、审计包 `D:\temp\ws-d11-native-9bfda18\r46\R46-audit.zip`
- **总体裁决**：**PARTIAL（核心数学与架构实现 PASS；独立对抗复验捕获 3 项 P1 工程缺陷——`RLTransition.from_dict` 缺失字段静默默认与 `KeyError` Bug、异常回滚未恢复 `torch` RNG 状态、`validate_update_inputs` 未校验 `old_value` 一致性。须在 R47 执行首次真实 PPO 更新前完成这 3 项最小修补并封板 R46）**

---

## 一、Git 与版本核验 — **PARTIAL**

| 检查项 | 独立核验结果 | 判定 |
|---|---|---|
| R45 封板与远程同步 | `origin/feat/bc-cold-start-r45` = `2b96ec7aa368390be832fef0d995c663d4fd4c50`，与本地 HEAD 完全一致 | **PASS** |
| R46 分支与工作区 | `feat/ppo-pipeline-r46` 基于 `2b96ec7` 创建；当前有 3 个已修改文件 + 3 个未跟踪文件，**尚未提交/推送**（符合停止审查要求） | **PARTIAL** |
| `stash` 与 `main` 保护 | `stash@{0}` 完整保留；`main` 未修改 | **PASS** |
| 4 份真实 Checkpoint SHA256 | `r19-test-v2.pt` (`fc643dce...`)、`r44_init_frozen.pt` (`2c35e334...`)、`r45_bc_best.pt` (`2911dc1f...`)、`r45_bc_final.pt` (`fbd92a08...`) 全部与 R45/R46 原始记录逐字符一致 | **PASS** |
| `R46-audit.zip` 完整性 | 大小 `5,735 bytes`、SHA256 `ba19af5f03b039eca2617915b45af343ce7f102e5d1ad38fa03877212b9f3bc3`、`testzip() = None`（仅含 2 个文件：`r46_verification_evidence.json` 与 `reports/round46.md`，已直接审查 Git 工作区全部源码） | **PASS** |

---

## 二、R46 实际审查文件清单

- 修改源码：`trainer/sim/arena.py`、`trainer/sim/rl_contract.py`、`trainer/sim/training_gate.py`
- 新增源码与测试：`trainer/sim/ppo_trainer.py`、`trainer/sim/test_r46_ppo_pipeline.py`
- 交付与证据：`reports/native-parity-issue30/round46.md`、`D:\temp\ws-d11-native-9bfda18\r46\r46_verification_evidence.json`、`R46-audit.zip`

---

## 三、合法类别混合探索与完整动作概率复算 — **PASS**

逐行核查 `arena.py:hierarchical_log_probs`、`ArenaNet.policy_distribution`、`ArenaDriver` 与 `training_gate.py`：
1. **概率正确性**：
   - `cat_mask` 由 `scatter_add_` 构造，空类别与非法动作不参与 $U_{\text{legal}}(c|s)$ 混合且保持严格 `0.0` 概率；合法类别满足 $\pi_{\text{mix}}(c|s)=(1-\epsilon)\pi_\theta(c|s)+\epsilon U_{\text{legal}}(c|s)$，具备严格数学下界 $\ge \epsilon / |\mathcal{C}_{\text{legal}}(s)|$。
   - 完整动作概率严格满足 $\pi(a|s)=\pi_{\text{mix}}(c|s)\pi_\theta(a|c,s)$，合法候选概率和为 `1.0`；`safe_for_log` 防御避免了反向传播中 `0 * inf = NaN`。
2. **PPO 概率一致性（P0 级核查）**：
   - 采样（`ArenaDriver.answer`）、记录（`training_gate.choose`）、验证（`verify_layered_v2`）、独立复算（`recompute_transition_log_prob`）与 PPO 更新（`PPOUpdater.update`）**五处全部调用同一 `model.policy_distribution(..., category_mix_eps=eps)`**，且 `category_mix_eps` 已纳入 `policy_version_tag` 与 `PPOUpdater.validate_update_inputs` 强制校验，不存在采样与更新分布错配。

---

## 四、Critic Warm-up 审查 — **PASS（机制已验证，真实模型尚未具备训练资格）**

- **隔离机制核查（`ppo_trainer.py:run_critic_warmup`）**：
  - 严格将所有非 `critic.*` 参数（含 `state_encoder` 与全部 Actor 模块）置 `requires_grad=False`，优化器仅绑定 `critic_params`，并在预计算 `encoded_states = model.state_encoder(all_states).detach()` 后仅训练 `model.critic`。
  - 前后强制校验 `actor_max_logp_delta == 0.0` 与 `non_critic_max_weight_delta == 0.0`（否则自动回滚并抛错）；`finally:` 恢复 `requires_grad`。
- **明确界定**：R46 的 `run_critic_warmup` 是**已经通过合成验证的安全机制**，但真实 `r45_bc_best.pt` 的 Critic（相关性 `0.2530`、MSE `0.9762`）**尚未经过真实轨迹校准，目前尚不具备直接用于真实 GAE 的资格**；R47 必须先用真实 64+ 局完整自然终局回报在独立 Critic 验证集上验收 Critic Warm-up 效果后，才可解锁 Actor PPO 更新。

---

## 五、20 字段 `RLTransition` 审查 — **PARTIAL（捕获 P1 缺陷 R46-F1）**

- **通过部分**：20 字段完整（含 `candidates`、`card_ids`、`menu`、`category_mix_eps`），候选顺序与 Mask 完整保存，脱离原始 JSON 在 `R44-H1` 上独立复算 `behavior_log_prob` 最大误差 `5.67e-08`（$\le 10^{-5}$），且重放严格使用存储的原始 `candidates` 而非重新枚举。
- **捕获的 P1 缺陷（R46-F1）**：
  1. `rl_contract.py:168-169`：`d.get("behavior_log_prob", d["old_log_prob"])` 与 `d.get("value", d["old_value"])` 因 Python 急切求值，当字典仅含 `behavior_log_prob` 而不含 `old_log_prob` 时会直接抛出 `KeyError`（已实测复现）。
  2. `rl_contract.py:178-184`：`from_dict()` 对缺失的 `episode_id`、`seat`、`feature_schema_version`、`policy_arch_version`、`category_mix_eps` **静默填入默认值**（已实测复现：`seat=1, eps=0.0, arch='hierarchical_v1', ep=''`），违背“不允许缺失字段静默默认”的严格反序列化要求。
  - **最小修复方案（~12 行）**：改为显式索引必填字段，缺失即抛 `KeyError`/`ValueError`，并用 `d["behavior_log_prob"] if "behavior_log_prob" in d else d["old_log_prob"]`。

---

## 六、GAE、PPO-Clip、Entropy 与 KL 独立数学复算 — **PASS**

1. **GAE 独立标量手算（7 种场景全通过）**：
   - 1 步终局（`+1`）、2 步终局（`-1`）、多步轨迹、多席位正负回报、非终局无 bootstrap 边界（正确抛 `ValueError`）、非法截断（正确抛 `ValueError`）全部精确吻合（误差 `< 1e-6`）。
2. **PPO-Clip 独立标量手算与梯度归零复核**：
   - 构造正优势超上限（`adv=+2, ratio=1.5 > 1.2`）、负优势超下限（`adv=-2, ratio=0.5 < 0.8`）与未截断项（`adv=+1, ratio=1.1`）：
   - 实测 `policy_loss = -0.633333`（手算 `-0.633333`），且被截断的前两项梯度**精确为 `0.0`**（`grads = [0.0, 0.0, -0.366667]`）。
3. **Shannon 熵链式法则独立复算**：
   - 在 `category_mix_eps=0.10` 下独立验证 $H(A|S) = H(C|S) + \sum_c P_{\text{mix}}(c|S) H(A|C=c, S)$，3 组混合批次最大误差 **`6.781e-08`**；`ppo_trainer.py` 明确分离记录 `action_entropy` 与 `category_entropy`。
4. **KL 早停核查**：`approx_kl = mean((ratio - 1) - log_ratio)` 在 `optimizer.step()` 前校验，超 `target_kl` 即刻跳出当前 mini-batch 与外层 epoch 循环，保留此前有效更新。

---

## 七、参数更新安全与异常回滚审查 — **PARTIAL（捕获 P1 缺陷 R46-F2 与 R46-F3）**

- **已验证通过**：模型权重（Actor + Critic + 共享编码器）精确回滚、`requires_grad` 正确恢复、无残留半成品 Checkpoint、参数白名单与预算上限生效、`arena.update()` 仍抛出 `PermissionError`。
- **捕获的 P1 缺陷（R46-F2 — 异常回滚未恢复 RNG 状态）**：
  - 独立对抗测试证实：在注入 NaN 梯度触发回滚后，`weights_restored = True`、`requires_grad_restored = True`，但 **`torch_rng_restored = False`**（`PPOUpdater.update()` 与 `run_critic_warmup()` 调用 `torch.manual_seed(cfg.seed)` 后未在回滚时恢复原 `torch.get_rng_state()`）。
  - **最小修复方案（~4 行）**：在 `update()` 与 `run_critic_warmup()` 入口保存 `saved_rng = torch.get_rng_state()`，在异常回滚时恢复 `torch.set_rng_state(saved_rng)`。
- **捕获的 P1 缺陷（R46-F3 — `validate_update_inputs` 未校验 `old_value` 一致性）**：
  - `ppo_trainer.py:validate_update_inputs` 仅校验 `behavior_log_prob` 复算误差 $\le 10^{-5}$，丢弃了 `recompute_transition_log_prob` 返回的 `re_v`。若轨迹在 Critic Warm-up 前采集而未用预热后的 Critic 重算 `old_value` 与 GAE，会导致陈旧价值估计混入更新。
  - **最小修复方案（~3 行）**：在 `validate_update_inputs` 同步校验 `abs(re_v - tr.value) <= 1e-5`（确保采集/重算所用 Critic 与当前模型完全一致）。

---

## 八、测试独立复验结果 — **PASS（覆盖度发现 P2 缺口）**

- `trainer/sim/test_engine.py`：**95 / 95 PASS**（0 失败，0 跳过）
- `tools/verify_round42.py`：**12 / 12 PASS**
- `trainer/sim/test_r46_ppo_pipeline.py`：**4 / 4 PASS**
- **P2 覆盖度建议（R46-F4）**：`test_r46_ppo_pipeline.py` 应补充测试 `torch_rng_restored`、`RLTransition.from_dict` 缺字段拒绝、`old_value` 错配拒绝以及 KL 早停触发路径。

---

## 九、R47 首次真实 PPO 更新准入评估表

| 准入项 | 状态 | 说明 |
|---|---|---|
| 探索混合策略正确 | **PASS** | 数学、下界、零 NaN 梯度与离线复算均通过 |
| PPO 概率一致性 | **PASS** | 采样、日志、重算与更新统一使用 `category_mix_eps` |
| Critic Warm-up 安全性 | **PASS** | 严格保护 Actor（`delta == 0.0`）；真实模型尚待 R47 预热 |
| RLTransition 完整性 | **PARTIAL** | 20 字段齐备，须先修 R46-F1（`from_dict` 缺字段与 `KeyError`） |
| GAE 正确性 | **PASS** | 7 种标量手算与边界检查全部通过 |
| PPO-Clip 正确性 | **PASS** | 正负优势与截断梯度归零手算精确吻合 |
| 多席位奖励归属 | **PASS** | 席位隔离与终局奖励符号校验通过 |
| 异常回滚完整性 | **PARTIAL** | 权重回滚通过，须先修 R46-F2（恢复 `torch` RNG 状态）与 R46-F3（校验 `old_value`） |
| 真实轨迹准入能力 | **PASS** | Layered-v2 在 R44/R45 已实现 8/8（100%）自然对局准入 |
| 独立评价方案 | **PASS** | 独立留出种子池 + 冻结对手解耦设计清晰 |

### R47 首次最小受控真实 PPO 实验建议（须在修完 R46-F1/F2/F3 并获批准后执行）
- **初始模型**：`r45_bc_best.pt`（冻结拷贝，绝不覆盖原文件）
- **阶段 1（真实 Critic Warm-up）**：先用冻结 `r45_bc_best.pt`（`category_mix_eps=0.10`）在 Layered-v2 门禁下采集 64 局完整准入对局（48 训练 / 16 Critic 验证），仅训练 `model.critic.*`（`epochs=10`, `lr=1e-3`），校验 `actor_max_logp_delta == 0.0` 且 Critic 验证 MSE 显著低于 `0.90`（若冻结编码器下无法收敛，立即停止并分析是否需要独立 Critic Encoder）
- **阶段 2（首次受控 PPO 更新，仅 1 轮迭代）**：使用预热后的模型（重新计算或重新采集 ≥ 64 局完整准入对局，最大尝试 80 局，70% 冻结 `HeuristicDriver` + 30% 冻结 `r45_bc_best.pt`），`category_mix_eps=0.10`、`ppo_epochs=3`、`batch_size=64`、`lr=3e-4`、`clip_eps=0.20`、`gamma=0.99`、`gae_lambda=0.95`、`target_kl=0.03`、`max_grad_norm=0.5`、`max_updates=150`
- **独立评价与回滚**：在 32 局独立留出种子上对比 `r45_bc_best.pt` 与 `r47_ppo_v1.pt`（60 步截断率 > 2%、KL 失控或合法性退化即自动回滚至 `r45_bc_best.pt`）。

---

## 十、十二项最终必答问题明确结论

1. **合法类别混合探索是否正确？** **是（PASS）**。
2. **采样、`behavior_log_prob` 和 PPO ratio 是否完全一致？** **是（PASS）**。
3. **Critic Warm-up 是否真正保护 Actor？** **是（PASS）**，实测 `actor_max_logp_delta == 0.0`、`non_critic_max_weight_delta == 0.0`。
4. **Critic 是否已经具备真实轨迹训练资格？** **否**。R46 仅验证了 Warm-up 机制，真实 `r45_bc_best.pt` 的 Critic（MSE `0.9762`）必须先在 R47 阶段 1 通过真实终局回报预热与验证。
5. **20 字段 `RLTransition` 是否完整可靠？** **PARTIAL**。字段完整且复算误差 `5.67e-8`，但须先修 R46-F1（`from_dict` 急切求值 `KeyError` 与缺失字段静默默认）。
6. **GAE 是否通过独立数学复算？** **是（PASS）**。
7. **PPO-Clip 是否正确实现？** **是（PASS）**。
8. **Entropy 与 KL 是否正确？** **是（PASS）**，熵链式法则复算误差 `6.78e-8`。
9. **异常回滚是否恢复完整训练状态？** **PARTIAL**。模型权重与 `requires_grad` 恢复正确，但未恢复全局 `torch` RNG 状态（R46-F2）。
10. **现有测试是否足以证明更新管道可靠？** **PARTIAL**。核心路径通过，但缺少 RNG 回滚、缺字段反序列化、`old_value` 错配及 KL 早停触发的专项测试（R46-F4）。
11. **R46 是否可以封板？** **待补修 R46-F1、R46-F2、R46-F3（总计约 20 行代码 + 4 项单测）后方可封板**，不建议带已知 `from_dict` Bug 与不完整回滚直接封板。
12. **R47 是否具备执行首次真实 PPO 参数更新的条件？** **当前暂不具备（待完成上述 ~20 行修补并封板 R46 后，即可获准进入 R47：先做真实 Critic Warm-up 验收，再执行首次 1 轮受控 PPO 更新）**。
