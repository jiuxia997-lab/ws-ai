# R47-C-2-Data 512 局 On-Policy 采集总报告

- **最终结论**：**`PASS`**（512/512 正常终局、0 截断、0 异常、512/512 Layered-v2 准入与确定性重放 PASS）
- **规模**：`512` 局（种子 `4770001..4770512`，与历史 2,056 个种子 0 重叠），总学习席转移 **`26757`** 条（`episode_clustered_ess = 493.63`），对手分布 `{'selfplay:b91f5196ee1f': 256, 'heuristic:heuristic': 256}`，胜率 `41.6016%`（`213W / 299L`）。
- **主阶段动作执行**：`{'play_char': 6196, 'pass': 3026, 'move': 306, 'play_event': 50, 'use_act': 110}`（`play_char`/`pass`/`move`/`use_act`/`play_event` 全部真实执行且回执 100%）。

---

# 512 局 Layered-v2 与确定性重放审计报告

- `terminated = 512/512`，`truncated = 0`，`exceptions = 0`
- `admitted = 512/512`，`replay_passed = 512/512`（`max_replay_logp_err = 1.907e-06`）
- `l1_violations = 0`，`unknown_effects = 0`，`chain_ok = 512/512`，`receipt_errors = 0`。

---

# Old Log Probability 独立复算报告

- 全部 `26757` 条学习席转移均 100% 绑定单一策略版本 `hierarchical_v1:eps=0.1000:b91f5196ee1f9e7f`（`category_mix_eps = 0.10`）。
- 独立复算：`max_rl_logp_err = 6.475e-08`（远低于 `1e-5`），`max_illegal_prob = 0.0`。

---

# R47-0001 Independent Critic Old Value 独立复算报告

- 全部 `26757` 条 `old_value` 100% 原生由 `r47_ppo_update_0001_candidate.pt` 内置更新后 Independent Critic 计算，独立复算 `max_rl_val_err = 0.0`。
- 样本外价值统计：`MC MSE = 0.415113`，`MC Pearson = +0.58644`，`EV vs GAE = 0.659256`。

---

# GAE 独立纯 Python 参考实现复算报告

- 配置：`gamma = 0.99`，`lam = 0.95`，`use_env_step_discount = False`（按学习席决策步逐局独立计算）。
- 全部 `26757` 条转移与独立纯 Python 参考实现逐条比对：
  - `max_gae_adv_err = 0.0`（阈值 `<= 1e-12`）
  - `max_gae_ret_err = 0.0`（阈值 `<= 1e-12`）
  - Advantage：`mean = 0.051546`，`std = 0.331787`。

---

# 512 局采集与审计吞吐基准报告

- 并发：`4` Workers（每 Worker `1` CPU 线程），总墙钟耗时 **`143.663s`**（端到端 **`213.83` 局/分钟**）
- 纯自然对局：`mean=0.3969s`，`P50=0.3748s`，`P95=0.64s`（有效 `604.76` 局/分）
- 确定性重放：`mean=0.4881s`，`P50=0.4631s`，`P95=0.7766s`（有效 `491.72` 局/分）
- RLTransition 审计：`mean=0.1082s`，`P50=0.1007s`，`P95=0.1713s`

---

# R47-C-2 数据就绪最终判定报告

- **最终判定**：**`PASS`**。
- 512 局 `26,757` 条 R47-0001 On-policy 转移已完整落盘并通过全部重放、概率、价值、GAE 与契约校验；具备进入下一阶段 **`R47-C-2-Independent-Audit`** 与申请第二次受控 PPO 更新的数据条件。本轮已立即停止，未执行任何参数更新。
