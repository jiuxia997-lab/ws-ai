# WS-AI R47-C 首次受控 PPO 参数更新报告

- **执行状态**：**`PASS`**（耗时 `52.63s`，`rolled_back = False`，`early_stopped_kl = False`）
- **更新统计**：`1` PPO Epoch，**`426`** 次 Actor `optimizer.step()`，**`426`** 次 Critic `optimizer.step()`

## 一、PPO 训练轨迹核心监控（426 mini-batches）
| 指标 | 首步 / 初始 | 均值 / 过程 | 峰值 / 末步 | 门禁阈值 |
|---|---:|---:|---:|---:|
| `approx_kl` | `-0.0` | — | max `0.003305` / last `0.001564` | `<= 0.015` |
| `clip_fraction` | `0.0` | `0.015258` | max `0.109375` | `<= 0.35` |
| `ratio` | `1.0` | — | `[0.779245, 1.357374]` | `[0.50, 2.00]` |
| `actor_grad_norm` | — | `0.375189` | max `1.211728` (clip `0.5`) | `<= 10.0` |
| `critic_grad_norm` | — | `0.040646` | max `0.115768` (clip `0.5`) | `<= 10.0` |
| `actor_param_delta` (L2) | `0.0` | — | **`0.166606`** (max abs `0.006231`) | `<= 0.50` |
| `critic_param_delta` (L2) | `0.0` | — | **`0.425646`** (max abs `0.022122`) | `<= 0.50` |
| `policy_entropy` (27,213 全量) | `0.753776` | — | `0.751078` | 无崩塌 |
| `explained_variance` (27,213 全量) | `0.694173` | — | **`0.71748`** | 提升 |

## 二、8 局更新后自然推理烟雾测试（种子 `4750001..4750008`，零训练）
- `terminated = 8/8`，`truncated = 0`，`exceptions = 0`，`admitted = 8/8`，`replay_passed = 8/8`（`max_replay_logp_err = 9.537e-07`）
- 学习席主阶段动作覆盖：`{'play_char': 101, 'pass': 45, 'play_event': 2, 'move': 5, 'use_act': 1}`（`play_char`/`pass`/`move`/`play_event`/`use_act` 全部正常执行）。
- **声明**：本轮仅证明首次受控 PPO 更新安全可行，不代表竞技胜率已提升；正式竞技评估需在后续独立自然对局中完成。

---

# R47-C 候选模型与历史 Checkpoint 审计报告

- **候选 Checkpoint（非生产模型）**：`D:\temp\ws-d11-native-9bfda18\r47\R47-C\checkpoints\r47_ppo_update_0001_candidate.pt`
  - 大小：`633007` bytes
  - SHA256：`8e36d1445857b3957d4245d809384910f295a69791b65e95ab14629855b89552`
  - `is_production_checkpoint = False`
  - `strict=True` 重载：`missing_keys = []`，`unexpected_keys = []`，`reload_exact = True`，`all_params_finite = True`
- **模块指纹变化确认**：
  - `actor_exclusive`: `660f4519288d6c40...` → `371c692211fb554a...`（已更新）
  - `state_encoder`: `5cbd1d1f220ef393...` → `9aa5fff4309ab1c3...`（已更新）
  - `critic_encoder`: `5a8b6b2bbd1a2e9a...` → `42af73e1515db540...`（已更新）
  - `critic_head`: `35c32cdc644765a2...` → `017e585e016379f6...`（已更新）
- **正式与历史模型保护**：`r45_bc_best.pt`、`r47_critic_independent_encoder.pt` 及全部 5 份历史 Checkpoint SHA256 零变化。
