# WS-AI R47-1：8 局真实自然对局试采集报告

- **日期**：2026-12-16
- **分支**：`feat/first-real-ppo-r47`（自已封板 R46 Fix5 基线 `b41c979908316777f3eda9c6073afb08015c4664` 创建）
- **起点模型（只读冻结）**：`r45_bc_best.pt`
  - 采集前/后文件 SHA256：`2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe`（零变动）
  - 内存权重指纹前/后：`25660495e173a384734e2ee72b5c9822f660b18bc0dfac0f192d784ef8eb979e`（零变动）
- **策略版本**：`hierarchical_v1:eps=0.1000:25660495e173a384`（`policy_arch_version=hierarchical_v1`，`feature_schema_version=2`，`category_mix_eps=0.10`）
- **冻结牌组**：`bd2 vs xingta`（`deck_signature=5fdae0738b56f24e2effdf3679a68c9eba2cc61a2f8f6789d410086ad577e899`）
- **执行脚本**：`tools/r47_pilot_collect.py`
- **原始轨迹目录**：`D:\temp\ws-d11-native-9bfda18\r47\pilot_8\`
- **严格约束**：0 次参数更新、未执行 Critic Warm-up、未执行 PPO、未启动 128 局正式采集、`arena.update()` 保持 `PermissionError`、四份历史 Checkpoint SHA256 全程零变动。

---

## 一、8 局试采集总览（已验证事实）

| 核验维度 | 实测结果 | 判定 |
|---|---|---|
| 正常终局率 | **8 / 8**（`terminated=8`, `truncated=0`） | PASS |
| Layered-v2 准入率 | **8 / 8**（`L0=8/8`, `L1=8/8`, `L2=8/8`） | PASS |
| L1 规则违规 / 未知效果 | **0 / 8** | PASS |
| 60 步截断 / 异常 / 回滚 | **0 / 8** | PASS |
| 独立确定性重放验证（`verify_layered_v2(..., replay=True)`） | **8 / 8 PASS**，最大 `log_prob` 误差 `9.54e-07`（$\le 10^{-5}$） | PASS |
| `RLTransition` 契约与独立复算（`rl_contract`） | **8 / 8 PASS**，410 条学习席转移最大 `log_prob` 误差 `5.71e-08`，`value` 误差 `0.0` | PASS |
| 采样→回执→状态链一致性错误 | **0 / 410**（全部 `mask[a]=True`、`receipt=True`、状态哈希链完整） | PASS |
| 移动循环（2步往返 / 3步+循环 / 同态重复移动） | **0 / 0 / 0**（移动占比 `5 / 155 = 3.23%`） | PASS |
| 8 局小样本胜率观测 | Self-play 学习席 `3/4`，对 Heuristic `1/4`（小样本观测，非统计结论） | 观测记录 |

---

## 二、逐局明细、指纹与原始文件 SHA256

| 对局 | 对手 | 学习席 | 先攻 | 种子 | 终局/截断 | 准入/重放 | 胜者/回报 | 学习席 `actor_rows` | 移动/主阶段 | 最大 `log_prob` 误差 | 原始文件 SHA256 |
|---|---|---:|---:|---:|---|---|---|---:|---:|---:|---|
| `R47P-S1` | selfplay | P1 | P1 | `470001` | T / F | T / T | P2 / `-1` | 42 | 1 / 16 | `2.38e-07` | `19d3103c4540a083c9fd6dbb60706693e9ca4ae25b0863662c6e8a72abbdf869` |
| `R47P-S2` | selfplay | P1 | P2 | `470002` | T / F | T / T | P1 / `+1` | 67 | 0 / 29 | `9.54e-07` | `f1c752341c62f64e9266c1ba400feb858dd643ad9a5e9af40a21a060e3054eea` |
| `R47P-S3` | selfplay | P2 | P1 | `470003` | T / F | T / T | P2 / `+1` | 52 | 0 / 18 | `4.77e-07` | `0db96e169fa2310ed6c78674f4a39c436ec12d664f05d88af892f97dff410324` |
| `R47P-S4` | selfplay | P2 | P2 | `470004` | T / F | T / T | P2 / `+1` | 53 | 1 / 19 | `4.77e-07` | `6f2aa5291ed170e609acd4afef9e396b243d88df34989d236a767f78ab1e9853` |
| `R47P-H1` | heuristic | P1 | P1 | `470005` | T / F | T / T | P2 / `-1` | 40 | 2 / 17 | `2.38e-07` | `12170bfcf08e1bbfe47e651e2cf4a50f1160e4248a056899267ef9cabdd12ae3` |
| `R47P-H2` | heuristic | P1 | P2 | `470006` | T / F | T / T | P2 / `-1` | 55 | 1 / 23 | `2.38e-07` | `3d77a945887a5f726ea4e41947ac19348824635cd0b6a1904a94199a0f616b56` |
| `R47P-H3` | heuristic | P2 | P1 | `470007` | T / F | T / T | P2 / `+1` | 57 | 0 / 18 | `9.54e-07` | `7d1a33e71f9c6223348e8db7bb7f2aac3f4b896a9322289ec131b72b76233d07` |
| `R47P-H4` | heuristic | P2 | P2 | `470008` | T / F | T / T | P1 / `-1` | 44 | 0 / 15 | `2.38e-07` | `8602bde3def543463746a2ae040374b5d09c0f7033adcdcf380dfd73a31b536a` |

- 拒绝原因：全部 8 局为空（0 拒绝、0 截断、0 异常）。
- `summary.json` SHA256：`e3372aa89baad223f86f2444c8963fb8d2855782a2c09a23c8359ca3592c348e`。

---

## 三、重点审查：动作探索分布与采样/执行/结算一致性

### 1. 学习席全动作类别探索概率分布（410 条学习席 `actor_rows`）

| 动作类别 | 可用帧数 | 合法候选总数 | 实际执行数 | 可用时执行率 | 均值类别概率 | 最小类别概率 | 最大类别概率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`main_move`** | 146 | 2,060 | **5** | 3.42% | 0.031497 | 0.020073 | 0.084539 |
| **`main_play_event`** | 29 | 47 | **0** | 0.00% | 0.025004 | 0.020154 | 0.039118 |
| **`main_use_act`** | 61 | 154 | **0** | 0.00% | 0.026306 | 0.020086 | 0.045021 |
| `main_play_char` | 130 | 1,855 | 103 | 79.23% | 0.714619 | 0.146491 | 0.949835 |
| `main_pass` | 155 | 155 | 47 | 30.32% | 0.355943 | 0.025529 | 0.949633 |
| `attack_select` | 103 | 213 | 95 | 92.23% | 0.949158 | 0.946926 | 0.949674 |
| `attack_stop` | 103 | 103 | 8 | 7.77% | 0.050842 | 0.050326 | 0.053074 |
| `attack_front` | 56 | 56 | 36 | 64.29% | 0.739542 | 0.360776 | 0.880298 |
| `attack_side` | 56 | 56 | 20 | 35.71% | 0.260458 | 0.119701 | 0.639224 |
| `climax_card` | 29 | 49 | 28 | 96.55% | 0.948538 | 0.942954 | 0.949434 |
| `climax_skip` | 29 | 29 | 1 | 3.45% | 0.051462 | 0.050566 | 0.057046 |
| `clock_card` | 44 | 245 | 44 | 100.00% | 0.949023 | 0.946944 | 0.949653 |
| `clock_skip` | 44 | 44 | 0 | 0.00% | 0.050977 | 0.050347 | 0.053056 |
| `level_select` | 23 | 161 | 23 | 100.00% | 1.000000 | 1.000000 | 1.000000 |

- **探索下界验证**：`category_mix_eps=0.10` 下，当主阶段最多 5 个合法类别同时存在时，数学理论下界为 $0.10 / 5 = 0.0200$。实测 `main_move`（min `0.020073`）、`main_play_event`（min `0.020154`）、`main_use_act`（min `0.020086`）全部严格满足下界，未再被压制到 R45 的 `0.0014–0.0022`。
- **8 局样本量说明**：学习席 8 局中 `main_play_event` 可用 29 帧（均值概率 `0.0250`，期望触发 $0.73$ 次，实测 0 次，符合二项抽样波动）、`main_use_act` 学习席可用 61 帧（均值概率 `0.0263`，实测学习席 0 次，但 Self-play 对手模型席实际触发 **1 次**）。扩大至 R47-1B 128 局后，三类动作预计将分别获得约 12–100+ 次真实执行样本。

### 2. 全部 9 次重点动作采样→执行→结算逐条核验（含 Self-play 对手模型席）

| 对局 | `seq` | 席位 / 角色 | 类别 | 执行动作 (`answer`) | `receipt` | 状态变化 (`before != after`) | 重放校验 |
|---|---:|---|---|---|---|---|---|
| `R47P-S1` | 60 | P1 / learner | `main_move` | `left -> right` | `True` | `True` | PASS |
| `R47P-S4` | 66 | P2 / learner | `main_move` | `leftback -> right` | `True` | `True` | PASS |
| `R47P-H1` | 92 | P1 / learner | `main_move` | `rightback -> mid` | `True` | `True` | PASS |
| `R47P-H1` | 121 | P1 / learner | `main_move` | `mid -> right` | `True` | `True` | PASS |
| `R47P-H2` | 107 | P1 / learner | `main_move` | `left -> mid` | `True` | `True` | PASS |
| `R47P-S2` | 109 | P2 / opponent_model | `main_move` | `left -> rightback` | `True` | `True` | PASS |
| `R47P-S2` | 152 | P2 / opponent_model | `main_use_act` | `slot=left, uid=58, ability=2` | `True` | `True` | PASS |
| `R47P-S3` | 4 | P1 / opponent_model | `main_move` | `mid -> right` | `True` | `True` | PASS |
| `R47P-S4` | 46 | P1 / opponent_model | `main_move` | `mid -> right` | `True` | `True` | PASS |

全部 9 次重点探索动作均合法执行、产生有效回执（`receipt=True`）、状态哈希正确推进，并通过完整 L0/L1/L2 确定性重放验证，未引发任何移动循环、卡死或规则违规。

### 3. 双席位模型动作分布（全部 `source=="model"` 决策）

- **P1 席（共 311 条模型动作）**：`main_action=125`（`main_play_char=84`, `main_pass=35`, `main_move=6`）、`attack_choice=74`（`attack_select=68`, `attack_stop=6`）、`attack_mode=41`（`attack_front=23`, `attack_side=18`）、`clock=33`（`clock_card=33`）、`climax_play=20`（`climax_card=19`, `climax_skip=1`）、`level=18`。
- **P2 席（共 316 条模型动作）**：`main_action=110`（`main_play_char=70`, `main_pass=37`, `main_move=2`, `main_use_act=1`）、`attack_choice=81`（`attack_select=77`, `attack_stop=4`）、`attack_mode=52`（`attack_front=39`, `attack_side=13`）、`clock=33`（`clock_card=32`, `clock_skip=1`）、`climax_play=24`（`climax_card=23`, `climax_skip=1`）、`level=16`。

---

## 四、四份真实 Checkpoint 零改动核验

| 模型文件 | 采集前 / 后 SHA256 | 状态 |
|---|---|---|
| `r19-test-v2.pt` | `fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e` | 零变化 |
| `r44_init_frozen.pt` | `2c35e3342de4d7cc4ff59abaa69dd040f539b0470cfbc57ffcb22ddd00d9c3a3` | 零变化 |
| `r45_bc_best.pt` | `2911dc1f0e341c37f8b962f6c00c15d61c23d2db9f7bf28d2f0b518c78e16ffe` | 零变化 |
| `r45_bc_final.pt` | `fbd92a0811fa873ff82a669ad8087c419b9844dccaf6d691f32d3b333b235b51` | 零变化 |

---

## 五、结论与下一步建议

- **结论**：**R47-1 试采集 8/8 全部通过**，未发现任何系统性规则、准入、截断、移动循环或概率复算问题；`category_mix_eps=0.10` 已在真实自然对局中按理论下界稳定恢复探索且不破坏策略稳定性。
- **未解决问题 / 观察项**：8 局内 `main_play_event` 尚无实际执行样本（29 帧可用，期望 0.73 次），需在 R47-1B 128 局采集时重点跟踪 `main_play_event` 与 `main_use_act` 的实际触发与执行结算一致性。
- **停止状态**：已立即停止，等待独立审查与 **R47-1B（128 局分层正式采集）** 明确授权。
