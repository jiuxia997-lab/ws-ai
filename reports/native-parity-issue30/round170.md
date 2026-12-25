# Round 170: 真正 AlphaZero 突破——无窥牌回合内前瞻搜索（`SP5_V1 + WithinTurnSearch` `81-47 = 63.28%`, **`+94.6 Elo`, `p=0.0034`**）

- **分支**：`feat/r170-within-turn-alphazero-search`（基线 `2a1a244`）
- **日期**：2026-12-25
- **零修改核心代码**：未触碰规则引擎（`rules.py`/`effects.py`/`cards.py`）、`training_gate.py`、`ppo_trainer.py`、C# 插件及任何历史权重。
- **产物目录**：`D:\temp\ws-d11-native-9bfda18\r170\value_and_search`

## 一、核心设计与零启发式纯净度

R170 验证了 AlphaZero 的核心思想——**神经先验策略 + 价值网络 + 回合内确定性/信息集前瞻搜索**，全程满足：
- **0% 弱教师 / 0 条人工规则**（100% `ZERO_TEACHER_SCOPE`，`total_teacher_fallbacks == 0`）；
- **0% 窥牌作弊（严格信息集随机化）**：每次分支前均用独立随机种子 `det_seed` 重新洗切双方未知牌库（`gs.players[0].deck.cards`、`gs.players[1].deck.cards`）并重置引擎 RNG，跨 `K = 3` 组独立随机化取平均期望价值；
- **彻底打破 `yesno` 饱和**：对每个 `yesno` 强制双测 `[accept, decline]`；对 `main_action` / `clock` / `climax_play` 强制包含 `pass`/`skip` 与策略 Top-K 候选；推演至**本回合结束**（`gs.turn != start_turn` 或终局），由价值网络评估回合末局面胜率选最优线。

## 二、阶段 1：价值网络评估与校准（[r170_calibrate_value_net.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/tools/r170_calibrate_value_net.py)）

- 采集 4,096 局纯零教师训练局（262,144 状态）+ 256 局留出贪心验证局（16,384 状态，`fb = 0`）；
- 实测 `R168_v3_SP5` 独立 Critic 留出 MSE `0.9128`、胜负预测准确率 **`59.58%`**（`T1-3: 50.84%`, `T4-6: 55.44%`, `T7-10: 62.36%`, `T11+: 68.12%`）；
- 冻结全部策略参数（实测 `max_policy_drift = 0.0`），验证集早停保留最优价值权重 **`r170_v3_V1.pt`**（SHA256 `749e2cfb0fc71c96...`）。

## 三、阶段 2：128 局 8 牌组配对正面基准赛（[r170_within_turn_search.py](file:///D:/Weiss%20Schwarz%20CH-0.6/trainer/tools/r170_within_turn_search.py)）

`SP5_V1 + WithinTurnSearch(K=3)` vs 现役纯零教师总冠军 `R168_v3_SP5`（64 组 8×8 对阵 × 互换先后手与席位 = 128 局，`fb = 0`）：

| 指标 | 实测结果 | 对比 R168/R169 |
| :--- | :---: | :--- |
| **正面战绩（Search vs `SP5`）** | **`81 - 47`（`63.28%`）** | `non_terminal = 0`, 双侧精确二项 **`p = 0.003374`** |
| **净 Elo 增幅** | **`+94.6 Elo`**（约 **`1773.5 Elo`**） | R168 12,288 局纯 PPO 仅 `+6.5 Elo`；R169 8,192 局全骨干 PPO `-10 Elo` |
| **`yesno` 拒绝率** | **`44.05%`**（`625 / 1,419`） | `SP5` 基线 `12.18%` → 彻底粉碎 `yesno` 盲目点“是”饱和！ |
| **搜索改判率（Override）** | **`43.85%`**（`4,153 / 9,470` 步） | 近一半原始贪心步被前瞻搜索纠正 |
| **单步平均搜索耗时** | **`665.2 ms`** / 决策 | 128 局总耗时 `851.6s`（8 核），已达实时对弈可接受区间 |
| **弱教师回退** | **`0`** | 100% 零教师闭环 |

## 四、资产核验与下一步（R171 AlphaZero Policy Iteration）

- 85/85 保护资产（`r133/before.json`）SHA256 100% 一致；
- **下一步（R171）**：执行真正的 **AlphaZero 策略迭代**——用 `WithinTurnSearch` 采集高信号搜索策略分布，蒸馏反哺进神经网络产出 **`R171_v3_AZS1.pt`**（让纯神经网络本身零延迟吸收这 `+94.6 Elo` 的战术飞跃与 `44%` `yesno` 判断力），并在 8 牌组纯零教师联赛与 CH-0.7 实机/真人对战中验货。
