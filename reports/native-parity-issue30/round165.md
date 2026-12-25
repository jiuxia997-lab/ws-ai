# Round 165 — CH-0.7 `FEATURE_SCHEMA_V3` 实机桥接闭环与 2 回合价值自举前瞻消融（`AZ2`/`AZ3` 门禁拒收）

## 一、核心成果与诚实消融结论

1. **CH-0.7 `FEATURE_SCHEMA_V3` 实机推理桥接闭环（零改 C# 插件）**：
   - 在 [quest_features.py](../../trainer/sim/quest_features.py) 新增 `extract_semantic_features_from_frame(frame, actions, db)`，直接从 CH-0.7 原生 JSON 帧提取全部 6+6 维通用语义特征；
   - 在 [native_arena.py](../../trainer/sim/native_arena.py) 与 [native_sync.py](../../trainer/sim/native_sync.py) 接入 `FEATURE_SCHEMA_V3 = 3` 校验与推理投影（100% 向后兼容 `schema=1/2`）；
   - 新增 `test_r165_native_frame_schema_v3_load_and_features` 单测（`test_r163_quest_features` + `test_native_sync` + `test_native_arena` **49/49 PASS**），`R164_v3_AZ1` 等 `schema=3` 权重现已可直接上 CH-0.7 实机与本机真人对战。

2. **2 回合 Critic 价值自举前瞻消融（[r165_alphazero_bootstrapped.py](../../tools/r165_alphazero_bootstrapped.py) — `AZ2`/`AZ3` 门禁拒收）**：
   - 测试了 2 回合截断 + Critic `V(s)` 价值自举前瞻（`AZ1 → AZ2 → AZ3`，每代 320 局前瞻 + 512 局纯自博弈，通量提升约 8 倍，分别采得 `1,684` 与 `1,797` 条前瞻节点）：
   - **任务指标爆发（证实 `schema=3` 特征完全有效）**：
     - **`gay` 等级区特定卡任务（`"ブラツクオニキス" 帝`）**：`ZT3 0.0%` → `AZ1 15.6%` → `AZ2 25.0%` → **`AZ3 28/32 (87.5%)`**；
     - **`hyj` 8000 经验任务**：`ZT3 56.2%` → **`AZ3 22/32 (68.8%)`**。
   - **1,344 局 7 模型纯零教师 Elo 联赛（`total_teacher_fallbacks == 0`）**：

| 排名 | 模型 | **纯零教师自博弈 Elo** | 胜场 / 有效局 | 胜率 | 裁决 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **`R162_v3_ZT3`** | **`1672.6`** | `261/384` | `67.97%` | 保留 |
| **2** | **`R164_v3_AZ1`**（终局真实续局前瞻） | **`1640.9`** | `243/384` | `63.28%` | **保留为 `schema=3` 基准** |
| 3 | `R160_v3_ZT2` | `1618.8` | `230/384` | `59.90%` | 保留（CH-0.7 冠军） |
| 4 | `R156_v3_CF1` | `1534.7` | `179/384` | `46.61%` | — |
| 5 | `R153_v3_E2`（锚点） | `1500.0` | `158/384` | `41.15%` | — |
| 6 | `R165_v3_AZ2`（`bc3e0567...`） | `1486.0` | `148/381` | `38.85%` | **拒收** |
| 7 | `R165_v3_AZ3`（`e9603020...`） | `1440.1` | `122/381` | `32.02%` | **拒收** |

   - **精确定位两条根因**：
     1. **Critic 尚不足以支撑低阈值 2 回合自举**：当前 Critic 价值 MSE 约 `0.64–0.84`，`q_gap >= 0.08` 会把大量残局估计噪声当成策略目标，导致主阶段/攻击质量退化（对比 R164 的终局真实续局 `AZ1` 稳居 `1640.9` Elo 且击败 `ZT2`）；
     2. **未对 `state_encoder.0`/`action_encoder.0` 的旧列做梯度掩码**：放开全部输入列导致旧表征发生遗忘（`AZ2` KL 达 `0.0575`）；后续迭代必须**仅对新增 6 列（`[:, -6:]`）+ 目标适配器更新**，并用真实终局续局（或先将 Critic 训至 MSE `< 0.35`）避免漂移。

## 二、回归与保护资产

- `test_engine.py` **111/111 PASS**、`test_r163_quest_features` + `test_native_sync` + `test_native_arena` **49/49 PASS**、**85/85** 保护资产零变动。
