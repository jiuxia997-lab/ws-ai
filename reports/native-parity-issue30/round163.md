# Round 163 — AlphaZero 路线第 1 步：通用语义特征升级（`FEATURE_SCHEMA_V3`）与纯零教师自博弈 Elo 联赛基线

## 一、核心成果

1. **零卡号白名单通用任务与决策语义特征（[quest_features.py](../../trainer/sim/quest_features.py)）**：
   - 自动解析任意卡组的 `CardDB` 脚本（零卡号硬编码，按卡组缓存）：
     - **`LocationContains Level <N> NameEquals / HasTrait`**：自动识别 `gay` 的 `"ブラツクオニキス" 帝` 等级区特定卡名任务及未来任意卡组的等级区条件；
     - **`Compare Experience <N> OrMore` + `GainLevel <M>`**：自动计算每张卡的有效经验值（如 `hyj` 的 `CPK/WE53-37` `GainLevel 8000` 满足 `Experience 8000`）；
     - **`LocationContains Memory / Compare Memory`**：自动跟踪回忆区任务状态；
     - **决策意图 + 攻击阶段站/横置打手区分**：6 维状态语义（`beneficial_gain`、`cost_or_discard`、`rest_move_backstage`、`put_into_level`、`has_unmet_level_quest`、`has_unmet_memory_quest`）+ 6 维候选语义（`satisfies_unmet_level_quest`、`effective_exp_norm`、`adds_missing_level_color`、`is_standing_front_in_attack`、`is_rested_front_in_attack`、`is_skip_action`），直接让网络看见 `RestAndMoveToBackstage` 中未攻击站立打手与已横置打手的区别。
2. **无损升级 `ArenaNetV3` 至 `FEATURE_SCHEMA_V3 = 3`（[arena.py](../../trainer/sim/arena.py)）**：
   - 新增 `ArenaNetV3.upgrade_to_schema_v3(ckpt)`，零填充 `state_encoder`、`critic_encoder`、`action_encoder` 新增输入列，保证对原权重初始漂移严格 **`0.0`**（含完整保存/重载闭环）；
   - 新增 [test_r163_quest_features.py](../../trainer/sim/test_r163_quest_features.py)（3/3 PASS），产出两份无损 `schema=3` 热启动权重：
     - `r163_v3_ZT2_schema3_init.pt`（SHA256 `923afabe69bfaf89...`）
     - `r163_v3_ZT3_schema3_init.pt`（SHA256 `57a2ad9b76697ab2...`）
3. **首张 100% 纯零教师自博弈 Elo 天梯榜（[r163_selfplay_league.py](../../tools/r163_selfplay_league.py)）**：
   - 5 个里程碑模型在全部 8 副卡组上两两对打 **640 局（0% `HeuristicDriver`，双方全程 `ZERO_TEACHER_SCOPE`，`total_teacher_fallbacks == 0`，耗时 45.2s）**：

| 排名 | 模型 | **纯零教师自博弈 Elo** | 胜场 / 总局数 | 胜率 |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **`R162_v3_ZT3`** | **`1693.1`** (`+193.1`) | **`180/256`** | **`70.31%`** |
| **2** | **`R160_v3_ZT2`** | **`1611.9`** (`+111.9`) | **`146/256`** | **`57.03%`** |
| 3 | `R156_v3_CF1` | `1539.2` (`+39.2`) | `114/256` | `44.53%` |
| 4 | `R158_v3_F2` | `1514.0` (`+14.0`) | `103/256` | `40.23%` |
| 5 | `R153_v3_E2`（锚点） | `1500.0` | `97/256` | `37.89%` |

## 二、回归与保护资产

- `test_engine.py`：**111/111 PASS**；18 组 `unittest`（含 `test_r163_quest_features` 3/3）：**127/127 PASS**；合计 **238/238 PASS，零跳过**。
- 保护资产（`r133/before.json`）：**85/85 SHA256 一致**；`r138`/`r155` DLL 8/8 + 8/8 一致。
