# Round 160 — 100.000% 零教师闭环（17/17 决策零回退）与 `R160_v3_ZT2` 定向解耦训练

## 一、核心结论

1. **100.000% 零教师引擎闭环（`teacher_fallbacks = 0`）**：
   - 在 `trainer/sim/arena.py` 补齐最后 2 项残余回退：将 `"deck_reorder"` 加入 `ZERO_TEACHER_SCOPE` 并新增 `_answer_deck_reorder()`，修复 `enumerate_actions()` 中无 `"uid"` 的 `slot_place` 枚举。
   - 经 1,600+ 局 8 牌组真实对局实测：**全部 17 类引擎 `ask()` 决策 100% 由 `ArenaNetV3` 自主完成，`teacher_fallbacks == 0`**。
2. **根因逐头消融**：
   - 对 `R158_v3_F2` 的零教师短板（`39.84%` vs 标准口径 `64.26%`）做逐头消融，证实 `counter`、`slot_place`、`end_discard`、`deck_reorder`、`choose_multi`、`multi`、`number` 零样本即已追平或超越教师；**全部 `-24.4 pp` 落差几乎完全来自两个语义反转的未训决策头**：
     - `mulligan`（`turn_no == 0`，适配器 5）：未训时平均换掉 `4.84/5` 张手牌；
     - `encore`（`Encore` 阶段 Pay-3，适配器 4）：未训时 `120/120 = 100%` 盲目接受 3 费再演。
3. **`R160_v3_ZT2` 解耦定向强化与双留出突破**：
   - `tools/r160_zt2_mulligan_encore_cf.py` 冻结共享骨干与适配器 `0,1,2,3`（`main_action`、`clock`、`climax`、`attack`，实测最大漂移严格 **`0.0`**），仅对 `group_adapters.4`（`encore`）与 `group_adapters.5`（`mulligan`）执行 256 局 8×8 监督 + 强 KL 锚定训练，产出 **`R160_v3_ZT2`**（SHA256 `3f713c80c64f2622bfb03c375b562d16f773220326df9792352a1cf27ec17db4`）。
   - **双留出集 2,176 局配对验收**（`D:\temp\ws-d11-native-9bfda18\r160\zero_teacher_zt2\r160_zt2_summary.json`）：

| 评测口径与基准 | `R158_v3_F2` | **`R160_v3_ZT2`** | 净增与 McNemar | `teacher_fallbacks` |
| :--- | :---: | :---: | :---: | :---: |
| **100% 零教师 8×8（512 对）** | `204/512 (39.84%)` | **`284/512 (55.47%)`** | **`+15.62 pp`（`159:79, p < 1e-6`）** | **`0`** |
| **100% 零教师 3×3（576 对）** | `268/576 (46.53%)` | **`326/576 (56.60%)`** | **`+10.07 pp`（`160:102, p = 0.0004`）** | **`0`** |
| **标准口径 8×8（512 对）** | `329/512 (64.26%)` | **`333/512 (65.04%)`** | **`+0.78 pp`（刷新 8 牌组新高）** | `0` |
| **标准口径 3×3（576 对）** | `406/576 (70.49%)` | `390/576 (67.71%)` | `-2.78 pp`（`p = 0.129`） | `0` |

   - **8 牌组全线跃升（100% 零教师）**：`8yfc 31.25%→57.81% (+26.56 pp)`、`hyj 25.00%→50.00% (+25.00 pp)`、`tuizi 46.88%→64.06% (+17.18 pp)`、`airen_v2 32.81%→50.00% (+17.19 pp)`、`xingta 50.00%→64.06% (+14.06 pp)`、`mxd 43.75%→53.12%`、`8ytjll 50.00%→57.81%`、`gay 39.06%→46.88%`。
   - **ZT2 逐头留一法复检**：`mulligan`、`encore`、`slot_place`、`deck_reorder` 已全部超越教师，剩余差距集中在通用 `choose`（为 R161 后续强化指明单一靶点）。
4. **R161 待修边界留档**：在尝试 `F2 → G1` PPO 采集时，于 `seed=199510958`（`8yfc` `PRS/S138-060#34`）定位到 1 例极罕见（~1/3,000 局）`training_gate.py:2328` 空牌库 `RevealUpTo` 刷新 L1 边界（`l0_passed=True, l2_passed=True`）。本轮保持 `training_gate.py` 零修改，留待 R161 配合正反例对抗单测专项收口。

## 二、回归、保护资产与治理状态

- `test_engine.py`：**111/111 PASS，0 skipped**；15 组 `unittest`（含 `test_r159_zero_teacher`）：**108/108 PASS，0 skipped**。
- 保护资产（`r133/before.json`）：**85/85 SHA256 一致**；`r138`/`r155` 插件 DLL：**8/8 + 8/8 一致**。
- 治理：仅本地提交，未触碰 `main`，未 `git push`，**Gate E HOLD，Issue #30 OPEN**。
