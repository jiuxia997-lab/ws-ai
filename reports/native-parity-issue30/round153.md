# Round 153：第 7–8 副卡组（`8ytjll` / `gay`）双端打通（Python 100% + CH-0.7 实机）、自审修复与 8×8 全矩阵 `ArenaNetV3` 训练（`141 → 176` 词表）

## 一、背景与目标

在 R152（6 牌组 141 词表 `R152_v3_S2`）基础上，本轮将桌面新增两套卡组 **`8ytjll`**（`ALL/S127`，50 张、21 种、0 缺失、0 `HandAction`）与 **`gay`**（`CPK/WE53`，50 张、20 种、含 8 张同卡 `CPK/WE53-69`、0 缺失、0 `HandAction`）接入并完成：

1. **Python 引擎与 Layered-v2 100% 闭环**：补齐 7 项通用 WS 规则原语并全部通过 64 局 `replay=True`。
2. **CH-0.7 实机协议打通**：定位并修复 3 项公共 C#/Python 同步协议缺口，编译隔离 R153 插件 DLL（`fdf769cf...`，不触碰历史 `r128/r138` 及 85 份保护资产），通过 17/17 预检与 13/13 路径隔离测试，完成 32 局实机探针验证。
3. **代码自审与修复**：复查全部本轮 diff 与边界，发现并修复 `GreatPerformance`（大活躍）在边路对空位 `direct` 攻击未重定向为对中路 `frontal` 的边界，全量通过 187/187 回归测试。
4. **8×8 全矩阵 `ArenaNetV3` 训练与双留出评估**：将 `R152_v3_S2`（141 词表）无损扩容至 **176 词表**（`+35` 卡），完成 Stage 1 零遗忘锚定（`V3_E0`）、Stage 2 两轮 × 1,024 局 8×8 平衡矩阵受控 PPO（`V3_E1 → V3_E2`，2,048/2,048 局独立 64 分片 CLI 审计全通、零回滚）及 Stage 3 5,440 局双留出评估。

---

## 二、Python 引擎补齐与 128 局 Layered-v2 闭环

- **`trainer/sim/effects.py` & `trainer/sim/rules.py`**：新增 7 项通用 WS 原语（零逐卡特判）：
  - `GainSpecialEffect CannotSideAttack` / `GreatPerformance`（含边路 `direct` + `frontal` 重定向至中路）/ `CannotUseOwnAct`；
  - `Bounce` 命令、`OpponentWaitingRoom` 跨席位检索、`PayCost Rest <N>` 与 `PayCost SendToBottom <N> <dest>`。
- **`test_engine.py`**：新增 2 组正式单测，全部通过 **111/111 PASS，0 skipped**。
- **64 局 Python Layered-v2 + `replay=True` 实测**：
  - `8ytjll`：**`64/64 (100%)` 准入且 `64/64` `replay=True` PASS**（`max_logp_err = 3.81e-6`，零样本 `V3_S2` `33/64 = 51.56%`）。
  - `gay`：**`64/64 (100%)` 准入且 `64/64` `replay=True` PASS**（`max_logp_err = 2.86e-6`，零样本 `V3_S2` `37/64 = 57.81%`）。
  - 至此全部 **8 副牌组**（`tuizi + xingta + airen_v2 + hyj + mxd + 8yfc + 8ytjll + gay`）均实现 100% Python 闭环。

---

## 三、CH-0.7 实机协议打通与 32 局镜像探针

- **根因定位（原冻结 R138 DLL 仅 `4/32` 有效）**：`8ytjll` 触发 `ALL/S127-012` `SendToBottom 1 Deck Other`（`invalid send node` / `send receipt`）与 `ALL/S127-001` `PayCost` 后置强制 `Discard 1 Any`（`unexpected payment`）；`gay` 触发非受控对手席位的 `slot_place teacher_offline_slot_patch` 回退。
- **公共修复**：
  - `trainer/plugin/MixedTransactions.cs`：放行 `CostType.SendToBottom` 节点与 `deck` 落位收据；允许已付费 `PayCost` 后的强制 `Discard`/`Send` 归属 `MandatoryEffectOwner`。
  - `trainer/plugin/NativeArena.cs` & `Plugin.cs` & `trainer/sim/native_arena.py`：为 `slot_place teacher_offline_slot_patch` 增加 `Plugin.ControlsSeat(...)` 门卫与合法回退白名单。
  - `trainer/sim/native_sync_cost.py`：支持 `SendToBottom`（含 `deck` 目标）并按 `(parent_id, at)` 去重支付审计。
- **隔离构建与验证**：
  - 隔离 DLL：`D:\temp\ws-d11-native-9bfda18\r153\release\WsTrainPlugin.dll`（`SHA256 = fdf769cf75e73cd1c1de9805d2e7326fe8b3a9596e82430f2f015166393c8366`），0 错误编译，`Test-NativeActPreflight.ps1` **17/17 PASS**，`Test-NativeProbePaths.ps1` **13/13 PASS**。
  - CH-0.7 32 局实机复测（[probe_r153_new2_summary.json](file:///D:/temp/ws-d11-native-9bfda18/r153/probe_ch07_new2_32_r153dll_v2/probe_r153_new2_summary.json)）：
    - **`8ytjll`**：**16/16 (100%)** 完整跑至 `GAME_END`（零 C# 中止），严格离线审计有效 `6/16`（`max_logp_err=0.0`，`2/2` ACT 闭合）。
    - **`gay`**：**11/16** 跑至 `GAME_END`，严格离线审计有效 `7/16`，零样本 `V3_S2` 胜率 **`6/7 = 85.71%`**（`max_logp_err=0.0`）。
    - 合计严格有效由 `4/32` 跃升至 **`13/32`**（完整完局 `27/32 = 84.38%`），`28/28` 支付审计通过，且未放宽任何离线审计断言；`r138\workers` 与 85 份历史保护资产零变动。

---

## 四、8 牌组 `ArenaNetV3` 全矩阵训练（`V3_S2 → E0 → E1 → E2`）

### 4.1 Stage 1：零遗忘 BC + KL 锚定（`141 → 176` 词表，`V3_S2 → V3_E0`）

脚本：[r153_8deck_bc_kl_anchor.py](../../tools/r153_8deck_bc_kl_anchor.py)，耗时 `104.98s`：
- 锚定验证集（按顺序尾部切片，落入 `gay` 32 局 `n=2,685`；`8ytjll` 全量 128 局参与训练并在独立 8×8 512 对留出中评估；`R153-fix` 已将脚本改为按双卡组分层切分）：NLL `0.3393 → 0.2045`，`gay` Top-1 **`88.83% → 93.59%`**；旧 6 牌组冻结 `V3_S2` KL 仅 **`0.012237`**。
- `V3_E0` SHA256：`984a391bf5e8a0d217777cde2099d48a38652fa8489b80bba92cc6817eb12f18`（176 词表，8 牌组签名 `23270af7048baa60...`）；同步生成无损 176 词表对手镜像 `S2_176`（`19e5e583...`）与 `P1_176`（`c3c3a1f9...`）。

### 4.2 Stage 2：8×8 平衡矩阵受控 PPO（`V3_E0 → V3_E1 → V3_E2`）

脚本：[r153_8deck_ppo.py](../../tools/r153_8deck_ppo.py)。两轮合计 **2,048/2,048 局**（每轮精确覆盖全部 64 种有序 8×8 对阵 × 16 局）、**163,851 转移**、**64/64 分片**独立子进程 CLI 重放审计全部 PASS，**零回滚**，零 L1 拒收。

| 轮次 | 种子区间 | 转移数 | 更新步 | `approx_kl` (均/最大) | `R113` Critic EV | 采集对 `P1_176` | 采集对 `S2_176` | 权重 SHA256 前 16 位 | 审计 SHA256 前 16 位 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **E1** (`E0→E1`) | `199210001..199211024` | 81,917 | 320 | `0.00032 / 0.00187` | **0.1410** | 134/256 (52.34%) | 123/256 (48.05%) | `53c042f68d53893b` | `f934f1cf7698a8a4` |
| **E2** (`E1→E2`) | `199220001..199221024` | 81,934 | 321 | `0.00034 / 0.00424` | **0.1392** | **135/256 (52.73%)** | 127/256 (49.61%) | `1588040992944295` | `d7b372737bf710c7` |

---

## 五、Stage 3：5,440 局双留出集配对评估

脚本：[r153_eval_8deck_holdout.py](../../tools/r153_eval_8deck_holdout.py)，输出：`D:\temp\ws-d11-native-9bfda18\r153\holdout_8deck\r153_holdout_summary.json`。

### 5.1 全新 8×8 512 对矩阵留出（`199400001..199400512`，每副牌组 64 局）

| 模型 | 8×8 总胜率 | 相对 `P1` 配对差 / McNemar p | `tuizi` | `xingta` | `airen_v2` | `hyj` | `mxd` | `8yfc` | `8ytjll` | `gay` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1` (3 牌组 79 词表) | 263/512 (51.37%) | 基线 | 54.69% | 68.75% | 57.81% | 31.25% | 50.00% | 42.19% | 57.81% | 48.44% |
| `V3_S2` (6 牌组 141 词表) | 267/512 (52.15%) | `+0.78 pp` (`p=0.8345`) | 60.94% | 57.81% | 53.12% | 48.44% | 35.94% | 50.00% | 57.81% | 53.12% |
| `V3_E0` (8 牌组锚定) | 276/512 (53.91%) | `+2.54 pp` (`p=0.4020`) | 70.31% | 64.06% | 51.56% | 48.44% | 46.88% | 45.31% | 48.44% | 56.25% |
| `V3_E1` (8 牌组 PPO R1) | 272/512 (53.12%) | `+1.76 pp` (`p=0.5783`) | 67.19% | 67.19% | 48.44% | 48.44% | 45.31% | 51.56% | 46.88% | 50.00% |
| **`V3_E2` (8 牌组 PPO R2)** | **279/512 (54.49%)** | **`+3.12 pp`** (`115 vs 99`, `p=0.3052`) | **65.62%** | **64.06%** | **59.38%** | **51.56%** | **48.44%** | **46.88%** | **45.31%** | **54.69%** |

### 5.2 原 3×3 Dev 576 对防遗忘对照（`193950001..193950576`）

| 模型 | 3×3 总胜率 | `tuizi` | `xingta` | `airen_v2` | ACT 发动次数 |
|---|---:|---:|---:|---:|---:|
| `P1` | 370/576 (64.24%) | 62.50% | 69.79% | 60.42% | 624 |
| `V3_S2` | 357/576 (61.98%) | 63.02% | 66.15% | 56.77% | 500 |
| **`V3_E0`** | **370/576 (64.24%)** | **67.19%** | **65.10%** | **60.42%** | 427 |
| `V3_E1` | 362/576 (62.85%) | 66.67% | 66.67% | 55.21% | 431 |
| **`V3_E2`** | **362/576 (62.85%)** | **65.10%** | **64.58%** | **58.85%** | **438** |

---

## 六、回归测试与治理状态

- **`test_engine.py`**：**111/111 PASS，0 skipped**。
- **13 组 `unittest` 套件**：**76/76 PASS，0 skipped**（含新增 `test_r153_8deck_pipeline` 4/4 PASS）。
- **合计回归**：**187/187 PASS，零跳过**；`r133/before.json` **85/85 SHA256 一致**；`r138\workers` DLL 8/8 零变动。
- **治理状态**：保留 **`R141_v2_P1`** 为 3 牌组实机基准，登记 **`R153_v3_E2`（`15880409...`，176 词表）** 为首份 8 牌组全矩阵 `ArenaNetV3` 候选模型；未修改 `main`、未 `git push`；**Gate E 维持 HOLD，Issue #30 维持 OPEN**。
