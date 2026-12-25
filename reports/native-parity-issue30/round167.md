# Round 167 — `R166_v3_SP1`（`FEATURE_SCHEMA_V3`, Elo `1728.9`）首次 128 局 8 牌组 CH-0.7 实机验货（`64.00%, p=0.0066, max_logp_err=0.0`）

## 一、核心成果

1. **首次 `FEATURE_SCHEMA_V3` 实机 128 局压测与协议修复**：
   - 在真实 CH-0.7 原生帧上补齐并验证 3 处实机桥接边界：
     - [native_arena.py](../../trainer/sim/native_arena.py)：补齐缺失的 `import os`；
     - [quest_features.py](../../trainer/sim/quest_features.py)：`extract_semantic_features_from_frame` 兼容 CH-0.7 原生帧的整型区域计数（`lv`/`mem`/`wr`）与 `list[str]`（`hand`/`stage`），实测 81/81 真实帧全通；
     - [native_sync_cost.py](../../trainer/sim/native_sync_cost.py)：`audit_opponent_single_targets` 按 `(session, episode, seat, window)` 作用域匹配窗体并放行 `id >= 0 && at == -1` 的合法对手单选窗（仍严格拒收 `at != -1` 与 `valid=False`，`test_native_sync_cost` 全通），消除 21 局误拒。

2. **`R166_v3_SP1`（`8cd1cee5...`）128 局 8 牌组 CH-0.7 实机战绩（vs Guarded V6，R155 隔离 DLL `26e20a5f...`）**：
   - 离线重验原始 128 局汇总（`D:\temp\ws-d11-native-9bfda18\r167\eval_ch07_sp1_128_v3\eval_r167_ch07_sp1_reverified.json`）：
     - **严格有效局**：`100/128`
     - **总胜率**：**`64/100 = 64.00%`**（精确二项检验 **`p = 0.006637`**，**`max_logp_err = 0.0`**）
     - **分牌组实机胜率（7/8 副牌组 ≥ 60.0%）**：
       - `8ytjll`：**`12/16 = 75.00%`**（较 `ZT2` `+12.50 pp`）
       - `gay`：**`7/10 = 70.00%`**
       - `airen_v2`：**`11/16 = 68.75%`**
       - `8yfc`：**`7/11 = 63.64%`**（较 `ZT2` `+5.31 pp`）
       - `tuizi`：**`5/8 = 62.50%`**
       - `mxd`：**`8/13 = 61.54%`**
       - `xingta`：**`9/15 = 60.00%`**
       - `hyj`：**`5/11 = 45.45%`**（较 `ZT2` `+3.78 pp`）
   - 隔离真人对战服务 `D:\temp\ws-d11-native-9bfda18\human_play\serve_e2_human.py` 已更新指向 `R166_v3_SP1`。

## 二、回归与保护资产

- `test_native_sync_cost` + `test_native_verify` + `test_r163_quest_features` **21/21 PASS**，**85/85** 保护资产零变动。
