# Round 155: 8 牌组 CH-0.7 实机协议全量闭环（`mxd`/`8ytjll` 100%, 4 牌组总有效 92.19%）

- **分支**：`feat/issue30-r155-ch07-8deck-native-closure`（基于 R154 `dbad38b8ac45cadedede70a250f2ab29689e15dd`）
- **模式**：零训练、零参数更新、零修改游戏规则引擎/`training_gate.py`/`ppo_trainer.py`/冻结 V6/历史保护资产（85/85 SHA256 一致，`r138\workers` DLL 8/8 一致）
- **隔离插件 DLL**：R155 隔离版 `WsTrainPlugin.dll`（SHA256 `26e20a5f91b429294dc9d66b52afaf52a46d11133f86c6a9a5b87d7ca5cb195e`），17/17 `Test-NativeActPreflight.ps1` + 13/13 `Test-NativeProbePaths.ps1` PASS，部署至轻量化隔离目录 `D:\temp\ws-d11-native-9bfda18\r155\workers\w0..w7`（8/8 校验一致）

---

## 一、精确根因定位与 6 项最小失败关闭修复

通过逐局排查 R154 `E2_8deck_128` 失败日志（`predictions.jsonl` / `ws_train.log`），确认 `mxd`、`8yfc`、`8ytjll` 与 `gay` 的无效局全部源于 6 处可精确定位的 C#/Python 协议边界，已完成严格失败关闭修复：

| 编号 | 影响牌组 | 原报错 | 精确根因与修复位置 |
| :---: | :--- | :--- | :--- |
| **1** | `mxd`（11 局） | `sync: bounds disagree` | `BDY/W135-030` `ChooseCharactersFromTargets 1 1` 在 CH-0.7 传入 `optional=true (min=0)`；`trainer/sim/native_sync.py` 仅对 `ChooseCharactersFromTargets 1 1` 放行 `min=0`（`ChooseCardsFromTargets`/`SearchLocationForTargets` 仍严格保持一致）。 |
| **2** | `8yfc`（5 局） | `sync: ACT ordinal` | `PRS/S138-001` 使用 `*Act1RestSelfSalvageBrainstorm(Any)` 宏；`native_sync._act_blocks()` 补充展开剩余 `CommonEffects.txt` 宏仅用于原生 ACT `(cost, lines_sha256)` 密码学核验（零触碰 `cards.py` 与 Python 模拟引擎），精确匹配 `00cd01da...`。 |
| **3** | `mxd`（3 局）+ `8yfc`（3 局） | `sync: ACT payment unsupported` | `BDY/W135-092`（`SendSelf WaitingRoom &&& Send 1 WaitingRoom Other ...`）与 `PRS/S138-016`（`SendSelf Clock`）未纳入 ACT 费用正则；在 `trainer/plugin/SyncAct.cs`、`trainer/sim/native_sync.py`、`trainer/sim/native_sync_cost.py` 同步支持并严格校验终态区域（含 `p.clock`）。 |
| **4** | `8ytjll`（5 局）+ `gay`（1 局） | `MIXED_REJECT target_effect_unverified` / `invalid_target_selection` | `trainer/plugin/MixedWindows.cs`：`BindEmptyTarget` 放宽 `amount == 0` → `amount >= 0` 以覆盖 `ALL/S127-023` `0..2` 空池；强制多选合法性改为 `indices.Length == Math.Min(amount, original.Length)`（与 `native_sync_cost.py` 同步）以覆盖 `CPK/WE53-69` 池短于 `amount` 的合法全选。 |
| **5** | `mxd`（首轮 13 局 / 26 次） | `MIXED_REJECT target_effect_unverified` | 对手 `BDY/W135-001` 的 `OpponentChooseCardsFromTargets 1 1` 触发受控席位单选窗口（`source.owner != p` 且 `!InEffectBody`）；`trainer/plugin/MixedWindows.cs` 对该类合法单选（`valid && amount == 1 && original.Length > 0 && source.owner != p && !InEffectBody`）直接放行，零放宽己方效果窗口。 |
| **6** | `mxd`（首轮 1 局） | `sync: unproven single` | `BDY/W135-036` `SearchLocationForMultipleTargets WaitingRoom 0 X` 在 `X=1` 时进入单选同步；`trainer/sim/native_sync.py` 纳入 `SearchLocationForMultipleTargets` 并仅放行 `[str(minimum), "1"]` 或 `[str(minimum), "X"]`。 |

---

## 二、64 局 4 牌组 CH-0.7 实机同槽位前后对比（`R153_v3_E2` vs Guarded V6）

使用与 R154 完全相同的种子与先手槽位运行 `tools/r155_eval_ch07_3deck.py` → `D:\temp\ws-d11-native-9bfda18\r155\probe_ch07_4deck_64_v2\probe_r155_ch07_summary.json`（保留首轮诊断目录 `probe_ch07_4deck_64` 不删改）：

| 牌组 | R154 严格有效 | **R155 严格有效** | 有效率提升 | R155 胜率 (vs Guarded V6) | `max_logp_err` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mxd`** | 1/16 (6.25%) | **16/16 (100.0%)** | **+93.75 pp** | **9/16 = 56.25%** | `0.0` |
| **`8ytjll`** | 11/16 (68.75%) | **16/16 (100.0%)** | **+31.25 pp** | **8/16 = 50.00%** | `0.0` |
| **`8yfc`** | 6/16 (37.50%) | **13/16 (81.25%)** | **+43.75 pp** | **8/13 = 61.54%** | `0.0` |
| **`gay`** | 13/16 (81.25%) | **14/16 (87.50%)** | **+6.25 pp** | **11/14 = 78.57%** (`p=0.0574`) | `0.0` |
| **4 牌组合计** | **31/64 (48.44%)** | **59/64 (92.19%)** | **+43.75 pp** | **36/59 = 61.02%** (`p=0.1175`) | **`0.0`** |

- **遥测全闭合**：59 局有效局 `max_logp_err = 0.0`、**8/8 ACT 闭合**、31 次检索、189 笔支付全部通过离线严格审计。
- **全 8 牌组合计实机水平**（合并 R154 已闭环的 `tuizi 15/16`、`xingta 16/16`、`airen_v2 16/16`、`hyj 14/16` 与 R155 上述 4 牌组）：**`120/128 = 93.75%` 严格有效**，所有 8 副牌组均达到 `81.25%–100%` 实机闭环，总体胜率 **`70/120 = 58.33%`**。

---

## 三、回归与资产保护核验

- `tools/Test-NativeActPreflight.ps1`（对 R155 DLL `26e20a5f...`）：**17/17 PASS**
- `tools/Test-NativeProbePaths.ps1`：**13/13 PASS**
- `trainer/sim/test_engine.py --game-root "D:\CyberWS CH-0.7"`：**111/111 PASS，0 skipped**
- 13 组 `unittest`（含新增 `test_r155_act_macro_costs_and_choose_char_bounds` 与 `test_native_sync_cost` 短池用例）：**80/80 PASS，0 skipped**（总计 **221/221 PASS**）
- 历史保护资产 `r133/before.json`：**85/85 SHA256 一致**；`r138\workers\w0..w7` DLL：**8/8** 均为 `235859d7...`
- 治理状态：**未推送（NO `git push`），Gate E 维持 HOLD，Issue #30 维持 OPEN**。建议对 **R154 + R155** 合并开展一次独立只读技术复核。
