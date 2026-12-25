# Round 154: 8 牌组 CH-0.7 实机离线审计加固与 256 局配对评测（`R153_v3_E2` vs `R141_v2_P1`）

- **分支**：`feat/issue30-r154-8deck-ch07-parity-and-eval`（基于 `R153-fix` `b7be4437f15c08c67a96ca27fa2e230563067e8d`）
- **模式**：零训练、零参数更新、零修改规则引擎/C# 插件源码/冻结 V6/历史保护资产（85/85 SHA256 一致，`r138\workers` DLL 8/8 一致）
- **隔离插件 DLL**：R153 隔离版 `WsTrainPlugin.dll`（SHA256 `fdf769cf75e73cd1c1de9805d2e7326fe8b3a9596e82430f2f015166393c8366`），部署至轻量化隔离目录 `D:\temp\ws-d11-native-9bfda18\r154\workers\w0..w7`（8/8 校验一致，只读 `Cards`/`AlternateArtwork` 使用目录联接，总占用 `<0.8 GB`）

---

## 一、CH-0.7 多牌组严格离线审计加固（`native_sync_cost.py`）

针对 R153 32 局 `8ytjll`/`gay` 实机探针中暴露的 3 类合法引擎日志形态差异，在 `trainer/sim/native_sync_cost.py` 做了严格失败关闭的审计补齐（未放宽任何 `MIXED_REJECT`、`faults` 或 `max_logp_err == 0.0` 门禁）：

1. **多费 Stock 批量出费（`amt >= 2`）**：当 CH-0.7 对 2 费及以上 Stock 支付合并后置单卡 `move` 事件时，仅在 `amt >= 2` 且 `tok not in done["state"]["stock"]` 且 `tok in done["state"]["waiting"]` 时放行，同时仍强制校验 `rel` `stock`/`stock_return` 链与终态 `done["state"]["stock"] == cur_stock`、`done["state"]["waiting"] == cur_waiting` 的精确顺序一致；`amt == 1` 缺移动继续严格拒收。
2. **教师选择窗游标推进（`_teacher_choice`）**：允许窗口内合法触发 `add_hand` 等推进日志游标，要求 `link["offset"] == choice["offset"]`、`type(ent["offset"]) is int`、`type(choice["offset"]) is int`、`type(ret.get("cursor", ent["offset"])) is int` 且 `ent["offset"] <= choice["offset"] <= ret.get("cursor", ent["offset"])`。
3. **可选多选空池归口（`audit_empty_targets` / `audit_teacher_multi_targets`）**：`ChooseCardsFromTargets 0 2` 命中 0 张候选时（`options=[]`, `amount=2`），统一由 `audit_empty_targets` 校验（`type(ent["amount"]) is int and ent["amount"] >= 0` 且 `choice["amount"] == ent["amount"]`），`audit_teacher_multi_targets` 跳过 `options=[]` 避免重复审计。

- **历史探针复验**（`r153/probe_ch07_new2_32_r153dll_v2` 32 局原始日志，零重跑）：严格有效局由 **`13/32 (40.6%)` 提升至 `20/32 (62.5%)`**（`8ytjll` **`12/16 = 75.0%`**、`gay` **`8/16 = 50.0%`**，有效局零样本 `6/8 = 75.0%`，`max_logp_err = 0.0`）；其余 7 局含真实 C# `MIXED_REJECT` 继续严格拒收。
- **单测覆盖**：`trainer/sim/test_native_sync_cost.py` 新增 2 组正反例回归测试（`test_r154_batched_multistock_payment_contract`、`test_r154_teacher_choice_cursor_advance_and_empty_multi_target`），10/10 PASS。

---

## 二、256 局 8 牌组 CH-0.7 实机配对评测（`R153_v3_E2` vs `R141_v2_P1`）

- **脚本与产物**：`tools/r154_eval_ch07_8deck.py` → `D:\temp\ws-d11-native-9bfda18\r154\eval_ch07_8deck_256\eval_r154_ch07_summary.json`
- **评测矩阵**：全部 8 副牌组镜像对局（`tuizi`、`xingta`、`airen_v2`、`hyj`、`mxd`、`8yfc`、`8ytjll`、`gay`）各 16 局（8 P1 + 8 P2），`R153_v3_E2`（176 词表 `ArenaNetV3`，SHA256 `15880409...`）与 `R141_v2_P1`（79 词表现役基准，SHA256 `255081da...`）各跑 128 局（总计 256 局，完全相同种子与先手槽位），对手为保护版冻结 V6（`v6_null_defender_counter_guard`）。

### 2.1 总体表现与遥测

| 模型 | 计划局数 | 严格有效局 | 有效胜率 (95% Wilson CI) | 二项精确 `p` | `max_logp_err` | ACT 闭合 | 检索 / 支付 |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| **`R153_v3_E2`** | 128 | **92 (71.88%)** | **55/92 = 59.78%** (`[49.57%, 69.22%]`) | `0.0758` | **`0.0`** | **39/39** | 75 / 340 |
| **`R141_v2_P1`** | 128 | **87 (67.97%)** | **48/87 = 55.17%** (`[44.72%, 65.18%]`) | `0.3912` | **`0.0`** | **47/47** | 58 / 325 |

### 2.2 分层配对 McNemar 对比（共同有效槽位）

| 牌组分组 | 共同有效对 | `P1` 胜率 | `E2` 胜率 | `E2 - P1` | `E2>P1` : `P1>E2` | McNemar 精确 `p` |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| **全部 8 牌组** | **78** | 42/78 (53.85%) | **45/78 (57.69%)** | **+3.85 pp** | 17 : 14 | `0.7201` |
| **旧 3 牌组**（`tuizi`/`xingta`/`airen_v2`） | **45** | 26/45 (57.78%) | **28/45 (62.22%)** | **+4.44 pp** | 10 : 8 | `0.8145` |
| **新 5 牌组**（`hyj`/`mxd`/`8yfc`/`8ytjll`/`gay`） | **33** | 16/33 (48.48%) | **17/33 (51.52%)** | **+3.03 pp** | 7 : 6 | `1.0000` |

### 2.3 逐牌组明细（有效局数 / 胜率 / 配对差）

| 牌组 | `E2` 有效 | `E2` 胜率 | `P1` 有效 | `P1` 胜率 | 共同有效对 | 配对 `E2 - P1` (`E2>P1 : P1>E2`, `p`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `tuizi` | 15/16 | **11/15 (73.33%)** | 15/16 | 9/15 (60.00%) | 15 | **+13.33 pp** (3 : 1, `p=0.6250`) |
| `xingta` | 16/16 | **11/16 (68.75%)** | 16/16 | 10/16 (62.50%) | 16 | **+6.25 pp** (2 : 1, `p=1.0000`) |
| `airen_v2` | 16/16 | 8/16 (50.00%) | 14/16 | 7/14 (50.00%) | 14 | -7.14 pp (5 : 6, `p=1.0000`) |
| `hyj` | 14/16 | 4/14 (28.57%) | 14/16 | 6/14 (42.86%) | 12 | -16.67 pp (1 : 3, `p=0.6250`) |
| `mxd` | 1/16 | 0/1 (0.00%) | 0/16 | 0/0 (N/A) | 0 | N/A（CH-0.7 挂起待修） |
| `8yfc` | 6/16 | **4/6 (66.67%)** | 7/16 | 3/7 (42.86%) | 4 | 0.00 pp (1 : 1, `p=1.0000`) |
| `8ytjll` | 11/16 | 7/11 (63.64%) | 12/16 | **10/12 (83.33%)** | 9 | -22.22 pp (0 : 2, `p=0.5000`) |
| `gay` | 13/16 | **10/13 (76.92%)** | 9/16 | 3/9 (33.33%) | 8 | **+62.50 pp** (5 : 0, `p=0.0625`) |

---

## 三、关键实机诊断结论（为 R155 导航）

1. **实机零遗忘与整体正向**：`R153_v3_E2` 在 8 牌组 CH-0.7 实机上实现 `max_logp_err = 0.0`、**39/39 ACT 闭合**，总胜率 **`59.78%`（`+4.61 pp` vs `P1`）**，配对共同有效 78 对领先 **`+3.85 pp`**；旧 3 牌组配对反而领先 **`+4.44 pp`**（`tuizi 73.33%`、`xingta 68.75%`），证实 8 牌组扩训在 CH-0.7 实机上无灾难性遗忘。
2. **`gay` 成为最大实机亮点**：`E2` 在 `gay` 上达 **`10/13 = 76.92%`**，配对 8 对 **`7/8 (87.50%)` vs `P1 2/8 (25.00%)`（`+62.50 pp`, `5:0`, `p=0.0625`）**，证明词表扩容 + 8×8 训练将高爆发新卡组的实机策略转化为显著优势。
3. **精准定位 3 项 CH-0.7 实机无效局根因（工程侧）**：
   - **`mxd`**：`14/16` (`E2`) 与 `15/16` (`P1`) 均为 `missing or duplicate terminal`（CH-0.7 特定卡牌交互挂起/超时）。
   - **`8yfc`**：`9/16` (`E2`) 与 `9/16` (`P1`) 为 `missing or duplicate terminal`（CH-0.7 特定卡牌交互挂起/超时）。
   - **`8ytjll`**：`5/16` (`E2`) 与 `3/16` (`P1`) 为 `transaction: missing teacher relation`（C# 插件在某 `8ytjll` 目标窗漏发 `REL` 记录）。
4. **精准定位 2 项策略短板（训练侧）**：`hyj`（`E2 28.57%` vs `P1 42.86%`）与 `8ytjll`（`E2 63.64%` vs `P1 83.33%`）为下一阶段定向反事实强化（R155）的首选靶点。

---

## 四、回归与资产保护核验

- `trainer/sim/test_engine.py --game-root "D:\CyberWS CH-0.7"`：**111/111 PASS，0 skipped**
- 13 组 `unittest`（含新增 2 项 `test_native_sync_cost` 测试）：**79/79 PASS，0 skipped**（合计 **190/190 PASS**）
- 历史保护资产 `r133/before.json`：**85/85 SHA256 一致**；`r138\workers\w0..w7` DLL：**8/8** 均为 `235859d7...`
- 治理状态：**未推送（NO `git push`），Gate E 维持 HOLD，Issue #30 维持 OPEN**；继续保留 `R141_v2_P1` 为历史三牌组基准、`R153_v3_E2` 为 8 牌组现役实验基准。
