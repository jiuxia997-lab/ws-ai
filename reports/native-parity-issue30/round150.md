# WS-AI R150 完整实验与工程报告：4 牌组 `ArenaNetV3`（`tuizi + xingta + airen_v2 + hyj`）全链路训练、192 局 CH-0.7 实机验证与 `mxd`/`8yfc` 卡组落盘

- **分支**：`feat/issue30-r150-4deck-arenanet-v3-hyj-training`（基线 `cbcd749923e90dd82c4bf4eda101eb23e3f9728a`）
- **状态**：Gate E 维持 **HOLD**，Issue #30 维持 **OPEN**；继续保留 `R141_v2_P1` 为 3 牌组现役基准，**正式产出首个 101 词表 4 牌组 `ArenaNetV3` 候选模型 `R150_v3_H2`（`3588ed0f...`）**

---

## 一、核心工程交付

1. **`ArenaNetV3` 无损词表扩容（`79 → 101`）**：[trainer/sim/arena.py](../../trainer/sim/arena.py) 新增 `extra_vocab` 无损热启动（新增 22 张 `hyj` 卡 embedding 零初始化、旧 79 卡输出漂移 `< 1e-6`），[trainer/sim/native_sync.py](../../trainer/sim/native_sync.py) 放行 `network_version >= 3` 的 `vocab >= 79` 唯一词表校验。
2. **4 阶段 4 牌组训练与评测管线**：
   - [tools/r150_hyj_bc_kl_anchor.py](../../tools/r150_hyj_bc_kl_anchor.py)（Stage 1 `P1 → V3_H0`）
   - [tools/r150_4deck_ppo.py](../../tools/r150_4deck_ppo.py)（Stage 2 4×4 平衡 1,024 局/轮受控 PPO + 无损 101 词表历史对手镜像 + 32 分片独立 CLI 审计 + 5 项失败回滚取证）
   - [tools/r150_eval_4deck_holdout.py](../../tools/r150_eval_4deck_holdout.py)（Stage 3 双 Python 留出）
   - [tools/r150_eval_ch07_4deck.py](../../tools/r150_eval_ch07_4deck.py)（Stage 4 CH-0.7 192 局 4 牌组配对实机）
   - [trainer/sim/test_r150_4deck_pipeline.py](../../trainer/sim/test_r150_4deck_pipeline.py)（5/5 PASS）
3. **官方 MCP 席位桥接器**：[tools/ws_arena_mcp_bridge.py](../../tools/ws_arena_mcp_bridge.py)（对接 `ws-arena.top` 官方 `/api/mcp` 席位，仅走官方合规接口，未开发天梯自动代打外挂）。
4. **新增 2 套桌面卡组落盘与摸底**：
   - [decks/ch07/mxd.txt](../../decks/ch07/mxd.txt)（SHA256 `1addf34b...`，`BDY/W135` + `BD/W125`，50 张、20 种唯一卡、0 缺失、0 `HandAction`）
   - [decks/ch07/8yfc.txt](../../decks/ch07/8yfc.txt)（SHA256 `a5ec0ebf...`，`PRS/S138` + `P3/SE46`，50 张、20 种唯一卡、0 缺失、0 `HandAction`）

---

## 二、R150 4 牌组 `ArenaNetV3` 实测训练结果

### 1. Stage 1：`P1 → V3_H0` 零遗忘锚定（102.78s）
- 产物：`r150_v3_H0.pt`（SHA256 `9947d653565a8aa44324d0882c1ea2afbab86a42b259e6e37f95af6cccb506e5`，`vocab=101`）
- `hyj` 验证集（2,174 帧）：NLL **`0.7782 → 0.2534`**，Top-1 **`83.49% → 90.71%`**，`choose` **`46.88% → 50.45%`**
- 旧 3 牌组验证集 KL：**`0.022453`**

### 2. Stage 2：2 轮 × 1,024 局 4×4 受控 PPO（`V3_H0 → V3_H1 → V3_H2`，28m09s，零回滚）
| 轮次 | 父权重 | 输出 SHA256 前 16 位 | 转移数 | 独立 32 分片 CLI 审计 | 更新步数 | Mean KL（Max） | `R113_EV` |
| :--- | :--- | :--- | ---: | :--- | ---: | :--- | ---: |
| `H1` | `V3_H0` | `b3f5ec072577ffb6` | 87,192 | PASS (`4bfcf8ff...`) | 341 | `0.00030` (`0.00174`) | `0.1415` |
| `H2` | `V3_H1` | `3588ed0f1f8cf603` | 85,945 | PASS (`8c3be0e1...`) | 336 | `0.00035` (`0.00175`) | `0.1382` |

### 3. Stage 3：双 Python 留出评估（4,352 局）
| 模型 | 全新 4×4 512 对总胜率 | 配对 vs `P1`（McNemar） | `tuizi` | `xingta` | `airen_v2` | `hyj` | 旧 3×3 Dev 576 对 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P1`（零样本 `hyj`） | `289/512 (56.45%)` | — | `56.25%` | `60.16%` | `60.16%` | `49.22%` | `370/576 (64.24%)` |
| `V3_H0` | `289/512 (56.45%)` | `+0.00 pp (p=1.000)` | `60.94%` | `63.28%` | `60.16%` | `41.41%` | `366/576 (63.54%)` |
| `V3_H1` | `296/512 (57.81%)` | `+1.37 pp (p=0.652)` | `62.50%` | `61.72%` | `63.28%` | `43.75%` | `359/576 (62.33%)` |
| **`V3_H2`** | **`302/512 (58.98%)`** | **`+2.54 pp (90 vs 77, p=0.353)`** | **`61.72%`** | **`66.41%`** | **`64.84%`** | `42.97%` | **`364/576 (63.19%)`** |

### 4. Stage 4：CH-0.7 192 局 4 牌组实机配对验证（原冻结 R138 DLL `235859d7...`，对保护版冻结 V6）
- **`V3_H2`（96 局）**：**75/96 有效**（`airen_v2` 32/32、`xingta` 16/16、`tuizi` 15/16、`hyj` 12/32 受冻结 C# 插件白名单限制），**`max_logp_err = 0.0`**，**`62/62` ACT 闭合**，`86` 次检索，`256` 次支付；总胜率 `44/75 = 58.67%`，其中 **`xingta_mirror` 达 `13/16 = 81.25% (p=0.0213)`**。
- **`P1`（96 局）**：68/96 有效，`max_logp_err = 0.0`，`77/77` ACT 闭合，总胜率 `41/68 = 60.29%`。
- **共同有效 64 组配对（`V3_H2 vs P1`）**：**`40/64 (62.50%)` vs `37/64 (57.81%)` = `+4.69 pp`（`10 vs 7, p=0.6291`）**，其中 `xingta +12.50 pp (3 vs 1)`、`airen_v2 0.00 pp (5 vs 5)`、`tuizi 0.00 pp (1 vs 1)`、`hyj 1/3 vs 0/3`。

---

## 三、`mxd` 与 `8yfc` Python Layered-v2 基线扫雷

使用冻结 `R141_v2_P1` 对两套新卡组各跑 32 局（镜像 + 对 `tuizi`/`xingta`/`airen_v2`）：
- **`mxd`**：`32/32` 局正常终局无崩溃（零样本 `P1` 胜 `15/32 = 46.9%`），`replay=0/32` 定位到 4 项待补齐通用规则原语：`OpponentChooseCardsFromTargets`、`Peek`、`TargetsContain`、`SendSelf BottomOfStock`。
- **`8yfc`**：`32/32` 局正常终局无崩溃（零样本 `P1` 胜 `11/32 = 34.4%`），`replay=1/32` 定位到 4 项待补齐通用规则原语：`//` 行内注释剥离（`//PopTargets`/`//PushTargets`）、`GainSpecialEffect FreeSideAttack`、`InSavedTargets`、`StockSwap`。
- 留待 **R151** 统一补齐这 8 项通用 WS 原语与正式单测，使 `mxd` 与 `8yfc` 达到与 `hyj` 相同的 100% Python Layered-v2 闭环。

---

## 四、全量回归与资产保护

- **`test_engine.py`**：**103/103 PASS，0 skipped**
- **11 组 `unittest` 套件**：**66/66 PASS，0 skipped**（合计 **169/169 PASS，零跳过**）
- **历史保护资产**（`r133/before.json`）：**85/85 SHA256 一致**
