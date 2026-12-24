# WS-AI R148 技术报告：R147 复核 P1/P2 全量收口、`ArenaNetV3` 首轮生产 PPO（`V3_clk → V3_1`）与首次 CH-0.7 192 局实机配对验证

- **分支**：`feat/issue30-r148-arenanet-v3-ppo-and-ch07`（基线 `82e730178502f5e369754814db33a76e137f3afc`）
- **状态**：Gate E 维持 **HOLD**，Issue #30 维持 **OPEN**；继续保留 **`R141_v2_P1`** 为现役三牌组基准（不晋升 `V3_clk`/`V3_1`），同时 **`ArenaNetV3`（`network_version=3`）已完成 Python PPO、独立 CLI 审计与 CH-0.7 实机全链路生产验证**

---

## 一、Stage 0：独立复核 P1/P2 前置收口

- **P1-01**：[tools/r134_independent_audit.py](../../tools/r134_independent_audit.py#L140) 将 `network_version == 2` 修正为 `>= 2`，消除 `ArenaNetV3` 在独立子进程审计中的误拒风险。
- **P2-01**：[trainer/sim/training_gate.py](../../trainer/sim/training_gate.py#L1519-L1533) `_verify_encore_climax_cleanup` 早离场分支补齐 `type(clear_row["seq"]) is int` 与 `isinstance(clear_move, list) and len(clear_move) == 3`，并在 [test_r143_encore_l1.py](../../trainer/sim/test_r143_encore_l1.py) 补齐对应反例。
- **P2-02**：[trainer/sim/ppo_trainer.py](../../trainer/sim/ppo_trainer.py#L856-L860) `PPOUpdater.__init__` 显式禁止 `card_id_dropout_p != 0.0`，并在 [test_r147_arenanet_v3.py](../../trainer/sim/test_r147_arenanet_v3.py) 补齐回归测试。

---

## 二、Stage 1 & Stage 2：`ArenaNetV3` 首轮受控 PPO（`V3_clk → V3_1`）与双 576 留出

- **PPO 输出**：`D:\temp\ws-d11-native-9bfda18\r148\ppo_from_V3clk\r139_v2_V3_1.pt`（SHA `0b98541fd483bb4f5e9d6588155d48f51c45a9cb9240cef9dcaee31cec936218`），1,152/1,152 局（104,733 转移，36 分片，种子 `196110149..196111300`），独立子进程 CLI 审计通过（`audit_sha=0574f3f1e8a9c9b3...`），410 步更新、`kl=0.00063`、`R113_EV=0.1429`、零回滚。
- **双 576 对 Python 留出**（[tools/r148_eval_dual_holdout.py](../../tools/r148_eval_dual_holdout.py)）：
  - `P1`：Dev `64.24%` / Confirm `61.98%`（合并 **63.11%**）
  - `V3_clk`：Dev **`64.41% (+0.17 pp)`** / Confirm `61.28%`（合并 **62.85%**）
  - `V3_1`：Dev `61.63%` / Confirm **`62.15% (+0.17 pp, tuizi +2.08 pp)`**（合并 **61.89%**）

---

## 三、Stage 3：`ArenaNetV3` 首次 CH-0.7 实机 96 组配对验证（192 局，`P1` vs `V3_clk`）

脚本：[tools/r148_eval_ch07_v3.py](../../tools/r148_eval_ch07_v3.py)，隔离 R138 8-Worker（DLL `235859d7...`），全新种子 `1848124001..1848124096`，输出：`D:\temp\ws-d11-native-9bfda18\r148\eval_ch07_v3_192\eval_r148_ch07_summary.json`。

| 牌组镜像 | 共同有效对 | `P1 (v2)` 胜率 | `V3_clk (v3)` 胜率 | 配对差 (`V3 - P1`) | 翻转 (`V3>P1` vs `P1>V3`) | McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `airen_v2_mirror` | 30 | 21/30 (70.00%) | **23/30 (76.67%, `p=0.0052`)** | **+6.67 pp** | 3 vs 1 | 0.6250 |
| `tuizi_mirror` | 28 | 14/28 (50.00%) | 13/28 (46.43%) | -3.57 pp | 0 vs 1 | 1.0000 |
| `xingta_mirror` | 31 | 23/31 (74.19%) | 20/31 (64.52%) | -9.68 pp | 0 vs 3 | 0.2500 |
| **合计** | **89** | **58/89 (65.17%)** | **56/89 (62.92%)** | **-2.25 pp** | **3 vs 5** | **0.7266** |

- **全量有效局遥测**：`P1` `91/96 (63.74%, p=0.0115)`、`V3_clk` **`91/96 (62.64%, p=0.0206)`**；两端所有有效局 **`max_logp_err = 0.0`**，ACT 闭合 `73/73` 与 **`64/64 (100%)`**。
- **实机按等级 Clock 跳过率**：`P1` 为 Lv0 `0.5%` / Lv1 `0.0%` / Lv2 `0.0%` / Lv3 **`0.0% (0/119)`**；`V3_clk` 为 Lv0 `3.8%` / Lv1 `12.4%` / Lv2 `20.0%` / Lv3 **`21.1% (24/114)`**。

---

## 四、回归与资产保护

- **159/159 回归 PASS（零跳过）**（`test_engine.py` 98/98 + 10 组 `unittest` 61/61）
- **85/85 历史保护资产 SHA256 一致**
