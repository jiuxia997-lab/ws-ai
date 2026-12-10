# FROZEN — 本目录已冻结（2026-12-09）

## 为什么

本目录的引擎（`modules: rules.py / effects.py / cards.py / state.py ...`）存在大量规则 bug，是另一位 AI 在 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay\trainer\sim` 中修复的。

修复规模（本目录 → 修正版）：

| 文件 | 本目录 | 修正版 |
|---|---|---|
| rules.py | 464 行 | 892 行 |
| effects.py | 529 行 | 1014 行 |
| cards.py | 416 行 | 487 行 |
| state.py | 271 行 | 326 行 |
| test_engine.py | 3.6 KB | 42 KB |

## 后果

本引擎上测得的一切数字**作废**，尤其是：

- `rl_ctx1` 引擎内 85.0%
- 启发式基线 52.3%
- 门限扫描 47–53%

同一个 `rl_ctx1.bc.pt` 在修正版引擎上是 **55.5%**（256 局、换座、Wilson CI），启发式镜像是 52.7%。两次结果的差异不能直接归因于某一个规则 bug 或回退策略。

## 现在用什么

- 训练/评估：`D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay\trainer\sim`；仓库内 `fixed_engine/` 同样是只读历史副本。
- 真实游戏验证：`trainer/*.ps1` + BepInEx 插件（CH-0.6）
- 历史数字：只保留真实游戏侧（V6 镜像 45.6%、bcv10 47.1%、迁移 27.3%）

## 允许的例外

只读研究用途（例如追溯旧实验的决策轨迹）可以 import 本目录，但必须在报告里标注“旧引擎，仅历史对照”。
