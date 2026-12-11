# Issue #29 阶段 2.5B · Python ACT 正式模式

2026-12-11，从 2.5A 收尾断点 [`9dabae3`](https://github.com/jiuxia997-lab/ws-ai/commit/9dabae3575cfb85fe8af0e382c8d319d5a6321f5) 接续。协作记录见 [Issue #29](https://github.com/jiuxia997-lab/ws-ai/issues/29)。

## 能力绑定与规则

- Python 正式候选以 [Python ACT 清单](../trainer/sim/python_acts.py) 的 14 张卡、15 条能力为准。指纹包含能力类型、完整费用、指令和顺序、激活条件、次数与授予结构。授权的定义在当前卡块中必须唯一匹配。加入同费用异效果、重复语义、授予来源篡改和块顺序反转回归。
- [原生映射](../trainer/sim/act_map.py) 将 8 条完整原生语义键与各自的 Python 指纹、稳定编码索引绑定。协议 v2、地图哈希 `a231a0ceed0e3d220c9df42bbc2ce11cd16854321508cf5f9e988ed98ba13bde`、模型动作编码 v2、权重 v3 与 ArenaNet 结构保持原版本。原生投影状态仍为七条 `verified_executable` 与一条 `mapped`。`verified_executable` 在此记录 Python 规则执行证据，原生模型 ACT 执行仍关闭。
- 正式主阶段恢复此前六项失败涉及的 Emilia 集中、Puck 翻看与 RECALL。候选和执行均核对当前能力、费用、实例和槽位。保留历史 `legacy_acts` 显式兼容入口。正式模式与本阶段引擎测试使用默认配置。
- 解析原卡的 ACT 激活条件，包含 BRD 第二条 ACT 的站立要求。该 ACT 的费用位于效果内部，站立时可发动，明确保留玩家决定是否支付的步骤。STS/W140-019 的等级 3 分支按本机核验的 CH-0.7 程序集 `DeckCard.DoEffect` 的 Change 分支，将选中的卡站立置入来源离场前的槽位，复用已有入场和重算逻辑后完成增益。此修补仅覆盖该卡的已映射 ACT。
- STS/W140-001 复用现有复合费用解析与 `With RECALL` 匹配。实卡夹具中，费用只接受其他带 RECALL 的己方角色，选择的角色去记忆区，原卡保持在场，符合条件的牌库顶进入手牌。验证同回合不可重复、换回合恢复，以及记忆与标记合计超限时拒绝。该卡在原生映射中仍为 `mapped`。

## 主阶段实测

以下使用 CH-0.7 卡数据并通过 `Engine.main_phase` 选择动作，不直接调用能力效果作为执行测试。

| 卡与编码索引 | 测试断言 |
| --- | --- |
| BRD/W139-001 · 0 | 块重排后索引稳定，库存支付，横置，集中命中后选中翻看的卡，清空效果区 |
| BRD/W139-001 · 1 | 块重排后仍执行第二能力，确认后支付库存并自送休息室，过滤目标，选定角色及入场槽位。拒绝可选费用时保留库存与原卡 |
| STS/W140-008 · 2 | 库存、横置及集中，指定角色从休息室进手，另一候选留在原区 |
| STS/W140-013 · 1 | 自送休息室，双方各磨两张，命中高潮后过滤对手前列，选择一张回手并停止第二次选择 |
| STS/W140-019 · 1 | 自送休息室，3 级时选择正确手牌，在原槽站立入场，断言持续效果重算和本次 +2000 |
| STS/W140-024 · 0 | 自送记忆区，按特征筛选并收回指定角色，拒绝横置来源 |
| STS/W140-077 · 0 | 先选弃牌再离场，检索符合等级的角色，满足条件时再选休息室卡移动至记忆区 |
| STS/W140-001 · 2 | 已述 RECALL 复合费用、非合格目标、入手结算及限制 |

负例还覆盖库存不足、无手牌支付、横置、同卡号不同实例替换、运行时同回合次数耗尽，以及改动效果指令或授权来源后的绑定失败。

## 验证结果与复现

- ACT 映射与主阶段聚焦测试 17/17 通过。原 67 项引擎回归在正式默认模式 67/67 通过，含先前 6 项失败。PowerShell 探针路径测试 13/13 通过。
- 完整 Python 单元测试 92/92 通过，0 失败、0 跳过。
- 两份旧 checkpoint 均按原权重读取为 Arena v3 / 编码 v2。SHA256 分别为 `8450b744b27dbd35c7a946279500607e4bc25a972fb7b310d9a11f0f973bfce0` 和 `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74`。
- 复验本机已存原生证据。默认局 50 决策，38 条有 checkpoint 的准入样本，Shadow 0 失败。v2 诊断局 158 决策，Shadow 0 失败，6 次选择 ACT 后交教师导致 Audit 隔离，0 样本。本阶段没有新跑原生对局。原负责人运行 15 的逐决策证据仍未共享。

从仓库根运行，`$Client` 指向已核验的本机 CH-0.7 隔离客户端。审计命令和证据采样边界见 [2.5A 报告](native-act-phase25a-audit.md)。

```powershell
$env:WS_GAME_ROOT = $Client
python -B -X utf8 -m unittest discover -s trainer/sim -p test_act_map.py
python -B -X utf8 trainer/sim/test_engine.py --game-root $Client
$env:PYTHONPATH = "$PWD/trainer/sim"
python -B -X utf8 -c "import sys,unittest,test_recovery,test_deep_risks,test_act_map;from pathlib import Path;test_recovery.GAME_ROOT=test_deep_risks.GAME_ROOT=test_act_map.GAME_ROOT=Path(sys.argv[1]);sys.exit(not unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('trainer/sim',pattern='test_*.py')).wasSuccessful())" $Client
pwsh -NoProfile -File ./tools/Test-NativeProbePaths.ps1
```

## 验收边界

该断点待独立验收。Python 夹具覆盖已列出的结算路径。真实原生 ACT 的支付、效果与回执，及 ALL/S127-029 自然撤销证据仍无本轮结果。未开始 2.5C、阶段三、#30 或正式训练。
