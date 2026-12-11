# Issue #29 · 3C 原生 ACT 综合执行验收

接续 `fcc28c1a5e5fceca5bfa417d20d35615523ca06e`。本文件随 3C 实测更新。现有 [3B 复验](native-act-phase3b-revalidation.md) 是 BRD 两项的验收基线。

## 首个实测断点

- 冻结 CH-0.7、旧权重、四套牌分别以席位 1、席位 2 对阵固定的下一套牌，禁用实验执行。八局全部正常终局，21.3–33.7 秒。先跑默认基线，然后以相同阵容跑隔离的实验模式；后者在途。
- 使用独立支付作用域内原生库存牌从库存区进入休息室的事件，在 BRD 第一条 ACT 付费夹具注入观测故障。触发时自身仍在舞台，后续原生流程照常清理。一次完整实盘观察到一次支付和一次发动，结果 `failed_after_payment`，无成功回执、无重复发送、实验轨迹零训练样本。复跑还有一次初始主阶段无法表示全部候选，未进入 ACT，单列为未触发。
- STS/W140-024 第一轮实盘支付成功但回收证据缺失。实际回收路径是休息室 → 原生临时选牌区 → 手牌，增加按原牌实例关联两段移动。第二轮实盘观察到自身进入记忆区，回收选中令牌进入手牌并保持到结算，独立回执通过且正常终局。
- STS/W140-008 已实测 1 库存、横置、翻四中一和目标进入手牌。早期回执因回收选择与解释器实际消费的状态不同而拒绝，最新代码读取经原生 IL 哈希保护的选择恢复点，待复跑确认。
- 两个新增结算入口仅允许实卡定向夹具进入。支付、效果和队列完成证据需全部核对，实验轨迹仍不得进入训练。其他待复核能力仍停用。

## 核对入口

`tools/Run-NativeArenaProbe.ps1` 使用冻结客户端、隔离副本、固定权重与 65 秒局级上限。故障用 `-FixtureBrdAct 1 -FixtureBrdAnswer accept -FixtureActFault`，回收场景用 `-Deck1 xingta_actprobe -FixtureRecoveryCard STS/W140-024` 或 `STS/W140-008`。两组都需 `-Seat 1 -ActProbe -ActEnumerate -ActExecuteExperiment`。用 `trainer/sim/summarize_native_act.py --checkpoint <原权重> <对局目录...>` 汇总，不上传原始对局、权重或客户端。

当前为 WIP。STS/W140-001、ALL/S127-029、其余已映射 ACT、完整 3B 复跑和剩余边界场景仍待核查。
