# Issue #29 阶段 3A · 原生 ACT 预检与真实调用

2026-12-11。接续 [6e4e133](https://github.com/jiuxia997-lab/ws-ai/commit/6e4e13346ef3eaa2f7e912b2a38fe59a8ff0069e)。实现断点 [5bc5f25](https://github.com/jiuxia997-lab/ws-ai/commit/5bc5f25d275247258996921fe6176af6ac60bd02)。依据 [阶段三状态机设计](native-act-phase3-design.md)。

## 实现范围

- 实验入口要求原生协议、`ActEnumerate` 与 `ActExecuteExperiment` 同时开启。探针工具还要求指定模型席位。默认配置继续把模型 ACT 交给教师。wire v1/v2、动作编码 v2、Arena 权重 v3 及地图哈希保持原版。
- 选中前保存当前回合、对局、座位、卡实例、槽位、原生 ordinal、效果对象、授予来源和完整语义快照。在实际 `UseAct` 调用前，同一 Unity 主线程重核这些条件。原生 `DeckCard.CanUseAct(CardEffect)` 是非公有方法，使用确切反射签名。对冻结 CH-0.7 程序集的 IL 核对确认它检查发动要求、次数和 `CanPayCost`。随后要求当前 `GetActionList` 仍唯一提供这个效果对象。不能仅以费用或卡号相同选取能力。
- 桥接回复须匹配本会话、对局、决策编号与有效候选索引。决策消耗标记拒绝重复请求，活动上下文阻止同局的调用重入。协程用 `finally` 清理，以身份保护新上下文不受旧协程清理影响。阶段已变或重复请求时直接退出。一个主阶段从实验调用返回后即退出该主阶段，期间不补发 ACT 给教师。调用已开始后只写诊断，不生成结算回执。
- 实验局在 reset 标记时即排除训练资格。未完成回执契约的 ACT 即使有格式和内容相符的候选回执，也由 Audit 整局隔离。逐条区分禁用时教师接手、预检拒绝和实验未结算；Shadow 只核对可投影帧的推理与对应标记。候选未知继续整帧拒绝。

## 取证与反例

| 场景 | 本轮证据 |
| --- | --- |
| 同卡多能力 | 最终 DLL 自然局中有 9 个帧显示同一 BRD/W139-001 实例同时提供 ordinal 1 和 2。4 次实际实验调用均选择 ordinal 1（Python 编码索引 1），均有协程返回诊断。未取得选择 ordinal 2 的原生调用证据。 |
| 错误实例、槽位和陈旧候选 | 现有 v2 测试拒绝错实例、槽位和身份。用最终 DLL 的隔离反射夹具验证错玩家、缺快照以及旧活动上下文不阻塞下局。正式 Python 规则测试保留同卡号换实例、横置、库存与弃牌变化后拒绝陈旧动作的用例。 |
| 授予撤销 | 预检要求当前效果列表仍保存原对象与授予来源，来源或快照变化即拒绝。既有合成语义测试验证授予来源变更。此轮没有定向制造原生授予撤销；自然 ALL/S127-029 撤销证据仍缺。 |
| 次数耗尽和费用不足 | 冻结程序集的原生判定包含次数、激活条件与费用。既有正式规则用例覆盖计数、回合恢复及非法费用。此轮没有在实盘把一个已发出的候选定向耗尽次数或移除费用。 |
| 重复请求 | 隔离反射夹具验证同一决策重复触发、同局活动上下文重入、拒绝后再次调用、跨局上下文隔离。每次自然选择的诊断只有一次调用。 |

自然局、实际 DLL 反射夹具、Python 合成数据和既有实卡规则夹具各自独立记账。反射夹具没有启动 Unity。原生费用、效果与结算回执验收仍留给后续阶段。

## 最终 DLL 的限量原生对局

| bd2 对 tuizi | 终局 | 决策 | Shadow 通过 / 拒绝 | 实验 UseAct 调用 / 返回 | 带 checkpoint 的准入样本 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基线，P1 模型 | 1/1 | 52 | 52 / 0 | 0 / 0 | 42 |
| 实验，双模型席位，第 1 局 | 1/1 | 140 | 138 / 2 | 4 / 4 | 0 |
| 实验，双模型席位，第 2 局 | 1/1 | 123 | 119 / 4 | 0 / 0 | 0 |

三局 0 截断。实验两局均被 Audit 隔离，共 263 个决策。Shadow 六条拒绝均为 `unmapped_act`，在调用前明确交教师。另有先行 DLL 的实验自然局 118 决策，其中一次 BRD ordinal 1 调用及返回，Shadow 全部通过，0 准入样本。协程返回不代表费用或效果已结算。

## WinError 10054

启动器记录终局观察和终止 Unity 时间，策略服务记录等待新请求、写回复或 EOF、已发送回复数与 UTC。四个捕获到的自然批次断线事件均在观察到终局约两秒后，且在启动器记录终止 Unity 后 19.0–26.5 毫秒发生。策略服务均处于等待新请求状态，回复数与预测记录相符。这些记录符合终局后强制关闭客户端造成的连接重置。没有观察到本批次运行中的桥接断线。

单独使用本机策略服务测试 TCP：正常关闭写端得到 `eof`，此前已发送 1 条回复；发送请求后主动复位连接，在 `write_reply` 得到 10054，该连接已发送 0 条回复。同一错误码可能对应关闭与丢失正在处理的回复，须结合阶段和终局证据。此轮不对以往所有 10054 的发生时点作推断。

## 测试复现

Python 3.12.16、torch 2.15.0+cpu、.NET SDK 8.0.401。Release 构建 0 错误，1 条既有 `RemoteAI._reflectWarned` 未使用字段警告。最终 DLL SHA256 为 `1cc45da61b00e7b1c300fed6a5322458d53afc29038c48a8d3bc7ad8a9a476b4`。原对局夹具权重 SHA256 为 `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74`。

完整 unittest 96/96；正式引擎 67/67；路径测试 13/13；最终 DLL 的反射预检 8/8。启动器无模型席位时拒绝开启实验模式。实验进程与监听端口均已退出。

```powershell
$env:WS_GAME_ROOT = $Client
python -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
python -B -X utf8 trainer/sim/test_engine.py
dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release --output $Build
pwsh -NoProfile -File tools/Test-NativeProbePaths.ps1
pwsh -NoProfile -File tools/Test-NativeActPreflight.ps1 -Plugin $Plugin
```

原生实验沿用 [隔离启动参数](native-probe-portability-issue28.md)。使用 `-Deck1 bd2 -Deck2 tuizi -ActProbe -TimeoutSeconds 110`。基线加 `-Seat 1 -Games 1`；实验加 `-Seat 3 -Games 2 -ActEnumerate -ActExecuteExperiment`。报告只分享脱敏结果。对局日志、连接时间和权重留本机。下一步由独立验收方核对 3A，然后等待 3B/3C 的任务授权。
