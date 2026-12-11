# D1.1 任务 A 交接与验证证据

2026-12-11 · Issue #29 · `feat/native-act-mapping` · 开发完成，待独立验收。开发基线为 `9bfda1897bd59b2f1af2b7ad6b9c791124f9e5a9`。

## 范围与结果

- Python 在支付后按实际休息室状态处理目标。覆盖可选空选、必选但无合法目标时效果落空、名称与角色过滤、费用带来的新目标、实例失效后的重新选择。规则文本驱动的必选路径限于当前识别的单张休息室回手形式。
- 原生保留现有 FixtureAct 门禁及能力准入。定向夹具使用原生选择器收到的合法选项数和实例，校验实际费用、移动、最终手牌与结算队列。审计拒绝有合法目标时伪报空选以及实例不一致的回执。
- Python 正式模式从 101/101 到 **104/104**。完整规则入口修改前后均为 **67/67**，0 跳过。插件 Release 构建成功。交接时使用已有结果。
- SFN/S108-017 有 Python 真实规则入口证据。OSK/S107-047 核对了卡文和命令。首批静态涉及的 12 条 ACT 不视作逐条验证范围。

## 原生定向证据

两场为同一冻结 CH-0.7、同一插件、同一夹具权重、同一牌组组合的独立运行，各 1 个正常终局，0 截断，各有 1 次实际 UseAct 请求和 1 条审计判定 `settled` 的回执。两回执均验证自身送入记忆区，效果和结算队列均完成。

| 场次 | 决策 | 原生合法目标 | 实例证据 | 其他 ACT 回退 |
| --- | --- | --- | --- | --- |
| [a3-target](a3-target.json) | 2 | 4 | 选中、移入手牌、最终留在手牌均为 token 1。临时区的两步移动保留为 `[1, 1]`。 | 决策 7、14、43，`unsupported_settlement` |
| [a3-empty](a3-empty.json) | 2 | 0 | 选择与目标移动均为空。 | 决策 28，`unsupported_settlement` |

两个 JSON 保留各自源日志的事件行号、原始 ACT 请求和回执字段、回退与终局事件、文件 SHA-256 及输入指纹。按运行及 `session/episode/seat/decision` 关联，禁止跨场拼接。这些是原始日志的可共享摘录。完整观测、完整对局轨迹和权重留在原机，摘录无法重跑依赖完整输入的 Audit。

`source=model` 为运行时来源字段。两局均启用了 `FixtureRecoveryCard`，证据仅用于定向验证。自然模型未复验，正式训练准入为 **0**。早期验证先暴露回执未识别选择点及空目标夹具准备不足，另一次启动时发现审计语法错误。下节所列命令对应修正后的定向运行。

## 复现入口

从仓库根目录运行。按 [3C 报告](../native-act-phase3c.md) 准备已核验的 CH-0.7、隔离副本和夹具 checkpoint，分别填入本机变量。插件重建后以实际 SHA-256 传入探针，原场次指纹见各自 JSON。

```powershell
& $Python -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
& $Python -B -X utf8 trainer/sim/test_engine.py
dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release --output $Build

$probe = @{
    IsolationRoot = $IsolationRoot
    SourceClient = $SourceClient
    Client = $Client
    Plugin = Join-Path $Build 'WsTrainPlugin.dll'
    Python = $Python
    Checkpoint = $Checkpoint
    CheckpointSha256 = '5A21F5B91DD51A87A9E983EF2BE179E5666B54B4350CB7BB859878867D1CDB74'
    Deck1 = 'xingta_actprobe'
    Deck2 = 'tuizi'
    Seat = 1
    Games = 1
    TimeoutSeconds = 65
    ActProbe = $true
    ActEnumerate = $true
    ActExecuteExperiment = $true
    FixtureRecoveryCard = 'STS/W140-024'
}
$probe.PluginSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $probe.Plugin).Hash
$target = Join-Path $IsolationRoot 'a3-target'
$empty = Join-Path $IsolationRoot 'a3-empty'
& ./tools/Run-NativeArenaProbe.ps1 @probe -Output $target -Port 18628 -NetworkPort 18629
& ./tools/Run-NativeArenaProbe.ps1 @probe -Output $empty -Port 18630 -NetworkPort 18631 -FixtureRecoveryEmpty
& $Python -B -X utf8 trainer/sim/summarize_native_act.py --checkpoint $Checkpoint $target $empty
```

## 接续

同伴先对照 Issue #29 的最新交接 SHA、分支和认领状态，再独立复核补丁、两个回执以及正式规则入口中的目标失效和合法空选。按协作规范认领后再写入。任务 B（复合费用整体预检）和 C（集中后的分轮选择与结算）尚未开始，须由负责人另行安排。Issue #29 保持开放。