# Issue #29 · 任务 A 与 3C 独立验收

核对基线 `abeaa02f15dd2715f6f646bf144d07dfa101328a`。验收修补 `367af9168dd0a3ae2d357ef76978e71027b9c6ac`。长期方向复核 [负责人确认的项目状态](https://github.com/jiuxia997-lab/ws-ai/blob/a8606022151a9ebfcbaee899b503bd41ac9b6089/PROJECT_STATE.md)，仍采用 Python 高速预训练、原生无头筛选与高保真微调、真实客户端对 V6 的既有路线。验收范围为 [Issue #29](https://github.com/jiuxia997-lab/ws-ai/issues/29) 的既有契约。

## 任务 A

任务 A 在已核实的规则和实盘范围内通过独立验收。复核覆盖 Python 正式 `main_phase` 和真实原生 `UseAct`：

- STS/W140-024 先支付，自身进入记忆，再读取当前休息室。规则要求有合法角色时选一张。合法选项为零时支付仍然成立、效果落空并继续主阶段。
- Python 的 `_search_impl` 在费用完毕后建立名单，收到旧答案时按对象身份重查，保留同名不同实例。SFN/S108-017 用正式主阶段验证付出的库存牌可以成为新回收目标。已失效目标导致重选，合法可选能力仍能空选。源码支持范围见 [任务 A 交接](../native-act-d11-a/README.md)。
- 独立复验发现原 `_act_settlement` 会接受「零合法选项、无移动」但同时含一个原生已选令牌的回执。以交接的 `a3-empty` 回执加入 `target_counts=[1], targets=[[77]]`，旧函数对原始与矛盾回执均返回 `settled`。修补让插件和审计拒绝已观察的选择令牌与回收选择冲突。新增断言覆盖零目标矛盾、正路径错实例、正路径相符。保留早期仅证明正路径的回执兼容和实验训练隔离。
- 原断点两局和修补 DLL 两局均正常终局。修补版决策 2 有目标局实际收到 4 个合法选项，选择、移动、最终手牌均是同一个令牌。空目标局合法池为 0，选择和效果移动均为空。两条回执均确认自身送记忆、费用提交、效果及队列完成，并继续同回合主阶段。

## 3C 整体验收

3C 满足 Issue #29 本轮约定的原有验收要求。结论覆盖既定 ACT 身份、合法菜单、自然模型选择、实际 UseAct、独立费用与效果结算、显式回退和失败隔离。仍由负责人和 ChatGPT 决定合并及后续阶段。

- 原生从当前席位各卡的合法菜单产生候选。映射绑定模板、实际实例、来源/槽、原生效果身份及双端语义指纹。发起前复核回合、实例、槽、授予来源与原生 `CanUseAct`。无法映射的整个决策委托教师。收到实际调度的能力重新生成身份，回执必须与原动作一致。
- 支付作用域、实际效果和队列完成独立观察。未启动时允许安全回退。调用后缺证据或异常的路径隔离，不以教师重复发动。保留 [3C 的八类定向实卡和部分支付故障证据](../native-act-phase3c.md)、[3B 的六组实盘回归](../native-act-phase3b-revalidation.md)。本轮独立复跑范围及历史实盘范围分开。
- 历史自然证据来自文档分支的独立批次。第二席决策 18 的预测、线上候选和回执均为索引 0，实例 82、BRD/W139-001 ordinal 1。日志第 268/276 行分别是一次调用和正常结算。实际付 1 库存并将来源送休息室，目标经真实入场在槽 4 结算。仅能用共享摘录交叉核对，原机完整轨迹未在本机取得，本轮的 Shadow 使用独立原始输入。[历史自然证据](https://github.com/jiuxia997-lab/ws-ai/blob/a8606022151a9ebfcbaee899b503bd41ac9b6089/reports/native-act-phase3c-brd-natural-excerpt.json)
- 本机自然正例：bd2 对 xingta，模型第一席决策 23 自主选索引 0。夹具全关。完整原始帧按原 checkpoint 重算，张量投影、在线 logits、索引及动作一致。原始日志第 317/318/326 行为候选、UseAct 请求和单一独立回执，付 1 库存及自送，选择同一目标从休息室入场并在索引 3 结算。第 328 行继续同席同回合主阶段，第 490 行终局。全轨迹 Shadow 45/45，训练记录为 0。[本机脱敏证据](brd-natural.json)

- 自然实盘缺陷：三次 BRD ordinal 1 在库存为 0 时仍被合法枚举和模型选中。原生 `DoEffect` 因内嵌费用不可付跳过询问，效果和队列结束，没有扣费或选择。旧桥接发起后给出 `evidence_missing` 并退出当前模型主阶段。修补保留原生候选、先做现有原生预检，再在零库存的已知观测盲区把选中动作在 `UseAct` 前交给教师。复跑第 5 号决策取得 `brd_optional_cost_unobserved_at_zero_stock`、明确教师回退、无调用及正常终局。支付可用时的两个自然结算和定向拒付仍通过。修补断点 `7b898df63d76d7acc7234c6c2f91dcb8772db641`。

### 实测分母

本轮 23/23 局正常终局，0 截断，0 条训练准入。自然批次共 17 局，四个牌组都实际担任了模型第一席与第二席。定向组六局独立统计，四局用于任务 A，两局用于 BRD 接受及拒付。定向局内出现的其他非脚本选择仍保留在该定向局分组。

| 自然分组 | 正常终局 | 原生 / 线上 / 可投影 ACT 候选 | 模型选中 / 发起 / 结算 | 可观察教师回退 / 决策机会 | 调用后隔离 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 零库存修补前 | 13/13 | 43 / 43 / 34 | 10 / 6 / 3 | 365 / 1014 | 3 |
| 零库存修补后 | 4/4 | 17 / 17 / 17 | 3 / 2 / 2 | 103 / 301 | 0 |

分母按真实主阶段候选出现次数计。整帧可投影才计入可投影项。回退机会是有决策编号的帧加未关联请求的教师回退，调用后隔离单列。修补前有三次 BRD 零库存调用后隔离，全部复核为同一种分支。修补后捕获 1 次已选零库存候选在发起前回退及 2 条自然成功结算。自然批次 Shadow 重算 852/861，未重算通过处为明确拒绝的一整帧未映射候选。原六类不含 ACT 的决策帧覆盖 `clock` 91、`main_action` 294、`climax_play` 95、`attack_choice` 187、`attack_mode` 102、`level` 51。

最终 DLL 的定向接受与拒付各发起一次被脚本标记的目标 ACT，分别取得 `settled` 和 `declined`，都继续同席同回合主阶段并终局。接受局后段还取得一个不同决策的自然成功回执，保留在定向场组。

## B、C 与剩余范围

- B 复核本轮实际涉及的原生 `CanUseAct`、`CanPayCost`、`PayCost` 和 Python `cost_plan`。定向实证包含库存、自送、横置、RECALL、库存不足、合法拒付和任务 A 的费用进区再检索。当前范围未取得需要改动复合费用预检的实战反例。通用资源交叉占用仍未做全卡池保证。保留现有实现。
- C 暂缓。集中按实际可观测行为及回执审计，本轮没有将分轮重写作为验收条件。以后依据真实多轮选择失配、回退和训练影响排期。
- 本轮自然成功覆盖 BRD ordinal 1。STS 新增契约继续限制为定向夹具。原生回执分布没有证明 39 系列或全部条件分支，也没有验证策略胜率。#30 与正式训练维持待命状态。Issue 保持开放。

## 环境与复现

- 冻结 CH-0.7 Assembly-CSharp SHA256 `ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7`。核验程序集 `DeckCard.CanUseAct` 的激活条件、次数检查及 `Player.CanPayCost` 调用。只读取了上游 `a65d11744d6e50598e167434a4724c027194dd63` 中的必要文件。源码复核独立费用、DoEffect 与队列，以及休息室检索和内嵌 PayCost 的条件分派。源码与冻结 DLL 的精确构建关系未获证明。[Player_Actions.cs](https://gitcode.com/WS-CN/CyberWS/blob/a65d11744d6e50598e167434a4724c027194dd63/Assets/Scripts/Player_Actions.cs) · [DeckCard_EffectResolution.cs](https://gitcode.com/WS-CN/CyberWS/blob/a65d11744d6e50598e167434a4724c027194dd63/Assets/Scripts/DeckCard_EffectResolution.cs)。权重 SHA256 `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74`。
- 基线 Release DLL `78a1e66af94e443a6840e0d5d54740936a8a6c030495a9e10e19fcb0fc201c57`。修补后 Release DLL `6508f2184c7d00326d72908ae00e2539d47c4d93c51c64ea530446887eb03a29`。含 BRD 门禁的最终 Release DLL `9e73fab64accd937f49361fcecd2e583040ce55c4a1d1ea5c1f07c4c939b93b6`。每局本地 `fingerprints.json` 保存牌表、权重、插件与配置哈希。原始日志及模型保存在本机。
- Python 104/104（基线与修补后），正式规则入口 67/67，路径 13/13，反射 16/16，Release 0 错误、同一条既有告警。历史 #28 v1 Shadow 44/44，保留动作编码 v2 和权重 v3。

```powershell
$env:WS_GAME_ROOT = $Client
& $Python -B -X utf8 -m unittest discover -s trainer/sim -p 'test_*.py'
& $Python -B -X utf8 trainer/sim/test_engine.py
dotnet build trainer/plugin/WsTrainPlugin.csproj -c Release --output $Build
pwsh -NoProfile -File tools/Test-NativeProbePaths.ps1
pwsh -NoProfile -File tools/Test-NativeActPreflight.ps1 -Plugin $Plugin
& $Python -B -X utf8 trainer/sim/summarize_native_act.py --checkpoint $Checkpoint $RunDirectories
```

原生按 [任务 A 复现脚本](../native-act-d11-a/README.md) 布置两局。有目标场保留合法池，空目标加 `-FixtureRecoveryEmpty`。自然批次关闭所有 `Fixture*`，使用相同权重、冻结程序集、隔离副本、`-ActProbe -ActEnumerate -ActExecuteExperiment -Games 1 -TimeoutSeconds 65`。
