# Issue #29 阶段 1 · 原生 ACT 证据采集报告

测试日期 2026-12-10。基线 `main = 8a999ebeb9c62af357beb535d8be563b8c280263`，工作分支 `feat/native-act-mapping`。Issue #29 的唯一写入权交接与认领见 [交接评论](https://github.com/jiuxia997-lab/ws-ai/issues/29#issuecomment-7588004485)。本轮只执行阶段 1：原生 ACT 证据采集。未启用模型 ACT 执行，未升级通信协议，未修改模型架构、动作编码或权重格式，未启动训练。

## 环境与指纹

| 项目 | 值 |
|---|---|
| CH-0.7 `Assembly-CSharp.dll` SHA256 | `ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7` |
| 探针插件 SHA256（最终 WIP 构建） | `95cc39fe8686656bf4ca418ec214c2ac61687ceb7ca0e941eefacf4c5ed38cba` |
| 协议夹具权重 SHA256 | `5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74` |
| 协议 / 编码 / 权重格式 | v1 / v2 / v3（未改动） |
| 隔离客户端 | 已核验副本，程序集哈希与 #28 一致 |
| 原始证据 | 本机隔离根下 `act-evidence-20261210-1..6`，未入库 |

运行 1—4 使用构建 `2a2f2b41d333f779ab747b31af2b932162d20dbb1ce1d9724b32119cd447be43`；之后仅为 `ActProbe` 关闭路径补回原有提前返回，探针开启路径未变，最终构建为 `95cc39fe…`，运行 5—6 使用最终构建复核。

牌表与配置哈希（每局 `fingerprints.json` 另存于本机输出）：

| 牌表 | SHA256 |
|---|---|
| xingta | `c5bc565c3114fee58cbef701fc970feedd45a39a1266ee80e2bb22716dd1098` |
| bd2 | `98140f29887559c3e9e1bfea67815136702a14edbfd22e0b5f0f40b8353aaa2e` |
| xingta_actprobe（新增探针夹具） | `d31eca661b5b381882cf42bc1aab94ce26cb99bda1ef9a8340b64406bc9ee942` |
| act_grant_probe（新增定向夹具） | `ee955cbbf4c29e8efe34e277162842408e90b873292726822141364626d8919f` |

## 本轮代码变更（WIP）

- [`trainer/plugin/NativeActProbe.cs`](../../trainer/plugin/NativeActProbe.cs)：新增只读探针，记录 `GetActionList` 的 ACT 候选、卡实例、`actNumber`、`effect.number`、运行时序号、费用/效果/激活条件哈希、origin、`GetActEffects` 快照和 applied 授予列表。
- [`trainer/plugin/NativeArena.cs`](../../trainer/plugin/NativeArena.cs)：`MainActions()` 在遇到未映射动作时先记录证据，扫描完当前可见卡后仍返回 `null`，整帧交教师；不启用 ACT 候选，不改变教师行为。
- [`trainer/plugin/Plugin.cs`](../../trainer/plugin/Plugin.cs)：新增 `ActProbe` 配置项，默认关闭。
- [`tools/Run-NativeArenaProbe.ps1`](../../tools/Run-NativeArenaProbe.ps1)：新增 `-ActProbe` 开关，写入隔离配置。
- [`trainer/sim/act_probe.py`](../../trainer/sim/act_probe.py)：证据汇总器，输出候选、回退分类、授予、首次快照、编号/费用碰撞风险。
- [`trainer/sim/test_act_probe.py`](../../trainer/sim/test_act_probe.py)：汇总器回归测试。
- `decks/ch07/xingta_actprobe.txt`、`decks/ch07/act_grant_probe.txt`：同系列探针夹具，用于提高多 ACT 与授予场景覆盖率。

## 测试与回归

| 检查 | 结果 |
|---|---|
| Python unittest（含 4 项新探针测试） | **53/53 通过** |
| CH-0.7 引擎回归 | **67/67 通过** |
| PowerShell 路径测试 | **13/13 通过** |
| 插件构建 | 成功，0 error；1 个既有未使用字段警告 |
| 原生 6 局 | 全部正常终局，0 截断 |
| audit | 全部 `verified_mixed`，0 failures |
| shadow | 全部通过，0 failed |

## 原生批次

| 运行 | 席位 | 牌组 | 请求/终局 | 墙钟 | ACT 探针帧 | 候选数 | 主阶段回退 | audit/shadow |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1（P1 受控） | xingta vs bd2 | 1/1 | 28.9s | 5 | 5 | 5，全部 UseAct | 61 帧 / 47 transitions，verified_mixed |
| 2 | 1（P1 受控） | xingta vs bd2 | 1/1 | 17.5s | 0 | 0 | 0 | 39 帧 / 30 transitions，verified_mixed |
| 3 | 3（双席受控） | xingta_actprobe vs bd2 | 1/1 | 20.6s | 11 | 16 | 11，全部 UseAct | 96 帧 / 80 transitions，verified_mixed |
| 4 | 3（双席受控） | act_grant_probe vs bd2 | 1/1 | 25.2s | 13 | 31 | 13，全部 UseAct | 136 帧 / 103 transitions，verified_mixed |
| 5（最终构建） | 3（双席受控） | act_grant_probe vs bd2 | 1/1 | 27.8s | 13 | 23 | 13：UseAct 23 条、HandAction 2 条 | 132 帧 / 107 transitions，verified_mixed |
| 6（最终构建） | 3（双席受控） | act_grant_probe vs bd2 | 1/1 | 28.3s | 16 | 35 | 16：UseAct 35 条、HandAction 2 条 | 143 帧 / 119 transitions，verified_mixed |

运行 2 没有抽到可上场 ACT，作为随机性负样本保留。运行 3 捕获 BRD/W139-001 同卡双 ACT；运行 4 捕获 STS/W140-001 授予 Act；运行 5 未捕获授予但记录了 HandAction 回退；运行 6 用最终构建再次捕获授予、双 ACT 与 HandAction。

## 关键证据

### E1. 真实 ACT 候选与实例身份

运行 1、3、4、5、6 共记录 110 条候选（跨帧重复），全部来自受控席位真实 `GetActionList`，最终均整帧交教师。代表性候选：

| 卡 | 实例 | 槽 | `actNumber` | `effect.number` | 运行时序号 | 费用 | granted | origin | Python 块 |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| STS/W140-077 | 49 | 0 | 1 | 1 | 1 | `Discard 1 Any &&& SendSelf WaitingRoom` | false | null | 0（支持） |
| STS/W140-008 | 95 | 0 | 1 | 1 | 1 | `1 RestSelf` | false | null | 2（未支持） |
| STS/W140-024 | 186 | 0/1/2 | 1 | 1 | 1 | `SendSelf Memory` | false | null | 0（支持） |
| BRD/W139-001 | 29 | 0 | 1 | 1 | 1 | 空 | false | null | 1（未支持） |
| BRD/W139-001 | 29 | 0 | 2 | 2 | 2 | `1 RestSelf` | false | null | 0（支持） |
| STS/W140-001 | 30 | 1 | 0 | 0 | 1 | `Send 1 Memory Other && With RECALL` | true | 自身 Cont，`effectNumber=0` | 2（支持） |
| STS/W140-013 | — | 0 | 1 | 1 | 1 | `SendSelf WaitingRoom` | false | null | 1（未支持） |

卡实例使用原生 `cardInstanceID`；效果身份由实例、运行时序号、效果类别/费用/文本哈希、origin 共同记录。STS/W140-001 的授予实例在运行 4 为 54、运行 6 为 30，语义一致。候选集合中未删除任何 Python 未支持的合法 ACT：`STS/W140-008`、`STS/W140-013`、`STS/W140-019`、BRD 空费用 Act 均原样进入证据帧，并导致整帧教师回退。

### E2. 同卡多 ACT 与两端顺序不一致

BRD/W139-001 的真实原生顺序：

1. `actNumber=1`，`effect.number=1`，运行时序号 1，费用为**空**；
2. `actNumber=2`，`effect.number=2`，运行时序号 2，费用 `1 RestSelf`。

而 Python `card.blocks` 的顺序是：

- 块 0：`Act`，`1 RestSelf`；
- 块 1：`Act`，空费用。

因此 **Python 支持的第一个 Act 块（块 0）对应原生 act#2，而不是 act#1**。先前“块下标 + 1 == act 号”的推断在 BRD 上不成立；两端顺序可能不同，不能用列表位置或编号相等做映射。

### E3. 授予 Act 的真实来源

运行 6（最终构建）捕获 STS/W140-001（实例 30，turn 3 首次在 `StageMiddle` 观察到；运行 4 的实例 54 给出同一语义）：

```text
runtimeOrdinal = 1
effect.number  = 0
category       = Act
cost           = Send 1 Memory Other && With RECALL
granted        = true
origin.id      = STS/W140-001
origin.instance= 30
origin.effectNumber = 0
origin.category= Cont
```

即：该 Act 由卡自身 Cont 效果授予；`number=0` 是 `ParseSingleEffect` 对授予效果的固定值，而运行时执行序号为 1。多个授予 Act 会共享 `number=0`，这正是 `actNumber` 不能作为身份的真实碰撞风险。

授予效果的 `effect.text` 为空，`textHash` 为 SHA256 空串；有效指纹必须使用 `linesHash`、费用、激活条件和 origin，不能只看文本字段。

### E4. 授予/能力列表变化

运行 6 的 `first_seen` 显示：

- 同名 STS/W140-001 在 Clock/Hand 的实例（如实例 26、28）`actEffects` 为空；
- 实例 30 首次出现在舞台时已带授予 Act（运行时序号 1，origin 自身 Cont）。

运行 4 的实例 54 也呈现同样模式。由于探针只在含 ACT/未表示动作的帧写事件，未捕获实例 30 在手上时的“授予前”快照。授予前后同实例的完整变化序列是阶段 2 应补齐的观测项；本轮已能证明授予来源、授予后列表内容和执行序号。

### E5. 主阶段未表示动作的真实分类

本轮 6 局中，`main_action / teacher_unrepresented_native_action` 回退帧内的未表示动作分类如下（一个帧可含多个动作）：

| 运行 | 主阶段回退帧 | 帧内未表示动作 |
|---|---:|---|
| 1 | 5 | 5 × UseAct |
| 2 | 0 | — |
| 3 | 11 | 16 × UseAct |
| 4 | 13 | 31 × UseAct |
| 5 | 13 | 23 × UseAct、2 × HandAction |
| 6 | 16 | 35 × UseAct、2 × HandAction |

结论：ACT 是主阶段未表示动作的主要来源；HandAction 也会触发整帧回退，不能把所有主阶段回退都认定为 ACT。其他决策类型（target、yesno、discard、use_effect 等）的 `teacher_unsupported` 与本项分开统计。此前 #28 的 3 次未知主阶段回退未被逐局重放，本报告不把它们直接等同于 ACT。

## 编号语义修正（评审补充点 2、4）

| 编号 | 基准 | 本轮证据 |
|---|---|---|
| Python `block_index` | 0 基，全部块 | BRD 支持块 0（`1 RestSelf`） |
| `CardEffect.number` / `actNumber` | 1 基，written Act/Act_Backup；授予为 0 | BRD act#1/2；STS/W140-001 授予为 0 |
| `GetActEffects().IndexOf+1` | 1 基运行时列表，含授予 | BRD 1/2；STS/W140-001 授予为 1 |

- 撤回此前“9/11 编号不同”的原始统计：它比较了 0 基块下标与 1 基 act 号，基准不一致。
- 此前说“4 张卡 Act 位于第二个块”应更正为：这些卡在 Python 块列表中 Act 位于**第一个块（下标 0）**。评审指出的这一点正确。
- 但 BRD 的原生证据进一步表明：即使 Act 是 Python 第一个块，它也可能对应原生 act#2。**数值相等只是巧合，不是映射规则。**
- 真正的编号碰撞风险：同一实例多个授予 Act 共享 `number=0`（运行 6 的 STS/W140-001 7 条候选、运行 4 的 5 条候选均为 `effectNumber=0`，汇总器标记 `granted_zero_collision`）。

## 对评审补充问题的处理

1. **协议 v2 与权重兼容**：确认 `trainer/sim/arena.py:512-518` 将 v3 checkpoint 的 `decision_protocol_version` 与 `DECISION_PROTOCOL_VERSION` 强绑定。阶段 2 若升级通信协议，必须把**通信协议版本**与**checkpoint 元数据/编码版本**解耦，保留对既有 v3 权重的加载能力；不得删除检查或修改历史权重。本轮未改协议，未触发该问题。
2. **多能力映射到同一 Python `block_index`**：模型编码只看到 `ability_index`，不同的 `AbilityRef.id` 不能证明模型可区分。阶段 2 解析器必须要求映射单射；一旦两条原生能力映射到同一块，整帧拒绝并回退，不做任意选择。本轮样本未发现此类碰撞，但 BRD 顺序反转已证明位置映射不可靠。
3. **执行前合法性重核**：阶段 3 在 `UseAct` 入口第一次 `MoveNext()` 前重新核对当前合法性（仍在 `GetActionList`、卡实例/槽位、阶段/回合、`CanUseAct`、费用可支付），不仅比较效果对象和编号。
4. **编号统计更正**：已按上文修正“第二个块”的表述，并撤回原 9/11 统计。

## 失败与限制

- 运行 2 未出现 ACT，保留为随机性负样本；未扩大实验规模。
- 运行 1—3 未出现授予 Act；运行 4 使用定向夹具后捕获。
- 同费用多 ACT 在本轮自然样本中未出现，仍需阶段 2 合成夹具。
- 授予前同实例快照未捕获；探针只写相关帧，阶段 2 应补全变化序列。
- `effect.text` 对嵌套授予效果为空，指纹需以 `linesHash`/费用/激活条件为主。
- 原始日志含对局信息，仅保存在本机隔离目录，未上传。

## 下一阶段接续入口

阶段 2 尚未启动，等待独立评审与授权。建议入口：

1. 用本轮证据为已观测卡建立 `act_map_v1` 条目：BRD/W139-001（两块顺序反转）、STS/W140-001（授予，origin 自身 Cont）、STS/W140-077、STS/W140-024、STS/W140-008（Python 未支持）、STS/W140-013（Python 未支持）、STS/W140-019（Python 未支持）。HandAction 的 2 条样本保留在运行 5/6 的原始 trace 中，阶段 2 不应把它归入 ACT 映射。
2. 先解决协议 v2 与 `load_checkpoint` 的兼容设计，再改 Python `project()` 和合法 ACT 枚举。
3. 增加同费用多 ACT 的合成夹具和块下标碰撞拒绝测试。
4. 执行回执状态机与执行前合法性重核在阶段 3 实现；本轮未启用模型 ACT 执行。

本报告随 `feat/native-act-mapping` 的 WIP 提交发布；完整提交 SHA 与远程核实结果见 Issue #29 的阶段 1 评论。
