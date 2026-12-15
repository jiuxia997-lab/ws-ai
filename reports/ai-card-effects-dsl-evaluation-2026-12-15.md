# WS-AI 专项研究报告
## AI 辅助卡牌效果生成与规则解释器效率评估

**研究日期：2026-12-15**  
**研究性质：只读源码审查、卡牌数据统计、技术路线评估**  
**建议结论：保留现有规则引擎，优先研究确定性 DSL 编译与验证，暂不实施 AI 全卡池生成。**

---

# 一、核心结论

经过对 WS-AI 现有源码、CyberWS 原始卡牌数据、原生效果解释器及近期实验报告的检查，我认为项目确实存在显著降低开发成本的空间。

但最有价值的突破口，是充分利用现有 CyberWS DSL 中已经存在的结构化规则信息。

**WS-AI 实际上已经拥有一套相当完整的卡牌能力描述语言和一套部分实现的执行系统。**

目前最大的成本集中在以下方面：

1. Python 对原生效果命令的语义支持不完整。
2. 已实现的命令存在参数、条件和上下文限制。
3. 部分能力缺乏独立的规则正确性证明。
4. 特殊费用、动态授予、延迟效果和复杂时序难以验证。
5. 现有字符串解释器难以自动分析每张卡的真实支持程度。

AI 可以帮助解决其中一部分问题，尤其是规则差异分析、特殊能力归类、转换失败诊断和测试设计。

但是，直接让 AI 重新阅读四万多张卡牌的自然语言文本，再生成一套独立 JSON 效果定义，我认为现阶段缺乏足够的投入产出依据。

### 最终建议概览

| 研究方向 | 建议 |
|---|---|
| 保留 CyberWS 原始 DSL | 必须 |
| 保留现有 Python 规则引擎 | 必须 |
| 保留原生引擎作为独立验证来源 | 必须 |
| 建立确定性 DSL 解析与结构化表示 | 值得小规模验证 |
| 建立第二套完整规则解释器 | 不建议 |
| AI 批量生成全卡池 AST | 暂不建议 |
| AI 辅助识别特殊规则和转换缺口 | 推荐实验 |
| AI 辅助生成差分测试和反例 | 推荐实验 |
| AI 直接决定规则正确性 | 禁止 |
| 立即改变当前 Trainer 开发路线 | 不建议 |

**最值得验证的假设是，通过确定性解析和共享效果原语，可以让一次规则开发成果覆盖大量卡牌，同时减少逐卡维护成本。**

---

# 1. WS-AI 现有卡牌效果系统的真实架构

## 1.1 本次调查基线

本机仓库与远程开发分支存在版本差异，因此本次分别进行了核对。

| 项目 | 实际检查结果 |
|---|---|
| 仓库 | `jiuxia997-lab/ws-ai` |
| 开发分支 | `feat/independent-engine-parity` |
| 本机提交 | `46a6573f7b0efc174adf6f21a8ebbdccbd7966aa` |
| 本机阶段 | R14 |
| 本次核对的远程最新提交 | `b5879d38466e93db2f5584b70d221fa634cc87b3` |
| 远程阶段 | R41 |
| main | `e6381af23ce8e9695166ab16c26605c39e78baaa` |
| 原生客户端 | CyberWS CH-0.7 |
| 原生源码参考提交 | `a65d11744d6e50598e167434a4724c027194dd63` |

原生核心程序集 SHA256 为：

```text
AD39BF8EA8C4C05FAE8708B22F35247B1C741E77076945F9FA0DB7A1276F6BD7
```

本次核实了远程与本机的卡牌解析、状态管理、ACT 绑定及相关正式测试文件。部分核心文件完全一致，远程版本的 `effects.py` 和 `rules.py` 增加了执行观测、支付审计及相关安全控制。

本次没有将 R14 本机代码误认为 R41 最新执行环境，也没有将参考原生源码与本机程序集假定为完全一致的构建产物。

主要源码入口：

- [远程 trainer/sim 目录](https://github.com/jiuxia997-lab/ws-ai/tree/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim)
- [cards.py](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/cards.py)
- [effects.py](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/effects.py)
- [rules.py](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/rules.py)
- [state.py](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/state.py)
- [CyberWS 原生源码仓库](https://gitcode.com/WS-CN/CyberWS)

## 1.2 当前实际执行架构

```text
CyberWS CardData.txt
          │
          ├── 卡牌基础属性
          ├── 卡牌规则文本
          ├── Auto / Act / Cont
          ├── Event / Backup
          └── CommonEffects 宏
                    │
                    ▼
              cards.py
          解析、展开、能力提取
                    │
                    ▼
              CardDB / Block
             卡牌与效果定义
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       rules.py          python_acts.py
    时序与规则入口          act_map.py
    合法动作与触发          ACT 身份绑定
          │                   │
          └─────────┬─────────┘
                    ▼
             EffectRuntime
               effects.py
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
         Ctx              Engine.ask
     效果执行上下文          玩家或模型选择
          │                   │
          └─────────┬─────────┘
                    ▼
                state.py
             实际游戏状态变化
                    │
                    ▼
        审计、执行证明、训练准入
```

这意味着项目已经具备卡牌数据、规则描述、执行器、决策接口和状态管理之间的分层。

如果现在整体重建 AST 系统，需要重新处理大量已经解决的问题。

---

## 1.3 cards.py 如何解析卡牌

重点位置为 `cards.py` 第 88、131、253、299–439 行附近。

现有解析器已经能够处理：

- 卡牌类别、卡号、名称、颜色、等级等基础信息。
- AUTO、ACT、CONT 等不同能力块。
- 能力的触发条件。
- 能力费用。
- 发动限制。
- 每回合使用次数。
- 嵌套能力。
- 动态授予能力。
- CommonEffects 宏。
- 部分特殊卡牌能力关联。

Python 内部已经存在结构化的能力块表示。

其逻辑大致相当于：

```text
Block
├── label
├── arg
├── body
├── rules_text
├── activation_requirement
├── uses_per_turn
└── granted
```

其中，`body` 仍主要保存 DSL 字符串行。

**现有架构已经完成了一部分 AST 化工作。**

缺少的主要是将能力体内部的命令、参数、条件、作用域和控制流进一步结构化。

没有必要从卡牌基础属性开始重新设计。

---

## 1.4 CommonEffects 的实际价值

本机实际读取的 CommonEffects 宏表包含 **238 个宏键**。

文件 SHA256 为：

```text
c5930fe96e9afe426cb681fc728d36b21df50b89c699ea77f4e80fd098d36b14
```

现有实现可以进行：

- 参数替换。
- 嵌套宏展开。
- AUTO、ACT、CONT 等能力生成。
- 能力体内部宏展开。
- 递归深度限制。

本次统计发现：

| 指标 | 数量 |
|---|---:|
| 宏定义键 | 238 |
| 在已加载卡牌中识别出的顶层宏名称 | 196 |
| 顶层宏调用 | 17,838 |
| 未经过当前顶层类别展开路径的宏名称 | 170 |
| 对应宏调用 | 10,849 |
| 涉及卡号 | 9,961 |

部分高频宏如下。

| 宏名称 | 调用次数 |
|---|---:|
| HandEncore | 632 |
| 500Assist | 626 |
| LevelAssist | 410 |
| PowerOnMyTurn | 323 |
| Bond1 | 255 |
| DrawClimax | 207 |
| ShotClimax | 145 |

这里需要特别谨慎。

未通过当前宏展开路径，不一定意味着规则完全缺失。例如部分机制可能已经通过主规则、特殊处理或其他能力定义执行。

但这说明，未来的覆盖率调查必须同时检查宏展开、规则入口和执行器三个层面。

**AI 批量重写卡牌之前，应优先检查这些现有宏到底能够覆盖多少真实规则。**

---

## 1.5 EffectRuntime 如何执行效果

重点位置为 `effects.py` 第 325–847 行。

现有处理流程主要为：

1. 创建效果执行上下文。
2. 读取 DSL 字符串。
3. 分离命令名称和参数。
4. 根据命令进入对应分派分支。
5. 处理条件、支付、选择和状态变化。
6. 通过生成器暂停和恢复执行。
7. 递归执行子效果。
8. 记录无法处理的命令。

例如：

```text
PayCost 1 RestSelf
{
    Brainstorm 4
    PerClimax
    {
        SearchWaitingRoom ...
    }
}
```

这一类能力已经可以由控制流、费用和基础效果原语共同表达。

因此，将它重新转换成 JSON，并不会自然增加规则执行能力。

只有当新表示能够减少重复解析、暴露缺失语义或提高验证效率时，转换才有实际价值。

---

## 1.6 Ctx 如何保存执行上下文

`effects.py` 第 103 行附近的 `Ctx` 是整个项目的重要基础。

它已经承担了以下职责：

| 上下文 | 作用 |
|---|---|
| source | 发动能力的卡牌实例 |
| owner | 能力控制者 |
| other | 关联的其他卡牌 |
| targets | 当前目标 |
| saved | 暂存目标 |
| revealed | 查看或展示中的卡牌 |
| brainstormed | 集中过程中处理的卡牌 |
| x | 动态数值 |
| yes_no | 是否选择发动 |
| usage_key | 使用次数身份 |
| resonated | 特殊支付及相关目标上下文 |
| stage_departures | 舞台离场信息 |
| unsupported | 无法完整执行的命令 |

这说明，复杂能力的真正困难经常发生在多个步骤之间。

例如：

```text
选择角色
→ 暂存角色
→ 将另一张卡移入思出
→ 检查原目标是否仍然存在
→ 对原目标赋予能力
→ 在指定时点撤销
```

即使 AI 完全正确地生成了这些节点，执行引擎依然需要处理实例生命周期、区域变化、触发队列和失效判断。

现有 `Ctx` 应当继续复用。

---

## 1.7 rules.py 与 state.py 的职责

### rules.py

主要入口如下。

| 位置 | 功能 |
|---|---|
| 第 72 行附近 | 持续效果刷新与缓存 |
| 第 166 行 | AUTO 触发 |
| 第 270 行 | 牌库刷新 |
| 第 430 行 | 手牌能力入口 |
| 第 434 行 | 主阶段合法动作 |
| 第 465 行 | 可支持的 ACT |
| 第 535 行 | 主阶段实际执行 |
| 第 952 行附近 | Trigger Check 相关触发 |

目前正式 `hand_actions()` 仍有明确的支持边界。离线验证过的手牌能力不能直接等同于正式训练环境已开放。

### state.py

第 290–341 行附近的区域移动逻辑负责：

- 卡牌实例移动。
- 舞台区域变化。
- 舞台版本变化。
- Marker 离场。
- 动态授予能力失效。
- 使用次数清理。
- 卡牌实例关联状态更新。

这些机制不能被 AI 生成的 `move` 节点绕过。

统一 IR 如果实施，所有真实状态变化仍应调用现有状态管理入口。

---

## 1.8 ACT 身份映射

当前 ACT 实现已经具备重要的安全基础。

`python_acts.py` 中的能力指纹考虑了：

- 原始能力文本。
- DSL 能力体。
- 费用和发动参数。
- 授予信息。
- 父能力来源。
- 每回合限制。

`act_map.py` 进一步管理原生与 Python 两端的身份关系。

本次实际核对结果为：

| 指标 | 数量 |
|---|---:|
| 已加载 ACT 能力块 | 4,970 |
| 具备当前 Python 精确绑定的 ACT 能力块 | 20 |
| 原生映射涉及卡牌模板 | 7 |
| 映射条目 | 8 |
| verified_executable 条目 | 7 |
| mapped 条目 | 1 |

现有映射 SHA256：

```text
a231a0ceed0e3d220c9df42bbc2ce11cd16854321508cf5f9e988ed98ba13bde
```

20 个 Python 绑定不代表 20 个能力已经完成原生执行验证，7 个原生已验证条目也不能直接外推到所有相似能力。

**即使未来 AI 生成了四千多个 ACT 定义，现有身份、候选、费用和执行证明要求仍然必须保留。**

---

# 2. 现有 DSL 命令实现情况

## 2.1 重新统计卡牌数量

历史调查中的约 43,365 张卡牌，需要根据实际统计口径修正。

本次对本机 CH-0.7 卡牌数据进行了只读解析统计。

| 统计口径 | 数量 |
|---|---:|
| 递归发现的 CardData.txt | 490 |
| 当前加载器路径模式覆盖文件 | 455 |
| 未被当前路径模式覆盖的文件 | 35 |
| 全目录匹配到的原始卡牌头 | 43,897 |
| 全目录不同卡号 | 43,771 |
| 当前加载目录匹配到的卡牌头 | 43,138 |
| 当前加载目录不同卡号 | 43,012 |
| Python 解析产生的记录 | 43,003 |
| Python 实际去重加载卡号 | **42,877** |
| Python 加载时出现的重复记录 | 126 |

不同卡号的差异主要来自两个方面。

- 759 个卡号位于当前加载路径模式没有覆盖的目录。
- 另有 135 个不同卡号虽然出现在已扫描文件的原始卡牌头中，但未形成独立加载记录。

其中发现了值得进一步核查的结构异常。

`VS/W50-010` 被解析出 162 个能力块，其解析结果内部还出现了后续 85 个卡牌头，涉及 `VS/W50-011` 至 `VS/W50-P62` 范围内的记录。

这表明至少部分数据存在能力块边界、原始格式或解析器兼容性问题。

原始卡牌头数量不能直接认定为有效卡牌数量，也不应让 AI 自动猜测缺失的边界。

### Python 实际加载的卡牌分类

| 类别 | 数量 |
|---|---:|
| Character | 35,746 |
| Climax | 4,914 |
| Event | 2,217 |
| **合计** | **42,877** |

### 能力块分类

| 能力类型 | 数量 |
|---|---:|
| AUTO | 37,973 |
| CONT | 17,584 |
| ACT | 4,970 |
| Effect | 2,504 |
| ACT_Backup | 237 |
| HandAction | 4 |
| **合计** | **63,272** |

其中包含 4,007 个授予能力块。

---

## 2.2 DSL 命令总数量

本次没有直接采用以前的 283 种命令统计。

我分别检查了原生程序集命令枚举、实际展开后的能力体及 Python 分派源码。

| 指标 | 数量 |
|---|---:|
| 原生 AutoActEffectLine 枚举 | 253 |
| 原生 ContEffectLine 枚举 | 89 |
| 两者重叠 | 43 |
| 合并去重 | 299 |
| 排除 OpenBrace、CloseBrace、Error | 3 |
| **本次规范命令全集** | **296** |
| 当前展开能力体实际出现的规范命令 | 231 |
| Python 分派比较涉及的命令拼写 | 109 |
| 与原生规范命令精确同名 | 98 |
| 其中实际出现在当前展开数据中 | 96 |

此外，展开后直接统计每行首词会得到更多名称，包括注释、卡牌属性、大小写异常、别名以及错误串入的字段。

因此不能把所有首词都算成 DSL 命令。

---

## 2.3 完整 DSL 命令分类结果

本次采用保守分类。

| 分类 | 定义 | 命令数 | 当前数据出现数 | 对应规范命令行出现次数 |
|---|---|---:|---:|---:|
| A | 存在实际规则入口验证 | 25 | 25 | 64,282 |
| B | 存在执行实现，充分验证不足 | 32 | 30 | 25,998 |
| C | 部分实现或存在特殊限制 | 34 | 34 | 147,244 |
| D | 空操作或明确不支持 | 7 | 7 | 12,582 |
| E | 通用解释器尚无同名执行实现 | 198 | 135 | 7,722 |
| **总计** | | **296** | **231** | **257,828** |

这里的 A 类表示至少找到实际规则入口或相应状态变化的验证锚点，不表示全部参数、所有卡牌和原生行为均已验证。

E 类也可能存在主规则中特定卡牌的替代执行路径。

该表适合识别开发优先级，不能作为整个游戏的规则正确率。

### A 类——已有实际规则入口验证的 25 种命令

```text
Question
Question_Obvious
MultipleChoiceQuestion
TargetSelf
TargetOther
SaveTargets
TargetTop
TargetBrainstormed
GainPower
GainSoul
LoseSoul
DrawCard
Discard
Mill
MillOpponent
Marker_FaceUp
MarkerTargetsUnderSavedTarget_FaceUp
TempLabel
RefundTimesPerTurn
UntilEndOfOpponentsTurn
Brainstorm
ChooseCard
SearchWaitingRoom
ChangeCost
LoseLevel
```

主要验证依据包括：

| 测试入口 | 验证内容 |
|---|---|
| test_engine.py 第 75 行附近 | Power、Soul 等属性变化 |
| 第 177–232 行 | 集中及后续效果 |
| 第 623 行附近 | Marker、宿主、目标保存 |
| 第 650–672 行 | 等级和费用修改 |
| 第 797 行附近 | STS/W140-001 动态能力 |
| 第 864 行附近 | BRD/W139-011 选择与次数返还 |
| 第 1307 行附近 | STS/W140-003 多分支选择 |
| 第 1443 行附近 | STS/W140-011 牌库处理 |
| 第 1632 行附近 | RZ/S55-E059 临时 Soul 修正 |
| test_act_map.py 第 341–436 行附近 | 正式 ACT 入口、集中、支付、目标及回收 |

### B 类——有实现但验证不足的 32 种命令

```text
TargetMarkersUnderTargets
FirstTarget
TargetBattleOpponent
TargetBottom
AddSavedToCurrentTargets
Exchange
ChooseNumber
TargetMyCharacterInBattle
ReverseTargets
GainLevel
MillBottom
MillOpponentBottom
Burn
Heal
Rest
Reverse
MoveToOpenPosition
Flicker
Marker_FaceDown
MarkerTargetsUnderSavedTarget_FaceDown
Revive
EndPeek
DontStand
SetXValue
SearchWaitingRoomForTarget
SetXToNumberOfCharacters
MultiplyXValue
ShuffleLocation
BlindStock
AddToXValue
OpponentMill
OpponentMillBottom
```

这类命令部分存在直接调用 `fx.run` 的测试，或者属于其他能力执行过程中的辅助步骤。

仍需要验证完整发动入口、状态变化和独立原生结果。

最后两种命令在当前实际展开能力体中未发现精确同名使用。

### C 类——部分实现或有限制的 34 种命令

```text
If
IfOther
IfTarget
IfThatCard
Else
IfOwner
TargetLocation
AddSelfToTargets
NarrowTargets
ChooseCharacterFromTargets
ChooseCharactersFromTargets
ChooseCharacterFromTargets_Optional
ChooseCardsFromTargets
PayCost
MoveCard
MoveCardToBottom
SearchDeck
SearchLocationForTargets
OpponentSearchLocationForTargets
RevealUpTo
PlaceOnStage
Peek
PeekTop
GainEffect
GainSpecialEffect
GainTriggerIcon
SelectableWithTriggerIcon
ForcePayCost
Reorder
RevealTargets
Repeat
PerClimax
Change
PutTheRestIntoTheWaitingRoom
```

这一类是我认为最应该优先投入的开发领域。

它们覆盖了大量卡牌使用的基础机制，同时存在真实的语义限制。

### D 类——空操作或明确不支持的 7 种命令

```text
AIChoice
Reveal
Message
OpponentMessage
View
Wait
StockSwap
```

需要区分它们的实际性质。

| 命令 | 当前性质 |
|---|---|
| AIChoice | 原生 AI 选择提示在 Python 中被忽略 |
| Message | 提示信息被忽略 |
| OpponentMessage | 对手提示信息被忽略 |
| Wait | 时间等待被忽略 |
| View | 未完整表达查看行为 |
| Reveal | 当前通用分支为空操作 |
| StockSwap | 明确加入 unsupported |

忽略界面等待和提示通常具有合理性。

忽略展示、查看或公开信息，则可能影响隐藏信息边界和模型可见状态，需要单独审计。

### E 类——当前数据实际使用但通用解释器缺少同名实现的 135 种命令

以下是完整清单。

```text
LosePower
SubtractFromXValue
DivideXValue
GainTrait
LoseTrait
TargetFacing
LoadTargets
TargetRemembered
GainName
GainColor
OverrideTriggerIconEffect
AddToOtherCardsTriggerIcon
CopyTraitsFrom
CanSendMarkersToPayForActEffect
CanSendMarkersToPayForAutoEffect
IncreaseMaxHandSize
ReduceAllAbilityCost
TargetOwner
CanSendMarkersToPayForEffectWith
CanSendMarkerInsteadOfStockForEventCostIf
NarrowToHighestPower
NarrowToLowestPower
NarrowToHighestLevel
CannotReceiveXOrMoreDamageFromAutoEffects
CopyNamesFromTargets
IncShotDamage
SetLevelMax
PushTargets
PopTargets
PushSavedTargets
PopSavedTargets
ChooseCharacter
ChooseMultipleCharacters
ChooseCharacters
ChooseCardFromTargets
OpponentChooseCardsFromTargets
OpponentChooseCharactersFromTargets
TargetAll
TargetCharacters
TargetSent
Bond
OpponentBrainstorm
Bounce
MoveCards
MessageOpponent
Stand
BurnSelf
RevealExactly
Sacrifice
OpponentDiscard
BlockOpponentEncore
BlockEncore
ChangeRested
OpponentView
ScheduleEffect
ScheduleEffectForTargets
ScheduleEffectWithTargets
ScheduleRepeatingEffect
BlockOpponentEvents
BlockOpponentClimax
BlockOpponentAct
BlockOpponentBackup
MoveToOpenPositionWithOpponent
MoveToOpenPositionWithoutOpponent
OpponentMoveToOpenPosition
ReorderOpponentsStageToMemory
SearchDeckForTarget
ReverseTargetOrder
AI_BecomeAttacker
SearchLocationForMultipleTargets
ClearTargets
LevelUp
SkipToEndPhase
Fusion
OpponentQuestion
OpponentQuestion_Obvious
OpponentPlaceOnStage
Sunder
CheckForEmptyDeck
RevealHand
RevealOpponentHand
OpponentMultipleChoiceQuestion
StopLoop
PushX
PopX
ExtraTurn
RememberSlot
PlaceOnRememberedSlot
ChooseCharacterToPlaceMarkersUnder
ChooseCharacterToPlaceMarkersUnder_FaceDown
CostOptions
SendToMemoryFaceDown
ForEachTarget
RemoveTrait
TargetRestedToPayCost
TargetFacingTargets
TriggerCheck
Shift
PlayEvent
PlayClimax
ChooseAct
GainChosenEffect
SkipTheBattle
OpponentChooseNumber
TargetNthCardFromBottom
TargetNthCardFromTop
MillUpTo
Refresh
OpponentRefresh
FlipFaceDown
FlipFaceUp
TriggerCustomEvent
TargetSentToPayCost
GainEffectUntil
ChooseAnyTrait
ChooseTraitFromTarget
RememberTargets
ExtraCounterStep
ShuffleTime
BecomeNewBattleOpponent
RemoveCurrentFromSavedTargets
AddCurrentToSavedTargets
ManualTimingTrigger
OpponentManualTimingTrigger
ChooseRandomTarget
MoveToFacing
TargetFormerMarkers
ResolveInAnyOrder
Option
ApplyEffectToPlayerUntil
WinGame
TargetCharactersBehindTarget
InsertCard
ShuffleTargets
FirstTargets
```

### E 类——原生命令枚举存在，但当前展开能力体未发现的 63 种命令

```text
GainJPName
ChangeColor
CannotMoveExceptBy
GiveOtherCardsTrait
GiveOtherCardsName
GiveOtherCardsNameInLocation
GiveOtherCardsAllOpponentsTraits
IncreaseOpponentMaxHandSize
SetXToLevelsGainedInPastTurns
SetXToLevelsOpponentGainedInPastTurns
NarrowToLowestLevel
ClockRestriction
OpponentClockRestriction
CannotReceiveXOrLessDamageFromAutoEffects
CannotReceiveXOrMoreDamageFromCardsWhere
CannotReceiveXOrLessDamageFromCardsWhere
CannotReceiveXOrMoreDamageFromEffectsWith
CannotReceiveXOrLessDamageFromEffectsWith
CannotReceiveXOrMoreBattleDamage
CannotReceiveXOrLessBattleDamage
OpponentCannotReceiveXOrMoreDamageFromCardsWhere
OpponentCannotReceiveXOrLessDamageFromCardsWhere
OpponentCannotReceiveXOrMoreDamageFromEffectsWith
OpponentCannotReceiveXOrLessDamageFromEffectsWith
OpponentCannotReceiveXOrMoreBattleDamage
OpponentCannotReceiveXOrLessBattleDamage
CardsInAreaLoseAllTraits
CardsInAreaLoseAllNames
CopyTraitsFromTargets
TargetThatCard
PopAndAddToTargets
ChooseCharacterOptional
OpponentReorder
ScheduleEffectUntilEndOfTurn
ScheduleEffectUntilEndOfTurnForTargets
ScheduleRepeatingEffectForTargets
ScheduleEffectUntil
ScheduleEffectForTargetsUntil
ChangeWithMarkerOwner
ShotTriggerDamage
ChooseAuto
ChooseCont
RearrangeStage
RearrangeOpponentStage
CopyAllAutoEffects
CopyAllAutoEffectsFromEachOther
CopyAllWrittenAutoEffects
CopyNamesFromSavedTargets
CounterStep
TargetMarkerOwner
RememberSlotFacingThis
TakeNoDamageFromAutoThisPhase
OpponentTakesNoDamageFromAutoThisPhase
ApplyEffectToOpponentUntil
ApplyContEffectLineToPlayerUntil
ApplyContEffectLineToOpponentUntil
ApplyContEffectToPlayerUntil
ApplyContEffectToOpponentUntil
CopyAllEffectsWith
LoseGame
InsertCardToBottom
RandomX
BurnWithClimaxCnt
```

这些命令暂时没有成为当前开发重点的充分理由。

### Python 额外支持或识别的 11 种拼写

它们没有计入上述 296 个原生规范命令。

| 分类 | 名称 |
|---|---|
| B | UntilEndOfTurn、OpponentSearchWaitingRoom |
| C | IfSelf、IfNot、TargetOpponent、GainPowerAll |
| D | TimesPerTurn、AiChoice、Text、MessageLine、SetTargets |

其中 `TimesPerTurn` 在能力体内为空操作，但卡牌解析与使用次数管理已经有其他处理路径。

---

## 2.4 哪些命令最值得开发

按照涉及的不同卡号统计：

| 命令 | 涉及卡号 | 当前分类 |
|---|---:|---|
| If | 22,162 | C |
| GainPower | 22,009 | A |
| PayCost | 12,533 | C |
| TargetLocation | 12,106 | C |
| MoveCard | 11,771 | C |
| NarrowTargets | 8,055 | C |
| ChooseCharacterFromTargets | 7,473 | C |
| SearchLocationForTargets | 6,139 | C |
| GainEffect | 4,813 | C |
| GainSoul | 4,580 | A |

从结果可以看出，条件、费用、区域、选择、移动及能力授予的改进，具有很大的复用潜力。

例如 `PayCost` 涉及 12,533 个卡号。

如果能够完善一组共享费用语义，其潜在收益可能远高于逐张生成数百张复杂卡牌定义。

但卡号涉及数量仍然不能直接换算成修复后新增的完整可执行卡牌数量。

---

## 2.5 最常见命令组合

以下按照同一能力块内相邻命令统计，过滤花括号，未将静态相邻关系视为真实运行轨迹。

| 相邻命令组合 | 出现次数 |
|---|---:|
| If → GainPower | 8,150 |
| TargetLocation → NarrowTargets | 7,357 |
| Question → If | 5,228 |
| ChooseCharacterFromTargets → GainPower | 3,881 |
| RevealTargets → MoveCard | 3,605 |
| If → PayCost | 3,569 |
| GainPower → GainSoul | 3,507 |
| Question_Obvious → If | 3,172 |

仅保留命令名称、忽略参数后的完整能力体组合：

| 命令序列 | 数量 |
|---|---:|
| If → GainPower | 6,124 |
| GainPower → GainSoul | 3,056 |
| PayCost → SearchDeck | 1,024 |
| If → Question_Obvious → If → Heal | 944 |
| PayCost → SearchWaitingRoom | 922 |
| If → LoseLevel | 864 |
| TargetLocation → NarrowTargets → AIChoice → ChooseCharacterFromTargets → GainPower | 808 |
| TargetLocation → NarrowTargets → SetXValue → MultiplyXValue → GainPower | 726 |

全卡池解析结果中还发现：

- 35,222 种按行去除首尾空白后的不同能力体。
- 5,126 种能力体被多个不同卡号共享。

这证明了能力模板与共享原语具有实际复用价值。

**无需让 AI 对相同机制重复进行几千次自然语言理解。**

---

# 3. 现有架构的主要效率瓶颈

## 3.1 第一优先级：未知条件可能被当成成立

位置：

[effects.py 第 290 行附近](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/effects.py#L290)

当前未知条件分支包含：

```python
ok = True  # unknown clause: be permissive
```

这是本次研究中发现的高优先级风险之一。

假设某张卡牌要求：

```text
仅当某个复杂特征组合成立时
给予角色 3000 Power
```

如果该条件尚未实现，在某些执行路径中就可能错误地进入增益分支。

即使审计记录了未知条件，模拟器内部仍可能继续产生错误状态。

对于强化学习，这可能造成：

- 错误合法动作。
- 错误目标价值。
- 错误战斗结果。
- 错误策略偏好。
- 错误奖励归因。

R41 的严格训练门禁已经对部分风险提供额外隔离，但仍有必要从规则表达层识别未知条件。

建议未来将条件结果明确区分为：

```text
TRUE
FALSE
UNKNOWN
```

`UNKNOWN` 应使对应路径无法获得规则等价证明，不能简单改成 `False`，否则会造成另一种规则偏差。

---

## 3.2 第二优先级：未知控制流可能改变执行顺序

现有解释器对于无法识别的命令会记录 `unsupported`。

但遇到包含子块的未知命令时，单纯记录命令名称不足以保证子块不会继续执行。

本次发现真实卡牌：

### AW/S18-E051

能力体包含以下结构：

```text
ScheduleEffectForTargets EndOfMyTurn
{
    MoveCard WaitingRoom
}
```

对应原生解释器在 `DeckCard_EffectResolution.cs` 第 2461–2538 行附近具有延迟效果处理逻辑。

当前 Python 通用解释器缺少该命令的完整执行分支。

依据现有 `_exec` 的逐行处理方式，存在未知调度命令被记录后，内部移动命令仍然在当前时点执行的风险。

这属于源码确认的高风险路径，尚未通过新的实际对局复现。

如果发生，效果将从回合结束时离场变成立即离场。

这种错误无法通过增加 JSON 字段自动修复。

**需要保证未知控制流的整个子树能够被正确识别和隔离。**

这也是确定性 AST 或 IR 最有实际价值的应用之一。

---

## 3.3 第三优先级：同名命令存在真实语义差异

### AddSelfToTargets

Python `effects.py` 第 421 行附近，将其与 `TargetSelf` 放在同一执行逻辑。

原生参考源码第 3000 行附近体现的是将自身追加到现有目标集合，并避免重复。

两者差异如下。

| 初始目标 | 命令 | 预期含义 |
|---|---|---|
| A、B | TargetSelf | 自身 |
| A、B | AddSelfToTargets | A、B、自身 |

如果统一处理为覆盖目标集合，后续多目标效果将产生差异。

### Reveal 与 RevealTargets

Python 中：

- `Reveal` 为空操作。
- `RevealTargets` 仅在部分特殊上下文中执行实际区域处理。
- 其他情况下可能被忽略。

原生效果解释器存在与临时展示及信息可见性相关的行为。

对于模型训练，展示信息会影响玩家能够合法知道哪些卡牌，不能只比较最终手牌和牌库数量。

### GainSpecialEffect

目前的 DSL 数据存在约 50 种不同的原始特殊效果参数。

Python 主要处理有限的一组效果标志和特定机制。

因此以下代码能够被识别：

```text
GainSpecialEffect ...
```

不代表所有特殊效果都已经实现。

### Change

当前 `Change` 存在针对 `STS/W140-019` 的明确支持范围。

将任意换装能力都标记为通用 `Change` 已实现，会严重高估覆盖率。

### Repeat 与 PerClimax

存在最多执行 20 次的循环保护。

这种保护具有工程意义，但需要标记为执行限制。不能将达到保护上限的轨迹视为已经完整验证。

---

## 3.4 第四优先级：费用系统缺少全面语义保证

`effects.py` 第 952 行附近已经存在 `cost_plan`。

第 1011 行附近已经存在实际费用执行逻辑。

当前系统能够处理多种常用支付方式，同时需要面对：

- 多类费用组合。
- 共享目标。
- 支付顺序。
- 费用中途发生的触发。
- 支付前检查。
- 资源竞争。
- 拒绝支付。
- 部分支付后失败。
- 特殊卡牌费用。

R41 已经增加部分支付告警和对应观测。

其中值得重视的是，部分支付告警与安全回滚不是同一能力。

不能因为费用发生错误就简单恢复所有状态，也不能重复调用教师支付。

未来 IR 可以帮助表达费用结构，但实际费用执行仍应复用 `cost_plan` 和现有支付入口。

---

## 3.5 第五优先级：持续效果与动态授予证明成本极高

这方面已经有来自项目近期实验的真实证据。

根据 [R29 持续效果与真实候选收敛评估](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/reports/native-parity-issue30/round29.md)：

| 指标 | 已有实验结果 |
|---|---:|
| 持续效果正文 | 30 种 |
| 已获得证明的正文 | 14 种 |
| 初始未证静态义务 | 16,411 |
| 改进后未证静态义务 | 10,713 |
| 授予相关调用 | 8,927 |
| 授予整块已证调用 | 0 |
| 四个开发种子合格局 | 0 |

其中单个高频授予正文就存在 6,875 次调用。

这给出了非常明确的工程方向。

与其优先开发几十种极低频 DSL 命令，更有价值的是建立可复用的动态授予规则证明。

动态授予至少需要同时确认：

- 授予来源。
- 受益实例。
- 授予条件。
- 生效区域。
- 生效时点。
- 撤销时点。
- 同名不同实例。
- 嵌套授予。
- 来源离场。
- 持续效果重新计算。

AI 可以帮助提取这些关系，但无法替代实际状态证明。

---

## 3.6 第六优先级：原始卡牌文本和 DSL 存在数据质量问题

本次统计如下：

| 数据质量指标 | 数量 |
|---|---:|
| 卡牌文本为空 | 8,800 |
| 没有解析能力块的卡号 | 5,504 |
| 同时缺少文本和能力块 | 4,962 |
| 能力块缺少独立 rules_text | 13,667 |
| 不同的非空能力文本 | 37,409 |
| 同一文本对应多个不同能力结构 | 1,686 |

同一文本对应不同 DSL 结构，可能来自：

- 实质规则差异。
- 展开方式差异。
- 宏表达差异。
- 费用及触发条件不同。
- 文本不足。
- 翻译差异。
- 原始数据错误。
- 解析边界问题。

不能直接把这 1,686 组全部认定为错误。

但这已经构成了反对全量自然语言重新生成方案的重要实证。

AI 从文本生成 AST 时，有相当多的输入天然缺少独立完整文本。

---

## 3.7 第七优先级：大小写和拼写兼容性

原生参考源码使用了大小写不敏感的枚举解析方式。

Python 当前大量分派采用精确字符串比较。

本次实际发现的部分变体：

| 非规范拼写 | 出现次数 |
|---|---:|
| Paycost | 50 |
| if | 33 |
| DisCard | 29 |
| Movecard | 13 |
| SetXvalue | 10 |
| Gainpower | 7 |
| BrainStorm | 6 |
| SearchWaitingroom | 5 |

这些问题中有一部分可能通过确定性规范化解决。

但必须先确认原生真实接受范围，保留原始拼写和来源位置，避免错误地将具有不同含义的命令合并。

这类工作无需由 AI 逐张处理。

---

## 3.8 当前四副牌的实际命令缺口

为了避免全卡池统计掩盖实际训练需求，我另外检查了当前四副牌：

- bd2
- xingta
- tuizi
- airen

当前四副牌联合包含 **79 个不同卡号**。

| 指标 | 数量 |
|---|---:|
| 不同卡号 | 79 |
| 没有解析能力块 | 0 |
| 卡牌文本为空 | 8 |
| 当前顶层宏展开遗漏 | 0 |
| 授予能力块 | 18 |
| 涉及授予的卡号 | 17 |
| 出现缺少同名通用分派的卡号 | 4 |

下面四种命令值得优先核查。

| 卡号 | 命令 | 实际分析 |
|---|---|---|
| OSK/S107-035 | TriggerCheck | `rules.py` 已存在专门处理，需要检查是否完整，不应重复添加 |
| OSK/S133-037 | Stand | 缺少通用分派，同时存在特殊高潮区费用问题 |
| SFN/S136-012 | Refresh | 能力主动洗回与正常牌库耗尽刷新存在语义区别 |
| STS/W140-030 | MoveCards | 原生命令枚举存在，需要核查复数命令真实执行语义 |

特别是 `SFN/S136-012`。

其效果会在满足指定条件并支付费用后触发 `Refresh`。

原生参考源码第 3627 行附近的能力刷新，与正常牌库耗尽所产生的刷新处罚具有区别。

如果直接复用 `rules.py` 中普通牌库刷新而不区分执行原因，可能额外产生不应存在的处罚。

这四项属于静态可达风险调查结果，尚未证明四项均已在自然对局中触发并导致错误。

---

# 4. 三种 AI 辅助生成方式的比较

## 4.1 方案 A：AI 直接从卡牌文本生成 AST

流程：

```text
卡牌自然语言文本
        ↓
      AI 理解
        ↓
    JSON AST
        ↓
   Schema 校验
        ↓
    规则执行器
```

### 优点

- 对缺少 DSL 的新卡具有潜在价值。
- 可以统一复杂文本的表达形式。
- 有助于理解特殊卡牌。
- 有机会减少人工录入工作。
- 可以生成候选解释和反例。

### 主要问题

当前项目已经存在大量可执行 DSL。

重新理解文本意味着要再次解决：

- 是否为可选发动。
- 费用支付顺序。
- 卡牌区域。
- 目标数量。
- 是否允许选择零张。
- 能力触发时点。
- 首次或每回合限制。
- 公开与隐藏信息。
- 多阶段目标保存。
- 延迟效果。

其中许多信息已经存在于原始 DSL 和能力元数据中。

此外，当前卡池有 8,800 个卡号缺少卡牌文本，13,667 个能力块缺少独立规则文本。

### 评估

| 指标 | 当前结论 |
|---|---|
| 生成准确率 | 尚未实验，无法量化 |
| 字段完整性 | 依赖输入文本和 Schema |
| 复杂费用 | 高风险 |
| 触发条件 | 高风险 |
| 多阶段效果 | 高风险 |
| 目标选择 | 需要严格约束 |
| 生成成本 | 随模型、输入长度和重试次数增长 |
| 人工审核成本 | 可能较高 |
| 与现有规则兼容性 | 需要额外转换和对照 |

**现阶段不建议将其作为主路线。**

---

## 4.2 方案 B：CyberWS DSL 确定性转换为 IR

流程：

```text
CardData.txt
     ↓
现有 cards.py
     ↓
宏展开与能力提取
     ↓
确定性结构化解析
     ↓
带来源位置的 IR
     ↓
现有 EffectRuntime
```

例如：

```text
PayCost 1 RestSelf
{
    Brainstorm 4
}
```

可被确定性转换成以下概念结构。

```json
{
  "op": "PayCost",
  "cost": [
    {"op": "Stock", "amount": 1},
    {"op": "RestSelf"}
  ],
  "body": [
    {"op": "Brainstorm", "amount": 4}
  ]
}
```

这里不存在重新理解自然语言的必要。

### 优点

- 输入与输出关系可追溯。
- 转换结果可以复现。
- 可以按卡牌数据哈希缓存。
- 可以提前识别未知命令。
- 可以提前识别未知参数。
- 可以正确建立嵌套控制流。
- 有利于自动生成验证矩阵。
- 有利于检查所有使用同一命令的卡牌。
- 不需要外部模型调用。

### 缺点

- 需要维护原始 DSL 语法兼容性。
- 解析正确不能保证执行语义正确。
- 费用和条件语法可能有较多历史变体。
- 如果设计不当，会产生另一套执行逻辑。
- 效率提升必须通过实际性能测试证明。

### 评估

这是目前代码基础最充分、风险相对可控的结构性改进方向。

---

## 4.3 方案 C：确定性转换与 AI 辅助补全

流程：

```text
原始 CyberWS DSL
         ↓
   确定性解析
         ↓
    完整性检查
         │
   ┌─────┴─────┐
   ▼           ▼
已知结构      未知结构
   │           │
   │        AI 辅助分析
   │           │
   │        人工复核
   │           │
   └─────┬─────┘
         ▼
    独立规则验证
         ▼
   已验证的执行定义
```

AI 仅处理尚未解决的部分。

例如：

- 原生特定条件含义。
- 非标准费用语法。
- 特殊卡牌的能力文本与 DSL 冲突。
- 相同机制不同表达方式。
- 未知控制流。
- 原生和 Python 的执行差异。
- 最小反例设计。

### 潜在优势

可以限制 AI 幻觉影响范围，并避免重复解释已知规则。

### 风险

未知部分通常恰好是最复杂、最容易出错的能力。

因此，即使只处理少量定义，也可能具有较高审核成本。

必须通过真实实验确认 AI 是否在这些困难案例中优于确定性分析加人工处理。

### 三种方案综合比较

| 指标 | A 文本生成 | B 确定性转换 | C 确定性转换与 AI |
|---|---|---|---|
| 复用原始 DSL | 低 | 高 | 高 |
| 可重复生成 | 依赖模型与冻结产物 | 高 | 已知部分高 |
| 人工审核需求 | 高 | 中 | 中至高 |
| 幻觉风险 | 高 | 无模型幻觉 | 限于 AI 处理部分 |
| 未知命令处理 | 可能猜测 | 明确报告 | 可提出候选解释 |
| 规则追溯能力 | 较弱 | 强 | 取决于记录质量 |
| 新卡无 DSL 场景 | 有潜力 | 较弱 | 有潜力 |
| 与现有引擎兼容 | 需要额外工作 | 高 | 高 |
| 当前推荐程度 | 低 | 高 | 值得对照实验 |

本次调查未调用外部模型，也没有运行 AI 生成准确率实验。

因此上述评级属于有源码和数据依据的工程判断，不是实验测得的准确率。

---

# 5. 是否需要统一 IR

## 5.1 我的判断

**值得研究一个最小化、保留原始语义与来源的 IR。**

现阶段不需要独立完整的卡牌规则语言。

最小化 IR 首先解决以下四个问题：

1. 明确控制流边界。
2. 明确命令参数结构。
3. 明确哪些节点尚未获得支持。
4. 支持对多个卡牌共享机制进行静态分析和差分验证。

---

## 5.2 建议的最小 IR 结构

```text
CardDefinition
├── card_id
├── source_hash
├── original_text
└── abilities
    ├── ability_id
    ├── kind
    ├── source_location
    ├── trigger
    ├── activation_requirement
    ├── cost
    ├── usage_limit
    ├── grant_source
    ├── effects
    └── original_body_hash
```

内部效果节点：

```text
EffectNode
├── op
├── args
├── children
├── else_children
├── source_span
├── original_command
└── support_status
```

建议保留 `original_command` 和 `source_span`，说明每一个结构化节点是由哪一行原始 DSL 产生的。

不能丢弃原始能力块路径。

目前动态授予、ACT 指纹和执行证明均依赖原始能力身份。转换后每个子节点仍然必须能够反向定位。

---

## 5.3 哪些命令适合确定性转换

| 命令类型 | 转换难度 | 原则 |
|---|---|---|
| GainPower、GainSoul | 低 | 保留固定数值或动态表达式 |
| DrawCard、Mill | 低 | 保留数量与操作者 |
| TargetSelf、TargetTop | 低 | 保留目标区域与数量 |
| If、Else | 结构较低，语义较高 | 分开保存条件与子块 |
| TargetLocation | 中 | 明确区域所有者 |
| NarrowTargets | 中 | 解析过滤表达式 |
| MoveCard | 中 | 明确目标、方向与区域 |
| SearchDeck | 中 | 明确检索和洗牌时点 |
| PayCost | 中至高 | 保留组合费用与顺序 |
| GainEffect | 高 | 保留嵌套能力和授予身份 |
| Brainstorm | 高 | 保留翻牌结果与后续选择 |
| ScheduleEffect | 高 | 依赖延迟执行机制 |

需要始终区分两种无损：

- 语法无损，表示可还原原始命令和结构。
- 执行语义无损，表示原生与 Python 在受控条件下产生相同规则结果。

前者可以通过确定性解析验证。

后者仍需要真实规则差分。

---

## 5.4 哪些命令需要特殊执行机制

以下能力即使正确生成 JSON，也需要引擎提供对应机制。

| 机制 | 实际需要 |
|---|---|
| 延迟效果 | 时点调度、目标失效和终局处理 |
| 动态授予 | 来源引用、宿主身份和撤销 |
| 持续效果 | 依赖关系与重新计算 |
| 复杂费用 | 预检、支付顺序与资源竞争 |
| 多阶段选择 | 上下文保存与恢复 |
| 特殊公开信息 | 各玩家可见性 |
| 触发队列 | 排序、同时触发和结算边界 |
| 卡牌离场后效果 | 旧实例信息和区域变更 |
| 重排 | 顺序、隐藏信息和合法候选 |
| 特殊失败条件 | 终局锁定和奖励边界 |

这些功能应当继续由原有 `Engine`、`EffectRuntime`、`Ctx` 和 `GameState` 提供。

---

## 5.5 是否必须建立第二套解释器

**不需要。**

建议采用渐进方式：

```text
现有 DSL
    │
    ├── 原字符串执行路径
    │
    └── 结构化解析结果
             │
             ▼
       共享原语执行函数
             │
             ▼
      原有 EffectRuntime
```

初期 IR 甚至可以完全不参与执行，只进行：

- 静态分析。
- 未知语义识别。
- 能力结构比较。
- 测试场景生成。
- 命令分布统计。

只有确认实际收益后，再考虑替换 `_exec` 内部的重复字符串解析。

这样可以将新架构的初始风险限制在离线研究范围。

---

# 6. AI 生成 AST 的实际可行性

## 6.1 三类典型能力

### 第一类：简单持续增益

以 `BRD/W139-024` 为例。

其能力涉及：

```text
GainPower
GainSoul
```

AI 理解和生成这种效果的难度预计较低。

但原始 DSL 已经明确提供了对应信息。

确定性转换足以完成结构化工作，调用 AI 的新增价值有限。

### 第二类：动态授予和复合费用

以 `STS/W140-001` 为例。

其能力涉及：

- Marker 数量。
- 思出区数量。
- 动态授予 ACT。
- `RECALL` 条件。
- 指定其他角色作为费用。
- 查看牌库顶。
- 检查目标等级。
- 将符合条件的卡加入手牌。
- 临时标记。

AI 可能生成一份表面合理的 AST。

但仍然需要证明：

- 被指定支付的角色是否可以是自身。
- 对应目标必须在什么区域。
- 授予条件什么时候失效。
- 支付后授予消失是否影响正在结算的能力。
- 翻开的牌是否向对手公开。
- 不满足目标条件时如何处理。

原始 DSL 已经保留了这类信息的一部分。

如果让 AI 完全重新生成，反而可能丢失原有精确参数。

### 第三类：延迟效果

以 `AW/S18-E051` 为例。

AI 可以很容易生成一个类似这样的节点：

```json
{
  "op": "DelayedEffect",
  "when": "EndOfMyTurn",
  "effects": [
    {
      "op": "Move",
      "destination": "WaitingRoom"
    }
  ]
}
```

但仍需要独立确定：

- 记录当前目标还是重新选择目标。
- 原目标离场后重新进入是否仍有效。
- 目标控制权变化时如何处理。
- 与其他回合结束效果的先后次序。
- 对局在时点到来之前结束时如何处理。

这些才是实际规则正确性的核心。

---

## 6.2 AI 最适合承担的工作

| 工作 | 推荐程度 |
|---|---|
| 解释原生 C# 效果分支 | 高 |
| 比较 C# 与 Python 语义差异 | 高 |
| 将未知命令按机制归类 | 高 |
| 生成最小规则反例 | 高 |
| 提取复杂费用候选结构 | 高 |
| 生成差分测试草案 | 高 |
| 识别相似能力模板 | 高 |
| 修复非标准解析格式的建议 | 中 |
| 无 DSL 新卡的初始定义 | 中 |
| 批量重写已有 DSL | 低 |
| 自动批准卡牌进入训练 | 禁止 |
| 自动判定原生规则正确 | 禁止 |

AI 最有价值的角色接近规则研发助手和独立审查助手。

---

# 7. 36 张卡牌的小规模实验设计

建议首批选择 **36 张真实存在的卡牌**。

其中优先使用现有四副牌及已经具有项目验证基础的卡牌，并加入少量延迟效果与未知命令反例。

本节为实验设计，本次没有实际调用模型生成 AST，也没有运行新对局。

## 7.1 样本清单

### 第一组：基础效果与共享原语

| 编号 | 卡号 | 重点 |
|---:|---|---|
| 1 | BRD/W139-024 | 全场 Power、Soul |
| 2 | BRD/W139-026 | 相同效果复用 |
| 3 | BRD/W139-T08 | CommonEffects 宏与缺失文本 |
| 4 | OSK/S107-044 | 特征过滤、持续增益 |
| 5 | OSK/S121-065 | 条件修正、支付检索 |
| 6 | BRD/W139-080 | 登场费用与牌库顶入库存 |

### 第二组：ACT 与复杂费用

| 编号 | 卡号 | 重点 |
|---:|---|---|
| 7 | OSK/S133-079 | 库存支付、横置、对手牌库 |
| 8 | OSK/S133-046 | 库存、弃牌、横置复合费用 |
| 9 | OSK/S107-070 | 自身进入思出、查看与选择 |
| 10 | STS/W140-018 | 指定其他角色与自身联合支付 |
| 11 | STS/W140-072 | 弃牌、自身离场及检索 |
| 12 | STS/W140-025 | 回收、战斗相关触发 |

### 第三组：集中、牌库与重排

| 编号 | 卡号 | 重点 |
|---:|---|---|
| 13 | BRD/W139-001 | 同卡双 ACT、集中 |
| 14 | OSK/S133-P01 | 共享集中宏 |
| 15 | STS/W140-008 | 集中结果与重复检索 |
| 16 | RZ/S55-E065 | 集中与牌库检索 |
| 17 | BRD/W139-T10 | 牌库查看与重排 |
| 18 | SFN/S108-009 | 条件选择、置底与重排 |

### 第四组：动态授予和临时效果

| 编号 | 卡号 | 重点 |
|---:|---|---|
| 19 | STS/W140-001 | 动态授予与 RECALL |
| 20 | STS/W140-024 | 宿主、Marker 与回收 |
| 21 | STS/W140-019 | Change 与动态能力 |
| 22 | BRD/W139-088 | 手牌能力与来源 |
| 23 | OSK/S133-001 | 临时授予、离场效果 |
| 24 | RZ/S55-E059 | 持续时间与对手回合 |

### 第五组：多阶段复杂结算

| 编号 | 卡号 | 重点 |
|---:|---|---|
| 25 | BRD/W139-011 | 使用次数返还、Marker |
| 26 | BRD/W139-023 | 动态数值与多阶段伤害 |
| 27 | OSK/S133-082 | 特殊支付、目标及剩余牌 |
| 28 | OSK/S133-005 | 双方目标与区域移动 |
| 29 | STS/W140-003 | 多分支选择 |
| 30 | STS/W140-013 | 双方牌库与保存目标 |

### 第六组：延迟与已知语义缺口

| 编号 | 卡号 | 重点 |
|---:|---|---|
| 31 | AW/S18-E051 | 指定目标的回合结束效果 |
| 32 | AT/WX02-016 | ScheduleEffect 延迟机制 |
| 33 | OSK/S107-035 | TriggerCheck 特殊执行 |
| 34 | OSK/S133-037 | Stand 与特殊支付 |
| 35 | SFN/S136-012 | 主动 Refresh |
| 36 | STS/W140-030 | MoveCards 复数命令 |

该样本覆盖了需求中的十二类重点，同时包含成功路径、已知困难能力及确定性解析的潜在失败案例。

---

## 7.2 四组独立对照

虽然研究重点是三种生成方式，但实验需要加入原始执行系统作为基线。

| 实验组 | 方法 |
|---|---|
| G0 | 现有 Python 原始 DSL 执行 |
| G1 | AI 仅依据卡牌文本生成 AST |
| G2 | 原始 DSL 确定性转换为 IR |
| G3 | 确定性转换与 AI 辅助补全 |

为了获得公平结果：

- 四组使用同一批卡牌。
- 使用相同冻结卡牌数据。
- 使用相同初始局面。
- 使用相同玩家选择策略。
- 使用相同随机种子及可核对随机事件。
- 使用相同最终规则检查器。
- G1 不允许读取原始 DSL 答案。
- G2 不允许使用 AI 修正。
- G3 必须记录哪些节点由 AI 提供。
- 所有无法转换的案例均保留，禁止自动删除。

对于原始文本缺失的卡牌，G1 必须报告输入不足，不得利用其他组的 DSL 补猜。

---

## 7.3 每张卡需要记录的比较内容

| 数据项 | 用途 |
|---|---|
| 原始卡号 | 唯一身份 |
| 卡牌文本 | 自然语言输入 |
| 原始 DSL | 原始规则描述 |
| 展开后的 DSL | 检查宏展开 |
| 原始能力块位置 | 保留能力身份 |
| AI AST | 记录模型输出 |
| 确定性 IR | 记录转换输出 |
| AI 补全内容 | 确认模型贡献 |
| Python 原始结果 | 回归基线 |
| Python 新路径结果 | 比较新方案 |
| 原生结果 | 独立验证 |
| 人工审查结论 | 处理冲突 |
| 未验证原因 | 明确证据边界 |
| 审核与修复投入 | 评估成本 |

---

# 8. 规则正确性验证方案

这是整个研究中最重要的部分。

如果无法证明规则正确性，即使生成速度非常快，也不适合作为强化学习的数据基础。

## 8.1 建立六层验证

```text
L0 原始数据完整性
          ↓
L1 DSL / AST / IR 结构完整性
          ↓
L2 能力静态语义一致性
          ↓
L3 Python 正式规则入口验证
          ↓
L4 CyberWS 原生独立差分
          ↓
L5 真实训练准入审计
```

每一层分别记录证据。

上层通过不能自动证明下层通过。

---

## 8.2 L0 原始数据完整性

必须检查：

- 卡牌头与结束边界。
- 重复卡号。
- 缺失卡号。
- 花括号深度。
- 宏不存在。
- 参数缺失。
- 未展开宏。
- 解析过程中串入其他卡牌。
- 卡牌文本缺失。
- 原始数据指纹。

`VS/W50-010` 一类问题应当在这一层发现。

原始数据存在结构异常时，禁止自动交给生成模型补齐后直接进入正式规则。

---

## 8.3 L1 结构完整性

验证：

- JSON Schema。
- 必填字段。
- 命令类型。
- 参数类型。
- 子块边界。
- 分支对应关系。
- 目标引用。
- 作用域。
- 非法循环。
- 无来源的新增效果。
- 未知命令是否明确保存。

重点反例：

```text
原始命令包含 PayCost
生成结果却没有费用节点
```

```text
原始规则允许选择零张
生成结果强制选择一张
```

```text
原始规则指定回合结束执行
生成结果立即执行
```

所有此类情况必须被拒绝。

---

## 8.4 L2 静态语义一致性

建议将能力拆成以下检查项。

| 检查维度 | 必须核对 |
|---|---|
| 能力类型 | AUTO、ACT、CONT 等 |
| 发动区域 | 舞台、手牌、思出等 |
| 触发条件 | 时点及事件 |
| 支付主体 | 自己或对手 |
| 费用 | 数量、顺序、对象 |
| 目标 | 区域、数量、限制 |
| 可选性 | 可拒绝、必须、允许零张 |
| 效果顺序 | 前置、后置、嵌套 |
| 使用限制 | 次数与重置时点 |
| 持续期间 | 回合、对手回合、来源存在期间 |
| 公开信息 | 向谁展示 |
| 失效条件 | 目标离场、来源消失 |

AI 生成结果必须逐项核对。

不能仅比较 AST 是否能够通过 JSON Schema。

---

## 8.5 L3 Python 正式规则入口

必须通过实际入口执行，例如：

```text
合法动作枚举
    ↓
选择能力
    ↓
执行前重新检查
    ↓
支付费用
    ↓
目标选择
    ↓
效果执行
    ↓
持续效果刷新
    ↓
触发队列处理
    ↓
重新生成合法动作
```

不能仅调用：

```python
fx.run(...)
```

就认定整张卡牌已经正确实现。

直接调用可以作为原语单测，但不能代替完整规则测试。

---

## 8.6 L4 与 CyberWS 原生差分

建议继续复用 Issue #29 和 #30 已有能力。

| 对照项目 | 需要比较 |
|---|---|
| 初始状态 | 各区域卡牌与实例 |
| 合法候选 | 双端独立生成 |
| 能力身份 | 来源、实例、能力序号 |
| 费用预检 | 是否具备支付资格 |
| 实际支付 | 数量、来源、区域、横置 |
| 目标选择 | 可选集合与真实选择 |
| 状态变化 | 移动、属性、区域 |
| 触发队列 | 触发与结算顺序 |
| 结束状态 | 后继菜单、效果残留 |
| 隐藏信息 | 各玩家可见范围 |
| 终局 | 败北、胜者与奖励边界 |

相同随机种子并不保证 Python 和原生随机数实现产生相同顺序。

需要结合现有回放机制，对实际随机事件和卡牌实例进行核对。

若无法得到唯一对应关系，应在首个不可比较点停止。

---

## 8.7 必须包含的失败反例

建议至少覆盖以下场景：

| 反例 | 预期 |
|---|---|
| 库存不足 | 不允许非法支付 |
| 需要横置但已横置 | 拒绝发动 |
| 必须目标不存在 | 不伪造目标 |
| 合法选择零张 | 正常继续 |
| 拒绝可选费用 | 不扣费 |
| 已支付部分后发生异常 | 隔离，不重复支付 |
| 同名不同实例 | 严格区分 |
| 授予来源离场 | 正确撤销 |
| 目标离场后重新进入 | 检查实例有效性 |
| 每回合次数耗尽 | 不允许重复发动 |
| 未知条件 | 不获得规则通过证明 |
| 未知延迟控制流 | 不执行内部即时效果 |
| 展示与隐藏信息变化 | 不泄露对手不可见内容 |
| 终局已经发生 | 不接受新的策略决策 |
| 原生异常 | 单独隔离并保存证据 |
| AST 被人为篡改 | 审计拒绝 |

---

## 8.8 L5 训练准入

远程 R41 已存在可复用的重要基础：

- [training_gate.py](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/training_gate.py)
- [effect_contracts.py](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/trainer/sim/effect_contracts.py)
- [R41 实验报告](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/reports/native-parity-issue30/round41.md)

现有 `StrictEffects` 已经具有非常重要的设计思想。

效果执行返回，并不自动获得完整规则证明。

当前机制记录：

- 原始程序身份。
- 执行路径。
- 调用上下文。
- 选择请求。
- 费用变化。
- 区域移动。
- 规则审计义务。

部分效果已开始建立独立的结果契约。

例如 `BRD/W139-080` 的登场费用与牌库顶进入库存，可以通过具体状态移动关系进行独立检查。

未来 IR 应当为已有审计系统提供更加明确的程序身份和节点位置，避免重建另一套训练准入系统。

### 建议的卡牌状态分级

| 状态 | 含义 | 正式训练 |
|---|---|---|
| parsed | 已解析 | 禁止 |
| converted | 已转换 | 禁止 |
| generated | 已生成定义 | 禁止 |
| executable | 能在 Python 执行 | 禁止自动准入 |
| rule_tested | 已通过指定规则测试 | 仍需范围审查 |
| native_compared | 已完成指定原生差分 | 仍需轨迹审计 |
| training_approved | 已满足现有训练门禁 | 按批准范围使用 |

---

# 9. 开发成本和维护成本估算

本次没有运行 AI 生成实验，因此不能负责任地给出节省多少小时、多少 API 费用或准确率百分比。

可以做出以下基于现有工程结构的相对评估。

## 9.1 成本对照

| 工作内容 | 现有方式 | AI 直接生成 | 确定性 IR | IR 与 AI |
|---|---|---|---|---|
| 新增一种普通效果原语 | 中 | 中 | 中 | 中 |
| 新增复杂执行机制 | 高 | 高 | 高 | 高 |
| 已有原语支持的简单卡 | 很低 | 中 | 很低 | 很低 |
| 已有 DSL 的复杂卡 | 中至高 | 高 | 中 | 中 |
| 没有 DSL 的新卡 | 高 | 中至高 | 高 | 中 |
| 人工审核 | 中 | 高 | 低至中 | 中 |
| 自动化测试 | 中至高 | 高 | 初期高 | 初期高 |
| 后续维护 | 中 | 高 | 中 | 中至高 |
| 规则错误风险 | 取决于实现 | 较高 | 取决于执行器 | 取决于审核门禁 |
| 原生验证需求 | 必须 | 必须 | 必须 | 必须 |

### 一个容易被忽略的事实

对一张已经具有正确 DSL 且所有原语已经支持的普通卡牌，现有方式的新增开发成本可能接近零。

AI 重新生成这张卡反而增加：

- 输入构建。
- 模型生成。
- 输出保存。
- Schema 校验。
- 人工复核。
- 差分测试。
- 后续版本维护。

因此，AI 生成是否能够节省成本，必须以实际增量成本计算。

---

## 9.2 计算真实投入产出的方法

建议记录以下成本：

```text
总成本 =
    数据准备
  + 实现开发
  + 模型调用
  + 人工审核
  + 自动测试
  + 原生验证
  + 错误修复
  + 后续维护
```

AI 方案的净收益可以表示为：

```text
净收益 =
    节省的人工实现成本
  - AI 生成成本
  - 新增审核成本
  - 转换系统维护成本
  - 新增缺陷修复成本
```

确定性 IR 的投入回收条件为：

```text
共享原语复用收益
+ 重复解析减少收益
+ 自动验证收益
+ 更早发现原始数据错误的收益
>
解析与转换开发成本
+ 兼容性维护成本
+ 引入新结构的验证成本
```

只有通过真实实验记录这些数值，才能判断方案是否具备经济价值。

---

## 9.3 建议实际采集的指标

| 指标 | 统计方法 |
|---|---|
| 首次生成结构通过率 | 首次通过 Schema 的卡牌数 / 输入数 |
| 完整语义正确率 | 全部语义检查通过的卡牌数 / 输入数 |
| 原生差分通过率 | 通过独立原生验证的场景数 / 可比较场景数 |
| 未知输入拒绝率 | 正确拒绝无法确认输入的数量 |
| 幻觉率 | 无原始依据新增的能力节点比例 |
| 人工审核时间 | 逐卡记录 |
| 修复时间 | 从发现问题到通过验证 |
| 模型消耗 | 输入、输出、重试 Token |
| 共享原语复用度 | 一次实现覆盖的不同能力块 |
| 运行性能 | 固定局面每秒执行次数 |
| 训练有效产出 | 通过完整门禁的有效轨迹数量 |

还应单列无法比较和缺少原生证据的场景，防止通过缩小分母美化结果。

---

## 9.4 IR 是否能够提高模拟速度

目前存在潜在优化空间：

- 减少重复字符串切分。
- 减少嵌套块边界扫描。
- 减少重复条件语法解析。
- 缓存确定性费用表达。
- 缓存静态过滤条件。
- 提供更直接的命令分派。

但现有代码已经存在持续效果缓存，真实开销也可能主要来自：

- 目标枚举。
- 场面重新计算。
- 持续能力刷新。
- 动态授予。
- 模型推理。
- 数据复制。
- 审计和证明记录。

根据 [R30 报告](https://github.com/jiuxia997-lab/ws-ai/blob/b5879d38466e93db2f5584b70d221fa634cc87b3/reports/native-parity-issue30/round30.md)，已有严格路径和影子路径的四个开发种子实验记录，相关耗时中位数为 4.652 秒和 4.115 秒，两种路径均为 0/4 准入。

这些数据没有测试 IR，因此不能用来证明 IR 能够提速。

后续必须单独进行固定局面、相同决策、相同审计级别的性能对照。

---

# 10. 四种长期技术路线对比

## 路线 A：继续完善现有 CyberWS DSL 解释器

### 优点

- 最少架构变更。
- 兼容现有回放与训练器。
- 保留 ACT 映射。
- 保留全部已有实验资产。
- 可以直接针对真实首差修复。

### 缺点

- 字符串解释逻辑逐渐复杂。
- 静态支持范围难以准确识别。
- 多层嵌套控制流容易出现遗漏。
- 特殊卡牌处理可能不断增加。

**适合作为当前正式开发主线。**

---

## 路线 B：全面改为 AI 生成 JSON AST

### 优点

- 结构直观。
- 有机会支持没有原始 DSL 的新卡。
- 便于查看生成结果。
- 能够统一部分能力表达。

### 缺点

- 重复生产已有规则定义。
- 大量文本存在缺失。
- 需要重新解决语义一致性。
- 需要大规模人工审核。
- 模型版本变化会影响复现。
- 容易影响 ACT 指纹和历史资产。
- 无法替代底层复杂机制。

**不建议采用。**

---

## 路线 C：原有 DSL 与确定性 IR

### 优点

- 最大限度复用已有数据。
- 可以保留原始命令与能力身份。
- 能够建立命令级和参数级支持矩阵。
- 有利于检查未知控制流。
- 有利于批量产生测试场景。
- 有机会减少重复解释成本。
- 没有模型生成费用。

### 缺点

- 初期需要投入解析器开发。
- 必须保持两种表示之间的一致性。
- 部分复杂费用和条件需要专门语法处理。
- 如果扩大过快会形成额外维护负担。

**推荐作为离线研究和渐进式改进方向。**

---

## 路线 D：原有 DSL、IR 与 AI 辅助补全

### 优点

- 可以集中处理困难能力。
- 有机会减少特殊卡牌调查时间。
- 有利于跨语言语义比较。
- 可以辅助生成规则反例。
- 具有更好的未来新卡扩展潜力。

### 缺点

- 需要管理生成记录、模型版本及审核。
- AI 容易在最复杂的规则场景中犯错。
- 补全结果仍然需要原生证明。
- 未必比人工处理少量复杂问题更便宜。

**推荐在路线 C 取得实际收益后，通过对照实验决定是否引入。**

---

## 综合评价

| 评价维度 | A 现有 DSL | B 全 AI AST | C 确定性 IR | D IR 与 AI |
|---|---|---|---|---|
| 初始开发成本 | 低 | 很高 | 中 | 中至高 |
| 规则来源可靠性 | 高 | 待验证 | 高 | 已知部分高 |
| 现有代码兼容性 | 很高 | 低 | 高 | 高 |
| 原生语义追溯 | 高 | 较低 | 很高 | 高 |
| 历史训练兼容性 | 很高 | 风险大 | 高 | 高 |
| 长期维护难度 | 中至高 | 高 | 中 | 中至高 |
| 自动化静态分析 | 较弱 | 强 | 强 | 强 |
| 特殊能力研发辅助 | 一般 | 有潜力 | 中 | 有潜力 |
| 无 DSL 新卡支持 | 较弱 | 有潜力 | 较弱 | 有潜力 |
| 当前建议 | 继续 | 暂不采用 | 优先实验 | 后续实验 |

---

# 11. 最终推荐方案

## 11.1 当前正式开发继续沿用现有路线

保持既有长期技术路线。

```text
Python 高速游戏引擎
          ↓
    规则与策略验证
          ↓
CyberWS 原生高保真环境
          ↓
 独立执行证明与训练门禁
          ↓
  多牌组统一策略训练
          ↓
     对抗冻结 V6 评测
```

本次卡牌规则研究作为支持该路线的独立技术方向。

优先帮助解决当前训练过程中已经暴露的实际规则问题。

---

## 11.2 建议将研究重点转向能力机制覆盖

目前容易误导开发决策的三个指标是：

- 已经生成了多少张卡牌定义。
- Python 已经出现了多少种命令名称。
- 已经通过了多少项单元测试。

建议未来同时跟踪以下指标。

| 指标 | 实际意义 |
|---|---|
| 能力结构可解析率 | 原始 DSL 能否完整读取 |
| 参数语义支持率 | 命令及参数能否完整处理 |
| 自然局命令命中率 | 当前牌组实际使用哪些机制 |
| 自然局未证效果数量 | 哪些机制阻碍正式训练 |
| 原生可比较执行覆盖 | 哪些效果已经完成端到端对照 |
| 完整轨迹准入率 | 对训练是否具有真实价值 |
| 单个机制修复收益 | 一次开发减少多少实际阻塞 |

### 基于现有证据的优先级建议

| 优先级 | 机制 | 理由 |
|---|---|---|
| P0 | 未知条件和未知子块隔离 | 防止错误规则继续传播 |
| P0 | 费用完整性和部分支付 | 直接影响合法性和状态可信度 |
| P0 | 动态授予与连续效果证明 | R29 已有大量未证调用 |
| P1 | 目标保存、追加、失效 | 多阶段效果的共同依赖 |
| P1 | Reveal、View 与隐藏信息 | 直接影响模型观测 |
| P1 | 四副牌实际缺失命令 | 对现有项目有明确收益 |
| P1 | 原始解析异常检测 | 保证输入可靠 |
| P2 | 确定性 IR 缓存 | 需要实际性能证据 |
| P2 | AI 辅助补全 | 需要实际成本证据 |
| 暂缓 | 低频全卡池命令补齐 | 当前缺乏训练收益依据 |

---

## 11.3 推荐的最终架构形态

```text
               CyberWS 原始卡牌数据
                         │
                         ▼
                   现有 cards.py
                         │
                         ▼
               确定性结构解析与检查
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
      已知规则结构                 未知语义
            │                         │
            │                 AI 辅助调查与建议
            │                         │
            │                    人工独立复核
            │                         │
            └────────────┬────────────┘
                         ▼
                  共享效果执行原语
                         │
                         ▼
              现有 Python EffectRuntime
                         │
                         ▼
                正式规则入口与状态变化
                         │
                         ▼
               原生独立差分与执行证明
                         │
                         ▼
                    训练准入门禁
```

AI 生成内容必须经过与人工编写内容相同的验证要求。

---

# 12. 推荐方案的反对理由和风险

为了避免过度偏向确定性 IR，以下反对意见也必须成立。

## 12.1 IR 可能没有足够的性能收益

如果原始字符串解析只占很少运行时间，那么转换 IR 无法显著提升每秒模拟局数。

此时应将 IR 限制在静态分析和验证用途。

## 12.2 Python 规则解释器可能仍然需要大量人工开发

如果缺少的是底层调度、动态授予、支付和触发语义，结构化转换只能让问题更加清晰。

实际执行逻辑仍然需要研发和验证。

## 12.3 自动转换可能继承原始 DSL 的错误

CyberWS 数据和原生实现本身可能存在缺陷。

确定性转换能够完整保留原始规则，也可能同时保留原始错误。

因此应明确区分：

- 与 CyberWS 实际实现一致。
- 与卡牌文本一致。
- 与正式游戏规则一致。

出现冲突时必须保留证据，由项目负责人决定项目所采用的规则基准。

## 12.4 IR 可能破坏历史指纹

当前项目已经依赖：

- ACT 能力身份。
- 能力体哈希。
- 原始规则文本。
- 卡牌数据指纹。
- 原生与 Python 映射。
- 模型输入编码。
- 历史 checkpoint。

如果改变命令顺序、裁剪原始正文或重排能力块，可能导致历史身份失效。

因此新增 IR 必须具有独立版本和独立哈希。

原始 DSL、能力块身份、已有权重及编码标识保持不变。

## 12.5 AI 可能增加审核负担

AI 最容易生成的是表面完整、语法正确的结果。

但规则开发最难发现的是：

- 少一个限制条件。
- 错一个目标数量。
- 混淆支付与效果。
- 忽略一个可选分支。
- 把临时效果当成永久效果。
- 将对手可见信息泄露给模型。

这些问题往往需要原生执行和人工审查才能发现。

如果人工逐项审核的时间超过直接查看原始 DSL 所需的时间，应停止该类型的 AI 生成。

## 12.6 现有架构可能已经足以支撑近期训练目标

项目当前实际训练牌组只有 79 个不同卡号。

在这一范围内，目前静态识别到缺少同名通用分派的卡牌只有四张。

需要关注的是复杂机制和执行证明，而全卡池还有多少未实现命令对近期 Trainer 阶段的重要性相对有限。

这是暂缓整体架构迁移的充分理由。

---

# 13. 下一阶段最小开发任务

以下为等待负责人批准的建议任务，本次没有实施。

## 建议任务一：离线 DSL 结构与支持范围检查

目标是复用现有 `cards.py`，对命令、参数、条件和费用进行结构化识别。

初期仅处理 36 张实验卡。

输出应包括：

- 原始能力块。
- 宏展开结果。
- 命令树。
- 条件树。
- 费用结构。
- 未知命令。
- 未知参数。
- 原始位置。
- 支持证据等级。

必须保持正式 Python 执行路径不变。

### 通过条件

- 不遗漏原始能力。
- 不静默丢弃未知命令。
- 不错误执行未知子块。
- 可反查每个节点的原始位置。
- 原始 ACT 身份及哈希保持不变。

---

## 建议任务二：验证四类高复用机制

优先调查：

1. `If` 与条件表达式。
2. `PayCost` 与复合支付。
3. `TargetLocation`、`NarrowTargets`、选择及移动。
4. `GainEffect` 与授予生命周期。

以上四组机制能够覆盖大量常见卡牌能力，同时与当前 R29–R41 训练准入问题具有直接关系。

优先复用已有 `continuous_gate`、效果契约和逐命令观测能力。

---

## 建议任务三：36 张卡牌确定性转换对照

仅比较：

```text
G0 现有解释器

G2 确定性结构转换
```

先验证以下问题：

- 是否完整保留 DSL。
- 是否能够更早识别缺失语义。
- 是否减少重复解析。
- 是否减少手工调查时间。
- 是否影响现有规则结果。
- 是否出现新的身份或执行偏差。

如果没有明显技术收益，可以结束 IR 研究，继续直接改善现有解释器。

---

## 建议任务四：经过单独授权后开展 AI 对照实验

只有前三项取得明确结果后，再考虑加入：

```text
G1 AI 文本生成

G3 确定性转换与 AI 辅助补全
```

需要提前确定：

- 使用的模型及版本。
- 是否允许外部模型调用。
- 卡牌数据发送范围。
- API 预算。
- 审核人员。
- 原生验证场景。
- 实验冻结条件。
- 输出资产保存方式。

未经单独授权，不发送原始私有项目数据。

---

## 建议任务五：根据结果决定是否正式采用

建议采用以下决策逻辑。

| 实验结果 | 后续决策 |
|---|---|
| IR 有明显验证收益，但没有运行性能收益 | 保留离线分析工具 |
| IR 兼具验证收益与执行性能收益 | 渐进接入 EffectRuntime |
| AI 只对无 DSL 新卡有效 | 限制在新卡录入 |
| AI 对特殊能力分析有效 | 作为研发辅助 |
| AI 生成审核成本过高 | 停止批量生成 |
| 原生差分出现不可接受偏差 | 禁止进入正式执行 |
| 四种方法收益均不明确 | 继续完善现有 DSL |

---

# 最终研究结论

经过本次实际调查，我认为 WS-AI 目前最大的技术资产之一，就是已经拥有 CyberWS 原始卡牌 DSL、原生引擎和 Python 规则解释器之间的对应基础。

第三方项目 WS-Arena 展示出的结构化能力表达方式具有研究参考价值。

但是，现有信息不足以证明其服务器实际执行方式、完整卡池正确性或 AI 生成流程。本次没有访问其服务，也没有将其实现假设作为技术决策依据。

对于 WS-AI 自身，已经存在更有价值的确定性输入。

**我的最终建议是保持当前 Python 与原生混合技术路线，以确定性 DSL 结构分析作为下一项小规模研究，AI 重点参与复杂语义调查和验证辅助。**

实际优先级为：

1. **保证规则正确性和训练安全。**
2. 完善高频共享效果原语。
3. 利用现有 DSL 降低重复开发成本。
4. 验证最小化 IR 的实际收益。
5. 通过对照实验决定 AI 的适用范围。
6. 根据训练收益逐步扩展卡池。

### 原只读研究阶段执行确认（不含后续授权的报告发布）

| 项目 | 状态 |
|---|---|
| 本机及远程源码审查 | 已完成 |
| 原生程序集命令枚举核对 | 已完成 |
| 原始卡牌数据重新统计 | 已完成 |
| DSL 命令完整分类 | 已完成 |
| 高频命令与组合统计 | 已完成 |
| 当前四副牌缺口核查 | 已完成 |
| 近期项目验证报告审查 | 已完成 |
| 36 张卡牌实验设计 | 已完成 |
| AI 实际生成实验 | 未执行 |
| 新原生对局或训练 | 未执行 |
| 外部模型 API 调用 | 未执行 |
| 第三方项目服务访问 | 未执行 |
| 源码、数据、权重及配置修改 | 无 |
| 新建项目文件或分支 | 无 |
| Git 提交、推送、PR、Issue 修改 | 无 |

**本次研究到此结束。尚未进入开发阶段，等待项目负责人审查及批准。**
