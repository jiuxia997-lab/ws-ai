# WS 高速无头引擎（B 路线）验收报告

> 归档说明（2026-12-10 修正）：本文记录仓库内 `sim/` 的旧引擎，其测试、覆盖率、速度与胜率数据仅供历史追溯。实际开发引擎为 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay\trainer\sim`，仓库中的 `fixed_engine/` 同样只读归档。归属与审查见仓库根目录的 `RECOVERY.md` 和 `REVIEW-fixed_engine.md`。

日期：2026-12-08
代码：`trainer/sim/`（纯 Python，无 Unity 依赖）
源码依据：`D:\wsgcwj\CyberWS-main`（Unity 2020.3.48f1c1，与本机游戏一致）

## 1. 结论摘要

- 无头规则引擎可运行：开局/回合流程/攻击/伤害/刷新/升级/再演/结束等机械规则
  按官方源码逐条移植。
- 效果 DSL 解释器实现 **76 个命令**（`AUTO` 枚举共 252 个）；三套训练卡组实际用到
  **62 个不同命令、778 条效果行，100% 命中**（`COMMAND_COVERAGE.md` 由脚本自动生成）。
- `CommonEffects.txt` 的 238 个宏在卡解析期展开；`GainEffect` 内嵌效果块已提升为独立块。
- 单元测试 5/5 通过；自对弈 200 局约 **11 局/秒**、0 崩溃；1000 局压力测试 98 秒、
  0 崩溃、卡牌守恒 100%。
- BC 模型（bcv10）可接入引擎做快速评估：约 13–16 局/秒；模型与启发式教师大致持平。
- 已具备自对弈策略梯度训练：`rl_train.py`（REINFORCE，共享网络自对弈，宏观决策走启发式）。

## 2. 代码结构

| 文件 | 作用 |
|---|---|
| `cards.py` | 解析 `CardData.txt`：43146 张卡、54076 个效果块；宏展开、嵌套效果块提升 |
| `state.py` | `CardInst`/`Zone`/`PlayerState`/`GameState`；`snapshot()` 与插件 JSON 同构 |
| `rules.py` | 回合流程、抽牌、时计、升级、攻击、伤害、刷新、再演、结束；副效果钩子 `fire()` |
| `effects.py` | DSL 解释器（`Ctx`/`EffectRuntime`），静态/主动模式，未知命令安全降级 |
| `encode.py` | 引擎状态 → 插件 JSON（`me/op/cards`），供 BC/RL 模型复用特征 |
| `players.py` | `HeuristicDriver`（基线/教师回退）与 `PolicyDriver`（BC 推理） |
| `selfplay.py` | 随机策略自对弈 + 卡牌守恒检查 |
| `eval_policy.py` | 引擎内快速评估 BC 模型 vs 启发式 |
| `rl.py` / `rl_train.py` | 策略梯度：采样动作、轨迹记录、REINFORCE 更新、自对弈训练 |
| `test_engine.py` | 机械规则单测（5 项） |
| `coverage.py` / `report_commands.py` | 效果命令覆盖率 / 自动生成命令清单 |
| `dsl_census.py` | 252 个命令的全量普查（早期分析） |

决策协议：引擎内部 generator `yield req` 向外部 driver 要答案；driver 可以是随机、
启发式、BC 模型或 RL 策略——这是训练接入的关键接口。

## 3. 已实现的机械规则

- 开局：各抽 5；mulligan（任选张数丢手牌再抽同数量）。
- 回合：Stand → Draw（抽 1）→ Clock（可选 1 张进时计，LevelCheck 后抽 2）
  → Main → Climax → Attack → Encore（双方）→ End（弃到 7、高潮区清空）。
- 伤害：逐张翻牌，翻到高潮整次取消；未取消全部进时计并 LevelCheck；
  刷新惩罚（新牌库顶 1 张进时计）不可取消。
- 升级：时计 ≥7 时从底部 7 张选 1 张进等级区，其余进休息室至剩 6，递归；lv≥3 特例。
- 攻击：宣言横置；直击 +1 魂；侧击减正面角色等级点魂；正面攻击
  `attacker.power <= defender.power → 攻击方倒置`，`>= → 防御方倒置`；
  触发检查（Soul/DoubleSoul/Draw/Stock 已实现，特殊图标待补）。
- 角色入场为 Rest；事件执行后进休息室；高潮进高潮区，回合末进休息室。

## 4. 效果覆盖（自动核对）

- 解释器实现命令：**76**（`report_commands.py` 从 `effects.py` 分派表提取）。
- 反编译枚举命令：**252**（`AutoActEffectLine.cs`）。
- 三套卡组用到命令：**62** 个；未实现：**0**；效果行 778 条（含宏展开）全部命中。
- 未实现命令：**252 − 76 = 176 个**（只出现在未使用的卡/卡包上，三套训练卡组不涉及；
  完整清单见 `trainer/sim/COMMAND_COVERAGE.md`，按卡包使用情况列出）。
- 宏：238 个模板解析期展开（含参数替换），内嵌触发块拆为独立块。
- 语义简化（明确保留，文档标注）：
  - `SearchDeck/SearchWaitingRoom` 按“等级+攻击力”贪心取牌，未实现玩家自由选；
  - `Brainstorm/Reveal/Reorder/View` 近似或跳过；
  - `Change` 未实现（目标卡先入休息室，再做简化登场）；
  - 触发图标仅 Soul/DoubleSoul/Draw/Stock；Book/Door/Gate/Pool/Return/Shot/Bag 待补；
  - `Question`/`MultipleChoiceQuestion` 交给策略或默认分支。

## 5. 验证数据

| 项目 | 结果 |
|---|---|
| 单元测试 | 5/5 通过（条件解析、静态增益、伤害取消、刷新惩罚、升级） |
| 自对弈稳定性 | 200 局 0 崩溃；1000 局压力测试 0 崩溃、98 秒 |
| 自对弈速度 | 约 9–11 局/秒（单核，含效果，随机/启发策略；200 局实测 18–22 秒） |
| 自对弈 RL 采样 | 约 3.6 局/秒（策略推理 + 轨迹记录开销） |
| 效果覆盖 | 778/778 行（100%），62/62 命令 |
| BC 推理速度 | 12–16 局/秒（bcv10，gate 0.6） |
| BC 表现 | 模型 p1 vs 启发式 44.7%（300 局）；p2 侧与启发式持平（47.7%） |
| 回放级校验 | **未做**：需要按对局日志逐决策对齐（见 §8） |

## 6. 与真实游戏的差异（保真度边界）

1. **效果时序**：Cont 静态重算发生在每次移动后；Auto 只在
   OnPlay/OnAttack/OnReversed/StartClimaxPhase/OnTriggerCheckClimax 触发，
   缺 CyberWS 的完整时机窗口（如 OnOtherSentFromStageToWaitingRoom 的部分场景）。
2. **垫卡/标记**：未建模（markers），依赖垫卡的效果不准确。
3. **特殊动作**：`Change`（换装）、合体、多段攻击（5 段以上）未实现。
4. **检索/选择**：贪心近似，非玩家自选；`Brainstorm` 简化。
5. **随机数**：引擎用 Python RNG，与 Unity `Random` 序列不同；同种子不可复现同局。
6. **AI 行为**：启发式 driver 与游戏内 AIVersion6 不同（攻击模式、出牌顺序有差异）。
7. **计数器/状态**：未实现 `applied` 效果目标、卡下垫卡、记忆区自定义计数等。

这些差异决定了引擎适合做**策略搜索/自对弈/RL 训练**，但不适合逐帧复现单局录像。

## 7. 旧引擎历史复现命令

```powershell
cd 'D:\Weiss Schwarz CH-0.6'
python -X utf8 trainer\sim\test_engine.py        # 单测
python -X utf8 trainer\sim\selfplay.py           # 200 局自对弈
python -X utf8 trainer\sim\coverage.py           # 运行时命令覆盖
python -X utf8 trainer\sim\report_commands.py    # 生成 COMMAND_COVERAGE.md
python -X utf8 trainer\sim\eval_policy.py --games 300 --model bcv10.pt
python -X utf8 trainer\sim\rl_train.py --games 2000 --init bcv10.pt
```

## 8. 下一阶段

1. **策略梯度/自对弈**（进行中）：`rl_train.py` 已在跑 6000 局，观察 eval 曲线；
   下一步可加 PPO/GAE、教师对抗、课程学习。
2. **回放校验器**：用 `trainer/data/decisions_dual.jsonl` 的决策点对齐 zone 快照
   （目标一致率 ≥95%），作为效果保真的验收标准。
3. **垫卡/标记、Change、特殊触发图标** 的精确实现。
4. **并行化**：多进程 × 单核 10 局/秒，千局级训练可在几分钟内完成。

## 9. 多进程与 RL 缺陷修复（2026-12-08 下午）

上一版 RL 有一个致命 bug：`act()` 里的 Gumbel 噪声因为运算符优先级写成了
`-log(-log(u)).clamp_min(1e-9)`，内层 `clamp_min` 作用在取负之后，传入 `log`
的是负数 → 全是 `nan`，`topk` 永远返回下标 0。现象是不同网络权重跑出的对局
**每一步都选同一张卡**、eval 在 512/1024/1536/2048 局全是 54.5%。已修正为
`g = -log((-log(u)).clamp_min(1e-9))`，并顺手补上 `climax_play` 的决策类型
（之前 `LEARN_TYPES` 里写的是 `climax`，高潮选择一直走启发式）。

多进程自对弈：`trainer/sim/rl_mp.py`（Windows spawn，worker 常驻、父进程按批
收轨迹并做一次批量更新；更新里的 log-prob 改为 `gather` 向量化，原先逐条
Python 循环是串行瓶颈）。

| 配置 | 吞吐 | 备注 |
|---|---|---|
| 单进程 | 19.5 局/s | 优化后基准 |
| 4 worker | ~39 局/s | |
| 8 worker | ~70 局/s | 推荐（task-games=32） |
| 12 worker | 42→OOM | 内存不足，Windows 上 12×(torch+DB) 约 4.6 GB |

8 worker、8192 局训练：eval 50.6% → 51.6%（每点 1600 局，±1.2%），有上升趋势
但尚未显著；更长训练见 `rl_mp_v2.pt`。12 worker 在 16 GB 机器上与浏览器/游戏
同开会 OOM，`rl_mp.py` 已按可用内存自动收缩 worker 数。

## 10. RL 学习曲线（修复后）

修复 Gumbel NaN 之后，同一套 `rl_mp.py`（8 worker、batch 32、BC 初始化
`bcv10.pt`、lr 3e-4）跑 32768 局，每隔 8192 局做一次 3200 局评估
（p1=模型、p2=启发式，接近贪婪）：

| 训练局数 | eval 胜率 |
|---|---|
| 8192 | 53.0% |
| 16384 | 55.8% |
| 24576 | 57.0% |
| 32768 | 57.8% |

对照：启发式 p1 vs 启发式 p2 = 52.3%（引擎内 300 局），BC 权重直接当策略约
50–51%。也就是说修复后 RL 的赢面随训练量单调上升，32768 局时高出启发式基线
约 5.5 个百分点（每点 3200 局，标准误约 0.9%）。

这并不是“最终证明了策略更强”：评估对手是引擎里的启发式 driver，不是游戏内
AIVersion6；但至少说明**自对弈 + 策略梯度这条链路已经能学到东西**，之前的
平坦曲线纯粹是采样 bug。下一轮用 `rl_mp_v3.pt`（98k 局，lr 2e-4）看能否继续
爬升，再把权重放进真实游戏里和 V6 对战验证。

## 11. 主阶段死循环修复 + context/联赛策略（2026-12-08 傍晚）

**死循环 bug（已修）**：`legal_main_actions()` 之前把**付不起费用**的角色/事件也
列为合法动作；确定性（贪婪）策略一旦选中，`pay_cost` 失败后 `continue`，同一
选项无限重复 → `main_action` 在 turn=0 死循环（诊断：seed 900003 连续 3000 个
`main_action` 请求）。这正是“长训练在 eval 阶段进程被杀”的根因（eval 用贪心策略，
8 个 worker 同时卡死 → 机器耗尽资源）。修复：

- `legal_main_actions()` 过滤 `c.card.cost > p.stock.size`；
- `main_phase` 加 60 次、`attack_phase` 加 40 次安全上限。

修复后 eval 3 个种子均在 0.0–0.1 s 内结束。**注意：57.8% 的 dict 版 RL 也带此
bug 训练**，本次修复后引擎吞吐与对局分布都更干净。

**context + 联赛（`rl_mp.py` 新特性）**：每步动作策略用“字典项 + context 项”
双项打分（context 项是每个候选卡一个可学 logit），并把 `main_action`、
`attack_mode` 也纳入学习；每次 eval 后保存快照到 `trainer/models/league/`，
后续训练任务轮流拿历史快照当对手。

16386 局、3 worker（内存自适应）、lr 3e-4、每 2048 局评估 900 局：

| 训练局数 | eval 胜率 |
|---|---|
| 2064 | 59.8% |
| 4128 | 63.9% |
| 6192 | 63.4% |
| 8256 | 70.2% |
| 10320 | 81.4% |
| 12384 | 82.0% |
| 14448 | 85.0% |

306 秒跑完（53.6 局/s）。模型 `trainer/models/rl_ctx1.pt`；`export_rl.py` 导出
BC 兼容格式 `trainer/models/rl_ctx1.bc.pt`（state_dim 99 / card_dim 90），可交给
真实游戏插件评估。

