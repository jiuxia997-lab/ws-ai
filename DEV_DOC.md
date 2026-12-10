# Weiss Schwarz 博弈实验 · 开发文档

> 2026-12-10 归档修正：开发目录与 Git 根目录已统一为 `D:\Weiss Schwarz CH-0.6\trainer`，唯一开发引擎在其 `trainer/sim/`；原 `EmiliaSelfPlay` 路径是该目录的 Junction。`fixed_engine/`、`sim/` 和 `emilia_selfplay/` 已按用户要求移除，历史内容可从 Git 读取；本文旧实验数字和命令用于追溯。自动提交已禁用。当前使用说明见 `README.md`、`MIGRATION.md`、`LEGACY_REMOVAL.md` 和 `reports/migration-audit-2026-12-10/README.md`。

> 版本：2026-12-08 · 工作区 `D:\Weiss Schwarz CH-0.6`
> 一句话：给《Weiss Schwarz CH-0.6》做了一套「插件采集 + 行为克隆/门控 + 无头引擎自对弈」的实验平台，
> 目标是把游戏内置 AI（AIVersion6）当作起点，逐步做出更强的对局策略。

---

## 1. 项目概述

### 1.1 目标

- 训练一个能实际游玩《Weiss Schwarz》(CH-0.6, Unity 2020.3.48f1c1) 的策略模型；
- 以游戏内置 AI `AIVersion6`（下称 V6）为教师与基线；
- 长期目标：通过高速自对弈 + 策略梯度/搜索，超过 V6 水平。
- 训练卡组限制：仅使用用户指定的 **AI_Emilia Book**（镜像对局为主）。

### 1.2 当前结论（截至本文档）

| 路线 | 状态 | 结论 |
|---|---|---|
| BC（行为克隆） | 完成 | 能复现教师选卡（一致率 ~80%），但胜率 ≈ 教师基线 |
| 门控 BC | 完成 | gate 0.5–0.9 全在 46–53%，与基线 45.6% 无显著差异 |
| DAgger / AWBC / RWR | 完成 | 无显著提升 |
| 在线 RL（游戏内） | 完成 | ~100 局规模学不动 |
| 宏观动作（攻击接管） | 完成 | 执行层已保真，但收益中性 |
| 规则注入（密度规则教师） | 完成 | 52.2%（312 局），略高于基线但 CI 重叠 |
| **无头引擎（B 路线）** | **已交付 v1** | 11 局/秒、规则/效果 100% 覆盖卡组、单测通过 |
| **引擎内策略梯度** | **进行中** | 8000 局自对弈训练已启动 |

关键数字（详见 §8 实验结果）：

- 教师镜像基线：**45.6%**（136 局，p1 视角）；
- 最佳 BC 配置：**53.3%**（gate 0.8，45 局）与 **54.5%**（bcv6 空接攻击，22 局），但均样本小、CI 与基线重叠；
- 规则教师（V6+密度规则）：**52.2%**（312 局，CI 46.6–57.7%）。

---

## 2. 总体架构

系统分三层，互相独立、可分别使用：

```
┌───────────────────────────── 第 1 层：游戏侧采集与决策 ─────────────────────────────┐
│  BepInEx 插件 WsTrainPlugin                                                          │
│    ├ Plugin.cs       自动开局、加速、配置、决策入口（Ask/LogObserved）               │
│    ├ RemoteAI.cs     AIVersion6 子类：覆盖全部决策原语，发请求给 bridge              │
│    └ Bridge.cs       TCP 客户端（127.0.0.1:5555+i），一行 JSON 请求/答案             │
│  多开：train_client / train_client2..5（BepInEx + 插件；KCP 端口 7777+i）             │
└──────────────────────────────────────────────────────────────────────────────────────┘
                                    │ decisions_*.jsonl / reward_*.jsonl
                                    ▼
┌───────────────────────────── 第 2 层：数据与模型 ──────────────────────────────────┐
│  bridge_server.py     collect（教师回显）/echo /model（BC+门控）/heuristic /rl      │
│  features.py          状态 99 维、卡 82 维                                             │
│  train_bc.py          双塔 listwise 交叉熵，输出 *.pt                                  │
│  policy.py            加载 ckpt、评分、门控、集成推理                                  │
│  reward.py            v2 奖励函数（用户可配置）                                        │
└──────────────────────────────────────────────────────────────────────────────────────┘
                                    │ 规则/状态知识
                                    ▼
┌───────────────────────────── 第 3 层：无头引擎（B 路线）────────────────────────────┐
│  trainer/fixed_engine/sim/ 纯 Python，无 Unity 依赖                                   │
│    cards.py / state.py / rules.py / effects.py / encode.py / players.py               │
│    selfplay.py / arena.py / test_engine.py                                            │
│  依据：D:\wsgcwj\CyberWS-main（本游戏源码，Unity 2020.3.48f1c1）                       │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 目录结构

```
D:\Weiss Schwarz CH-0.6\
├─ Weiss Schwarz.exe                 原版游戏（未改动）
├─ train_client\                     训练副本 1（BepInEx + 插件，Cards 用 junction 指向原版）
├─ train_client2..5\                 多开副本
├─ .tools\                           反编译源码、OCR、工具、日志、临时文件
│   ├─ decompiled\                   ilspycmd 反编译的 Assembly-CSharp（133 个 .cs）
│   ├─ dotnet\ , dotnet-home\ , tmp\ 自带的 .NET SDK 与构建环境
│   ├─ rules_ocr.txt                 规则书 OCR（43 页）
│   └─ ws_combat_ppt.txt 等          攻略/PPT 提取文本
├─ trainer\
│   ├─ plugin\                       WsTrainPlugin.csproj + Plugin.cs / RemoteAI.cs / Bridge.cs
│   ├─ python\                       bridge_server.py / features.py / train_bc.py / policy.py /
│   │                                reward.py / dagger_data.py / awbc.py / offline_rl.py 等
│   ├─ fixed_engine\sim\             当前无头引擎与 Arena 入口
│   ├─ sim\                          旧引擎归档（见 sim\FROZEN.md）
│   ├─ data\                         decisions_*.jsonl / eval_*.jsonl / reward_*.jsonl / results_*.jsonl
│   ├─ models\                       bcv5..bcv12.pt / awbc1.pt / rwr.pt / rl_engine.pt
│   ├─ config\                       reward.json 等
│   ├─ *.ps1                         run_parallel / stop_parallel / eval_once / echo_once / rl_once / collect_batch
│   └─ *.md                          README / RESULTS / REPORT / SUMMARY / RULES / REWARD_DESIGN / ENGINE_REPORT
└─ D:\wsgcwj\                        用户提供的源码：CyberWS-main + WS-CN-CARDDATA-master
```

---

## 4. 第 1 层：游戏侧插件

### 4.1 原理

游戏把所有对局决策集中在 `AI` 抽象类的 virtual 方法上（`AIVersion6` 覆盖了几乎全部）。
`Player` 通过 `ai.ChooseXxx(...)` 取答案。因此把 `Player.ai` 换成自定义 `AIVersion6` 子类，
就能在**每个决策点**插入我们的逻辑，其余流程仍由原游戏执行。

### 4.2 关键类

| 文件 | 作用 |
|---|---|
| `Plugin.cs` | BepInEx 入口；自动进 Duel、TimeScale=50、开局/重开循环、配置项、`Ask()` 发请求 |
| `RemoteAI.cs` | `class RemoteAI : AIVersion6`；override 全部决策原语；构造 JSON 快照（zone/cards） |
| `Bridge.cs` | TCP 客户端；请求一行 JSON、答案一行 `a <idx...>`；10 秒超时 |

### 4.3 决策点与 JSON 协议

请求（单行 JSON）核心字段：

```json
{"t":"target","p":1,"g":12,"last":1,"amt":1,"opt":true,"meta":"...",
 "teacher":[0],"cards":[{"i":0,"id":"RZ/...","lv":0,"co":1,"pw":1500,"so":1,
 "col":"Blue","cat":"C","tr":["魔法"],"st":false,"pos":0,"rest":false,"fa":false}],
 "me":{"lv":2,"clk":4,"stk":3,"hnd":6,"dk":20,"wr":8,"mem":0,"clx":0,
       "combo":2,"stkid":[...],"stkclimax":1,"dkclimax":5,"hand":[...],"stage":[null,"id",...]},
 "op":{...}}
```

答案：

```
a 0 3 2      # 依次为每个决策点选中的候选下标（多选/顺序决策时多个）
```

决策类型：`mulligan, level, clock, discard, rest, sacrifice, add_hand, target,
yesno, multi, slot_place, slot_move, use_effect, encore, scry, effect_order, climax, attack`。

### 4.4 多开

- 每个实例：`BridgePort = 5555 + i`、`NetworkPort = 7777 + i`（KCP 默认端口冲突已用 Harmony patch 修复）；
- 游戏窗口 640×360 弹出、`TimeScale=50`、`targetFrameRate=1000`；
- 吞吐：3 实例约 **3 局/分钟**；5 实例反而更慢（CPU 过订阅）→ 3 实例最稳。

### 4.5 常用配置（`BepInEx\config\ws.trainer.cfg`）

| 键 | 说明 |
|---|---|
| `TimeScale` | 游戏速度（默认 50） |
| `AutoStart` / `PlayerDeck` / `AiDeck` | 自动开局与卡组 |
| `LogDecisions` | 是否写决策日志 |
| `UseTeacher` / `UseTeacherP1/P2` | 是否把该玩家的 V6 决策作为教师标签 |
| `ModelTypes` | 哪些决策类型走模型（默认不含 mulligan/attack/climax） |
| `BridgePort` / `NetworkPort` | 端口 |
| `MacroAttackP1` / `MacroAttackHeuristic` | 攻击阶段接管（实验性，默认关） |
| `RealClimaxRatio` | 用真实牌库高潮率替代 V6 公式（实验性） |

---

## 5. 第 2 层：数据与模型

### 5.1 数据文件

| 文件 | 内容 |
|---|---|
| `decisions_*.jsonl` | collect 模式逐决策记录（含 `teacher` 教师答案） |
| `eval_*.jsonl` | model 模式记录（`{"req":...,"ans":...}`，含构建时状态） |
| `reward_*.jsonl` | 每局奖励分解（`total/damage/refresh/density_mean/...`） |
| `results_*.jsonl` | 每局胜负（`{"g":..,"result":"p1"/"p2"}`） |
| `decisions_dual.jsonl` | 双方都有 `dkclimax` 的快照（训练用主数据） |

### 5.2 特征（`trainer/python/features.py`）

- 状态 99 维：双方各 8 维（等级/时计/费用/手牌/牌库/休息室/记忆/高潮）+ 场面 10 维 +
  牌库哈希 32 + 决策类型 one-hot 17 + meta 分桶 16 + 牌库高潮浓度（双方各 1）+ 回合等 5；
- 卡 82 维：等级/费用/攻击力/魂、颜色 one-hot、类别、状态、站位、横置、`fa`、
  trait 哈希 32、id 哈希 32、combo 搭档数 1。

### 5.3 BC 训练（`train_bc.py`）

- 双塔：`state_enc(99→128)`、`card_enc(82→128)`，点积 + 卡 bias，listwise 交叉熵；
- 按 `(文件, 局号)` 划分验证集，避免同局泄漏；
- 输出 `{"state_dict","state_dim","card_dim","val_top1"}`。

### 5.4 门控推理（`policy.py`）

- `gate > 0`：对模型 top-1 做 softmax，置信度 < gate 时回退教师（V6）；
- 支持多模型集成（`load_ensemble`，logit 平均）；
- `_fit` 兼容旧维度 checkpoint。

### 5.5 奖励函数 v2（`reward.py` + `config/reward.json`）

设计文档见 `trainer/REWARD_DESIGN.md`。总式：

```
shaping = clip(Σ 分量 + combo_bonus, ±0.9)
total   = shaping + (赢 +1 / 输 −1)
```

主要分量：伤害造成/承受（带等级与危险系数）、卡差、费用、费用区高潮惩罚、
**刷新浓度（权重 3.0，一等公民）**、combo 奖励、手牌溢出、击杀奖励。

---

## 6. 实验流程与脚本

### 6.1 采集（教师数据）

```powershell
# 3 实例，Emilia 镜像
.\trainer\run_parallel.ps1 -Count 3 -Mode collect `
  -PlayerDecks @('AI_Emilia Book','AI_Emilia Book') `
  -AiDecks     @('AI_Emilia Book','AI_Emilia Book')
```

### 6.2 评估（模型 vs 教师）

```powershell
.\trainer\eval_once.ps1 -Model bcv10.pt -Gate 0.6 -Minutes 15 -Tag bcv10g06
```

输出 `results_inst*.jsonl` + 汇总（胜率与 Wilson CI）。

### 6.3 规则教师（V6 + 密度规则）

```powershell
.\trainer\run_parallel.ps1 -Count 3 -Mode heuristic `
  -CardData '..\data\cards_rezero' `
  -PlayerDecks @('AI_Emilia Book','AI_Emilia Book') `
  -AiDecks     @('AI_Emilia Book','AI_Emilia Book')
```

规则：`denshold`（浓度高时不抽牌）、`denspush`（浓度低时抽牌）、`accel`（牌库将尽时刷新）、
`hold`（攻击前手牌/牌库管理）、`spend`（费用区高潮优先花掉）。

### 6.4 训练

```powershell
python -X utf8 trainer\python\train_bc.py --data trainer\data\decisions_dual.jsonl `
  --out trainer\models\bcv_next.pt --epochs 15
```

### 6.5 动作日志转训练集（DAgger）

```powershell
python -X utf8 trainer\python\dagger_data.py --in trainer\data\eval_inst1.jsonl ...
```

（注意：eval 日志是 `{"req":..,"teacher":..}` 包装，需先展平再喂 `train_bc.py`。）

---

## 7. 第 3 层：无头引擎（B 路线）

本节以下内容和仓库中的 `sim/ENGINE_REPORT.md` 记录旧引擎的历史实现与结果。当前引擎入口为主项目 `EmiliaSelfPlay/trainer/sim/`。

### 7.1 为什么用源码移植

用户提供的 `D:\wsgcwj\CyberWS-main` 就是本游戏源码（Blake Thoennes 开源版衍生，
Unity 2020.3.48f1c1，与安装版一致），因此规则/效果可以逐条对照移植，而不是靠猜。

### 7.2 模块

| 文件 | 作用 |
|---|---|
| `cards.py` | 解析 CardData（43146 张卡 / 54076 效果块），宏展开（238 个 Define），嵌套效果块提升 |
| `state.py` | `CardInst / Zone / PlayerState / GameState`；`snapshot()` 与插件 JSON 同构 |
| `rules.py` | 回合流程、抽牌、时计、升级、攻击、伤害、刷新、再演、结束；`fire()` 效果钩子 |
| `effects.py` | DSL 解释器（76 个命令，静态/主动模式，未知命令安全降级） |
| `encode.py` | 引擎状态 → 插件 JSON（复用 BC/RL 特征） |
| `players.py` | `HeuristicDriver`（基线/教师回退）、`PolicyDriver`（BC 推理） |
| `selfplay.py` | 随机策略自对弈 + 守恒检查 |
| `eval_policy.py` | 引擎内快速评估（BC vs 启发式） |
| `rl.py` / `rl_train.py` | 策略梯度（采样/轨迹/REINFORCE/自对弈训练） |
| `test_engine.py` | 5 个机械规则单测 |
| `coverage.py` / `report_commands.py` | 效果命令覆盖率与清单 |

### 7.3 覆盖与验证

- 效果命令：实现 **76** / 枚举 252；三套卡组用到 **62** 个，缺口 **0**；
- 效果行：778 条（含宏展开），运行时 0 条 unsupported；
- 单测 5/5；自对弈 200 局 0 崩溃（约 11 局/秒）；1000 局压力 98 秒 0 崩溃；
- BC 模型接入：约 12–16 局/秒，模型 vs 启发式 ≈ 44.7%（300 局）。

### 7.4 已知差异（保真边界）

未建模垫卡/标记、`Change` 换装、合体、特殊触发图标（Book/Door/Gate/Pool/Return/Shot/Bag）；
检索/选牌用贪心近似；RNG 与 Unity 不同；因此引擎适合训练/搜索，不适合复现单局录像。

### 7.5 自对弈策略梯度（旧引擎历史记录）

`rl_train.py`：共享网络自对弈，`LEARN_TYPES = {level, clock, climax, attack_choice, end_discard}`
走策略采样，其余决策走启发式；REINFORCE + EMA baseline + 熵正则 + 梯度裁剪。
当前配置：8000 局、batch 16、lr 3e-4、temp 1.0、eval 每 512 局（200 局）。

```powershell
python -X utf8 trainer\sim\rl_train.py --games 8000 --batch 16 `
  --eval-every 512 --eval-games 200 --init bcv10.pt --out rl_engine.pt
```

---

## 8. 实验结果汇总

### 8.1 在线评测（p1 = 被测方，p2 = 教师 V6，Emilia 镜像）

| 配置 | 局数 | 胜率 | 95% CI |
|---|---:|---:|---|
| 教师镜像基线 | 136 | 45.6% | 37.4–54.0 |
| bcv5 gate0.6 | 30 | 43.3% | 27.4–60.8 |
| bcv6 gate0.6（空接攻击） | 22 | 54.5% | 34.7–73.1 |
| bcv7 gate0.6（浓度特征） | 34 | 41.2% | 26.4–57.8 |
| bcv9 gate0.6（双方浓度） | 43 | 46.5% | 32.5–61.1 |
| bcv10 gate0.6 | 136 | 47.1% | 38.6–55.7 |
| bcv10 gate0.8 | 45 | 53.3% | 39.1–67.1 |
| bcv11 gate0.5 + macro | 57 | 35.1% | 24.0–48.1 |
| bcv12 gate0.6（规则蒸馏） | 59 | 45.8% | 33.7–58.3 |
| awbc1 gate0.6 | 41 | 51.2% | 36.5–65.7 |
| RL v2 gate0.6 | 33 | 45.5% | — |
| 规则教师（V6+规则） | 312 | 52.2% | 46.6–57.7 |
| 攻击保真（echo+macro） | 77 | 49.4% | — |
| bcv10 + macro | 128 | 47.7% | 38.8–56.8 |

> 所有 CI 与基线 45.6% 重叠；没有达到统计显著的超越。
> 早期 50%/44%/54% 的基线波动说明镜像 p1 座位本身有 ±5 个点噪声。

### 8.2 关键结论

1. **BC 天花板 ≈ 教师**：数据来自 V6，模仿不可能超过教师；
2. **门控不改变结论**：大多数决策回退教师时，模型提升被淹没；
3. **规则注入（密度）方向正确**：52.2%（312 局）是最高的大样本结果，但 ≈ 基线 + 5 个点；
4. **浓度与胜率正相关**（奖励日志 2258 局）：赢局 `density_mean` 0.224 vs 输局 0.206，r=0.243；
5. **提升需要机制变化**：更多数据 / 搜索 / 自对弈 RL —— 因此转 B 路线无头引擎。

---

## 9. 规则要点（详见 `trainer/RULES.md`）

- 伤害取消是**整次攻击**级别：逐张翻牌，翻到任意高潮 → 本次全部取消；
- 侧面攻击减「正面角色等级」点魂，等级 0 不减；直接攻击 +1 魂；
- 刷新：休息室洗回牌库 + 顶 1 张进时计（不可取消），时计 7 张升级；
- 高潮浓度 = 刷新瞬间休息室浓度；提高手段：早刷新、把高潮用出去（费用区高潮=死牌）、
  攻击时把牌库压到约 1 张；
- 费用区是「栈」：顶触/底触不同；反压缩（洗费/摇匀）能重置浓度；
- 攻击前压牌库到约 4 张、开潮后留 1 张，可最大化触发利用率（高展 PPT 经验）；
- 手牌上限 7；再演默认③费用；助太刀无视颜色；反击事件需颜色。

---

## 10. 工程踩坑记录（重要）

| 问题 | 原因/解决 |
|---|---|
| 插件 DLL 复制失败 | 游戏运行时文件被映射 → 先 `stop_parallel.ps1` |
| `ArgumentList` 报“参数为 Null 或空” | 空字符串不能进 `Start-Process -ArgumentList`；路径含空格要用 junction/相对路径 |
| `bridge_server.py: unrecognized arguments: Schwarz CH-0.6\...` | 同上，`-CardData` 路径含空格被拆 |
| PowerShell 中文/引号转义失败 | 改用 edit 工具直接改文件 |
| 每次新 pwsh 执行策略被拒 | 先 `Set-ExecutionPolicy -Scope Process Bypass -Force` |
| .NET 构建失败（Access denied） | `DOTNET_CLI_HOME`、`TMP/TEMP` 指到 workspace 内 |
| 游戏第二实例卡死 | KCP 端口 7777 冲突 → Harmony patch `KcpTransport.ServerStart` |
| 后台 sleep+stop 杀死新任务 | 同一时间只允许一组实例任务 |
| eval 日志格式 | `{"req":...}` 包装，训练前必须展平 |
| 去重错误 | 按 `(g,t,teacher,len(cards))` 会合并不同实例同号对局 |

---

## 11. 2026-12-08 的状态与下一步（历史记录）

### 11.1 状态

- 游戏插件、采集、BC/门控、奖励系统、规则教师：**完成**；
- 无头引擎 v1：**完成**（11 局/秒、覆盖 100%、单测通过、报告已写）；
- 引擎内 RL：**进行中**（8000 局自对弈后台运行，日志 `.tools/rl_train.log`）。

### 11.2 下一步（按优先级）

1. 收 RL 结果：观察 eval 曲线能否超过启发式 p1 的 **52.3%**；
2. 回放校验器：用 `decisions_dual.jsonl` 逐决策对齐引擎状态（目标一致率 ≥95%）；
3. 引擎补全：垫卡/标记、`Change`、特殊触发图标；
4. 搜索式规划：价值网络先验 + 回合级 MCTS（引擎已够快）；
5. 扩大数据：后台多开采集 1000+ 局，用于 BC 预训练/课程学习。

### 11.3 交付物清单

- 历史规则/效果引擎副本：仓库内 `fixed_engine/sim/*.py` 与 `sim/*.py`；当前主项目为 `D:\wsgcwj\WS-CN-CARDDATA-master\EmiliaSelfPlay`；
- 游戏侧：`trainer/plugin/*`（含多开、宏动作、高潮/攻击决策）；
- 数据与模型：`trainer/data/`、`trainer/models/`；
- 文档：`trainer/README.md`、`RESULTS.md`、`REPORT.md`、`SUMMARY.md`、`RULES.md`、`REWARD_DESIGN.md`、`ENGINE_REPORT.md`、本文档。
