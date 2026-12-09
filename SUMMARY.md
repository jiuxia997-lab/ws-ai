# Weiss Schwarz CH-0.6 训练实验总结（2026-12-08）

> 目标：让模型从零学会玩 Weiss Schwarz（Emilia 镜像），并尽量超过游戏内置 AIVersion6。
> 协议：只用 `AI_Emilia Book` 卡组、双方同卡组镜像；p1 = 模型/规则，p2 = 内置 V6 教师；一局约 30–40 秒；3 实例并行约 3 局/分钟。

## 一句话结论

完成了从「接管游戏 AI」到「数据→BC→奖励→RL→宏观动作→规则注入」的完整闭环；**所有配置的胜率都落在 43%–53% 区间，与教师基线（45.6%）在统计上无法区分**。最稳的可用模型是 `bcv10.pt`（gate 0.6，136 局 47.1%）；攻略驱动的「V6+密度规则」点估计最高（312 局 52.2%），是该卡组下最值得继续投入的方向。

## 1. 系统架构

```
帧率放大
Weiss Schwarz.exe (train_client*)  ← BepInEx 5.4.23.2 + WsTrainPlugin.dll
        │  决策原语（选卡/攻击/高潮…）
        ▼
RemoteAI : AIVersion6  ——TCP JSON 一行协议——►  bridge_server.py
        ▲                                         │  collect: 记录 teacher 标签
        └────────── "a <int ...>" ◄───────────────┘  echo/heuristic/model/rl: 返回决策
                                                    │
                                            训练脚本（train_bc / awbc / offline_rl）
                                                    │
                                              models/*.pt
```

- 游戏副本：`train_client`、`train_client2…5`（BepInEx 补丁，原版未改）。
- 插件：`trainer/plugin/`（C#，`Railgun`/Harmony 补丁）；核心 `RemoteAI.cs` 覆盖 V6 的决策原语，`Plugin.cs` 负责配置、自动开局、胜负记录、PlayClimax 接管、攻击观察标签。
- 桥：`trainer/python/bridge_server.py`，端口 5555+i；协议 `{t,p,g,last,amt,opt,meta,teacher,cards,me,op}` → `a idx...`。
- 多开：`trainer/run_parallel.ps1`（端口 7777+i 通过 KCP patch 解决 `Address already in use`）、`stop_parallel.ps1`。
- 评估：`trainer/eval_once.ps1`（自动归档日志、跑 N 分钟、Wilson CI）、`trainer/collect_batch.ps1`。

## 2. 数据

| 文件 | 内容 | 条数 |
|---|---|---|
| `decisions_dual.jsonl` | 双方都带 `dkclimax` 的干净采集（含 attack/climax） | 19,457 |
| `decisions_bcv12.jsonl` | dual + V6+规则策略日志蒸馏（`heuristic.py` 输出） | 44,194 |
| `decisions_all.jsonl` | 早期合并集（bcv6 用） | 12,619 |
| `emilia_bc.jsonl` / `emilia_dagger.jsonl` | DAgger 数据 | 8,119 / 3,620 |

- 决策类型分布（dual）：target 5,525、attack 3,809、clock 2,859、add_hand 2,383、discard 2,334、level 1,478、mulligan 512、climax 399、sacrifice 158。
- 特征：`features.py`，STATE_DIM=**99**（双方血/手/费/牌库/血区/记忆/高潮区 + 场上 5 格 + 牌库浓度 `dkclimax/dk` 双方 + 类型），CARD_DIM=**82**（等级/费用/攻击力/魂/颜色/类别/状态/位置/32 维 trait hash/32 维 id hash/联动搭档数）。

## 3. 模型

双塔 Scorer（state 99→128，card 82→128，点积 + card bias），listwise CE；listwise 选卡/选攻击者/选高潮，mulligan 用 sigmoid。
主要模型：bcv5（含 climax，val 0.623）、bcv6（含 attack，0.619）、bcv10（dual 19k，0.560）、bcv11（dual+dagger 29k，0.553）、bcv12（密度规则蒸馏 44k，0.571）。
置信度门控：`choose_action(gate)` —— 模型 top-1 softmax 概率低于阈值时回退教师；评估配置 `gate 0.6/0.8/0.9`。

## 4. 奖励函数 v2（可选，训练在线策略用）

`trainer/config/reward.json`（22 键）+ `trainer/python/reward.py`；设计文档 `trainer/REWARD_DESIGN.md`。
- 终局：赢 +1 / 输 −1。
- 浓度（核心）：刷新时 `density=dkclimax/dk`，`refresh = 3.0*(density-0.2)`，再加 `density_edge`（≤0.10 额外罚，≥0.24 额外奖）。
- 伤害：造成 `0.07/点 ×(1+0.35·max(0,对手等级-1))`；承受 `0.07/点 × 等级系数[0.3,0.5,1.0,1.8] × 危险系数1.3`；到 3 级额外 +0.05。
- 资源：手牌+场面差、费用（上限 12）、费用区留高潮 −0.02/离 +0.01、手牌超 7 每张 −0.01。
- combo：每次高潮联动触发 +0.06；击杀 +0.03。
- shaping 总和 clip 到 ±0.9，保证终局 ±1 主导。

## 5. 结果总表（Emilia 镜像，p1 vs p2 V6）

| 配置 | 局数 | 胜 | 胜率 | 95% CI |
|---|---|---|---|---|
| 教师镜像基线 | 136 | 62 | 45.6% | 37.4–54.0% |
| bcv4 gate0.6 | 37 | 18 | 48.6% | 33.4–64.1% |
| bcv5 gate0.6 | 30 | 13 | 43.3% | 27.4–60.8% |
| bcv6 不接管攻击 gate0.6 | 22 | 12 | 54.5% | 34.7–73.1% |
| bcv7（加浓度特征）gate0.6 | 34 | 14 | 41.2% | 26.4–57.8% |
| bcv9（双向浓度）gate0.6 | 43 | 20 | 46.5% | 32.5–61.1% |
| bcv10 gate0.6 | 136 | 64 | 47.1% | 38.6–55.7% |
| bcv10 gate0.8 | 45 | 24 | 53.3% | 39.1–67.1% |
| bcv10 gate0.9 | 43 | 20 | 46.5% | 32.5–61.1% |
| bcv11（DAgger）gate0.5 | 57 | 20 | 35.1% | 24.0–48.1% |
| bcv12（规则蒸馏）gate0.6 | 59 | 27 | 45.8% | 33.7–58.3% |
| 攻击执行保真（echo+macro，V6 同构） | 77 | 38 | 49.4% | 39.0–59.8% |
| bcv10 gate0.6 + macro | 128 | 61 | 47.7% | 39.3–56.2% |
| awbc1（奖励加权 BC）gate0.6 | 41 | 21 | 51.2% | 36.5–65.7% |
| RWR（离线 RL 微调）gate0.6 | 18 | 9 | 50.0% | 29.0–71.0% |
| 在线 RL v1 gate0.6 | 24 | 10 | 41.7% | 24.5–61.2% |
| 在线 RL v2 gate0.6 | 33 | 15 | 45.5% | 29.6–62.3% |
| V6+规则（heuristic，攻略） | 312 | 163 | 52.2% | 46.6–57.7% |
| bcv10 gate0.6 + 规则（hybrid） | 64 | 32 | 50.0% | 38.1–61.9% |

> 所有 CI 与基线重叠；样本量下 45%–53% 之间无法区分优劣。

## 6. 规则学习（2026-12-08 上午）

- 规则全书（43 页 OCR）→ `trainer/RULES.md`；两篇攻略（高潮卡 PPT 26 页、新手卡组 DOCX）→ `RULES.md` 第 11/12 节。
- 已落地规则（`heuristic.py`）：
  - `accel`：卡组即将耗尽且有加速（Draw/SearchDeck 类）可选效果 → 接受。
  - `denshold`：卡组浓度 ≥0.25 且卡组 ≥8 张时，拒绝纯抽牌效果（压缩失败保护）。
  - `denspush`：浓度 ≤0.10 且卡组 ≥12 张时，接受纯抽牌（推掉死卡/肉）。
  - `hold`：卡组 ≤1 张时拒绝加速抽（保留刷新窗口）。
- V6+规则实测 312 局 52.2%（CI 46.6–57.7）：规则触发频率约 63–73 次/8.1k 决策，方向正确但余量小。

## 7. 关键教训

1. **BC 的天花板是教师**：所有 DAgger/蒸馏变体都在 V6 附近，训练数据越多只是更接近 V6。
2. **执行层保真很重要**：攻击阶段简版实现曾把胜率拖到 26–33%；用反射复刻 V6 私有逻辑后回到 49%。
3. **门控会掩盖学习**：gate 0.6 时 ~60–70% 决策是教师，模型提升被平均掉；gate 0.8–0.9 反而更接近真实水平。
4. **方差是最大敌人**：每局回报 std≈0.9，44 局才能把 ±15pp 的 CI 收窄到 ±10pp；判断"是否更强"需要数百局。
5. **规则层几乎免费**：V6 本身对浓度管理不敏感（PICK 的 AttackOrder 优先级实际多为 0），三条规则即可把点估计抬到 52%，但需要更多局验证。

## 8. 如何运行

```powershell
# 采集（3 实例，Emilia 镜像）
.\trainer\run_parallel.ps1 -Count 3 -Mode collect `
  -PlayerDecks @('AI_Emilia Book','AI_Emilia Book','AI_Emilia Book') `
  -AiDecks     @('AI_Emilia Book','AI_Emilia Book','AI_Emilia Book')
.\trainer\stop_parallel.ps1

# 训练
cd trainer\python
python train_bc.py --data ../data/decisions_dual.jsonl --out ../models/bcv13.pt --epochs 15

# 评估（自动归档、计时、CI）
cd ..\..
.\trainer\eval_once.ps1 -Model bcv13.pt -Gate 0.6 -Minutes 20 -Tag bcv13

# 规则教师 / 混合
.\trainer\eval_once.ps1 -Model bcv10.pt -Gate 0.6 -HybridRules -Minutes 20 -Tag hyb
```

## 9. 结论与建议

- 在「纯选卡 BC」框架内已到天花板（≈V6）。
- 若要真正超过 V6，优先级建议：
  1. **规则/知识注入**（成本低、已验证 +6.6pp 点估计）：把 `RULES.md` 的进攻时机、side/frontal、事件/助太刀用法写成规则层，与模型融合。
  2. **千局级数据 + 离线 RL/搜索**（成本高）：每局回报方差大，至少 1000+ 局；或做回合级 MCTS（需快速前向模拟器）。
  3. **宏观动作**（已验证执行层可行但收益中性）：顺序、换人、时计管理等。
- 不建议继续在同规模数据上加大 BC/DAgger 投入。

## 10. 文件地图

| 路径 | 说明 |
|---|---|
| `trainer/plugin/` | BepInEx 插件（RemoteAI/Plugin/Bridge） |
| `trainer/python/bridge_server.py` | 决策桥（collect/echo/model/heuristic/rl/hybrid） |
| `trainer/python/features.py` | 特征（99/82 维） |
| `trainer/python/train_bc.py` / `policy.py` | BC 训练与推理 |
| `trainer/python/heuristic.py` | V6+密度规则教师 |
| `trainer/python/reward.py` / `config/reward.json` | 奖励函数 v2 |
| `trainer/python/awbc.py` / `offline_rl.py` / `rl_policy.py` | 奖励加权 BC / RWR / 在线 RL |
| `trainer/RULES.md` | 规则书 + 两篇攻略笔记 |
| `trainer/RESULTS.md` | 全量实验记录（含每次评估） |
| `trainer/REPORT.md` | 阶段报告 |
| `trainer/models/*.pt` | 模型（bcv5/6/10/11/12、awbc1、rwr、rl） |
| `trainer/data/*.jsonl` | 采集数据、评估结果、奖励日志 |


## 16. 无头引擎（B 路线，2026-12-08）
- 源码：D:\wsgcwj\CyberWS-main（Unity 2020.3.48f1c1），Python 实现 trainer/sim/。
- 机械规则完整；效果解释器 + 238 个宏，三套卡组 778 条效果行 100% 命令名；5 个单测通过。
- 自对弈 ~10 局/秒、1000 局 0 崩溃；模型接入后 13–16 局/秒。
- 报告：trainer/sim/ENGINE_REPORT.md。
