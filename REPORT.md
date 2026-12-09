# Weiss Schwarz 训练实验报告（最终版，2026-12-08）

## 1. 目标

在《Weiss Schwarz》游戏里训练一个能自动对战的模型，并通过实验量化它相对内置 AI（AIVersion6）的强弱。

## 2. 系统架构

- **游戏端**：复制游戏到 `train_client`、`train_client2/3/4/5`（BepInEx 5.4.23.2，原目录不动）。
- **插件**（`trainer/plugin/`）：`WsTrainPlugin.dll`
  - BepInEx 插件：自动开 MainMenu → 进 Duel、加速（TimeScale 50）、重开对局（GameEndCheck prefix）、KCP 端口改写（多实例）。
  - `RemoteAI : AIVersion6`：覆盖全部决策原语，把请求 JSON 发给本地 bridge，执行返回的下标。
  - 覆盖的决策：mulligan、level、clock、discard、rest、sacrifice、add_hand、target、yesno、multi、slot_place/move、use_effect、encore、scry、effect_order、climax（PlayClimax hook）、attack（宏观动作实验）。
  - 可选：`RealClimaxRatio`（真实浓度预测）、`MacroAttackP1`、`MacroAttackHeuristic`。
- **Bridge**（`trainer/python/bridge_server.py`）：TCP 127.0.0.1:5555+i，一行 JSON 请求/响应；模式 collect（采集教师标签）/ echo（纯教师）/ model（模型接管 p1，gate 门控）/ heuristic / rl（REINFORCE 训练）。
- **特征**（`trainer/python/features.py`）：CARD_DIM 82（含 combo 同伴数）、STATE_DIM 99（含双方牌库浓度、公开区域、hand zone、meta、类型 one-hot）。
- **模型**（`trainer/python/train_bc.py`）：双塔 Scorer（state 99→128、card 82→128，点积 + card bias），listwise 交叉熵。
- **并行**：`trainer/run_parallel.ps1` 可同时跑 2–5 个实例；3 个是吞吐最优（约 3 局/分钟，5 个反而更慢）。

## 3. 数据

- 采集对局（含教师标签）：约 150+ 局、2 万条决策。
- `decisions_dual.jsonl`：19457 条（双方均带浓度字段，target 5525、attack 3809、clock 2859、add_hand 2383、discard 2334、level 1478、mulligan 512、climax 399、sacrifice 158）。
- 卡组固定为 AI_Emilia Book 镜像（用户指定）。

## 4. 模型版本（val top-1 教师一致率）

| 模型 | 数据 | val top-1 |
|---|---|---|
| bc1 | 1702 | 0.400 |
| bcv5 | 12619 | 0.623 |
| bcv6（含 attack） | ~1.7 万 | 0.619 |
| bcv7（+单侧浓度） | 23166 | — |
| bcv9（双密度） | 11935 | 0.554 |
| bcv10（双密度大样本） | 19457 | 0.560 |
| awbc1（奖励加权） | eval 日志 | — |

## 5. 奖励函数

`trainer/config/reward.json` + `trainer/REWARD_DESIGN.md`：终局 ±1，shaping 由伤害（含等级权重与危险系数）、场面/手牌差、费用区、刷新增益（浓度核心，权重 3.0）、combo、击杀、手牌溢出组成，clip ±0.9。

## 6. 评估结果（Emilia 镜像，p1 模型 vs p2 AIVersion6，gate 0.6）

| 配置 | 局数 | 胜率 |
|---|---|---|
| 教师基线 | 136 | 45.6% |
| bcv10 | 88 | 48.9% |
| bcv10 gate 0.8 | 45 | 53.3% |
| awbc1 | 41 | 51.2% |
| bcv9 | 43 | 46.5% |
| bcv6（不接管攻击） | 22 | 54.5% |
| bcv7 | 34 | 41.2% |
| bcv5 | 30 | 43.3% |
| RL v2 | 33 | 45.5% |
| RWR | 18 | 50.0% |
| **bcv10+macro（攻击顺序，V6 同构执行）** | 128 | 47.7% |
| **攻击执行保真（echo+macro）** | 77 | 49.4% |
| **bcv11（dual+dagger 29k）gate0.5+macro** | 57 | 35.1% |

所有配置的 95% CI 都与基线重叠，没有统计显著的超越。

## 7. 关键教训

1. **门控稀释**：gate 0.6 时约 60–70% 决策仍用教师，模型只有 30–40% 机会改变局面。
2. **宏观动作执行层已解决，但收益中性**：攻击阶段已用反射与 V6 同构（保真 49.4%），模型选攻击者 128 局 47.7%，与基线无显著差异；DAgger 合并没有提升（bcv11 35.1%）。
3. **RL 方差**：每局回报 std≈0.9，100 局级别 REINFORCE 学不动；RWR/Q 值同样受标签噪声限制。
4. **规则**：伤害取消是整次攻击级别（翻到任意高潮取消全部伤害）；侧面攻击按正面角色等级减伤；刷新后 1 张进时计不可取消 → 浓度是关键但非免费。
5. **工程**：KCP 固定 7777 端口需按实例改写；Start-Process 的 ArgumentList 不能含空串；含空格路径需用相对路径；后台任务的 sleep+stop 会与下一任务冲突。

## 8. 运行方式

```powershell
# 采集（教师标签）
.\trainer\run_parallel.ps1 -Count 3 -Mode collect

# 评估（模型 p1，门控 0.6）
.\trainer\eval_once.ps1 -Model bcv10.pt -Gate 0.6 -Count 3 -Minutes 15 -Tag myrun

# 奖励日志
# 每局写 trainer/data/reward_instN.jsonl，可用 reward_report.py 汇总
```

## 9. 下一步建议

- **搜索**：MCTS/rollout + 对手模型，而非纯策略；
- **自博弈**：双方都用模型，用胜负做对比学习；
- **更多宏观动作**：出牌顺序、换人顺序、用效果目标选择；
- **数据规模**：千局级采集（3 实例约 3 局/分钟，10 小时约 1800 局）；
- **攻击执行已保真**：后续应转向「选卡+策略」而非执行细节；离线 RL/搜索是剩余杠杆。


## 更新（2026-12-08 中午）

- 攻击阶段 2.0（反射复刻 V6 私有逻辑）保真验证 77 局 49.4%（CI 39.0–59.8），执行层不再是瓶颈；模型选攻击者 128 局 47.7%（CI 39.3–56.2）。
- DAgger/bcv11：57 局 35.1%，无收益。
- 攻略驱动的密度规则教师（heuristic.py）：312 局 **52.2%**（CI 46.6–57.7），点估计最高但未显著；hybrid（模型+规则）64 局 50.0%。
- 规则蒸馏 bcv12（44k 条，val 0.571）：59 局 45.8%。
- 结论：纯 BC/DAgger/RL 在现有规模到达 V6 天花板；下一步优先规则知识注入 + 千局级数据。
