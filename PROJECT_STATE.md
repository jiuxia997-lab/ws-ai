# WS-AI 项目状态

依据 GitHub 上的提交、Issues 和 PR 恢复上下文。本页索引阶段事实和证据。任务负责人、进展和阻碍以关联 Issue 的最新确认记录为准。先读 [AGENTS.md](AGENTS.md) 的协作协议，再按任务阅读下方证据。

## 主线与目标

2026-12-11 核对 GitHub `main` 为 [`8a999eb`](https://github.com/jiuxia997-lab/ws-ai/commit/8a999ebeb9c62af357beb535d8be563b8c280263)，[PR #32](https://github.com/jiuxia997-lab/ws-ai/pull/32) 的跨电脑协作机制已合并。当前处于原生 Arena 决策链路验证之后、ACT 身份映射和双引擎独立对照之前。最终目标是多牌组统一策略，在冻结的 CH-0.7、V6、模型和牌表上独立测试 100 局，平衡先攻与座位，达到至少 60% 胜率且 95% 置信区间下界高于 50%。报告截断、回退和有效分母。

### 已合并或已有证据

- [Python 模拟器](trainer/sim/) 继续承担高速预训练与自对弈。[原生插件](trainer/plugin/) 在 CH-0.7 无图形宿主用于同权重筛选、定位规则差异。真实客户端用于最终留出评测。省去全量规则移植，同时保留原生执行证据和 Python 吞吐。
- [ArenaNet 与共享编码](trainer/sim/arena.py)、[原生 Python 适配](trainer/sim/native_arena.py) 和 [原生动作执行](trainer/plugin/NativeArena.cs) 使用原生协议 v1、动作编码 v2、Arena 权重格式 v3。策略只读当前席位公开观测和允许可见的候选。实际执行回执以会话、对局、决策及候选索引关联。已有六类主流程决策、显式教师回退、终局及异常轨迹隔离。
- 原实验的最终插件完成 13 局正常终局。1,094 条同输入离线重算与在线输出、执行回执一致，保留 833 条可审计的混合策略候选记录。原实验的 49 项单元测试和 67 项引擎回归通过。夹具权重的 Python 筛选为 4/32，原生单席对 V6 为 0/6，两端条件不同。独立双引擎对照和正式 V6 验收仍待完成。见[第二阶段报告](第二阶段_原生强化学习环境与训练闭环验证报告.md)和[同权重筛选](reports/native-arena-phase2/screening.json)。

### 下一阶段与门槛

| 顺序 | 任务 | 阻碍与验收 |
|---|---|---|
| A | [#29 原生 ACT 身份映射](https://github.com/jiuxia997-lab/ws-ai/issues/29)（3C 待独立验收） | 八类既定身份已有定向正路径证据。四牌组双席位及原有回归通过。本轮自然隔离局没有模型发起的结算回执。新增仅定向使用，范围见 [3C 报告](reports/native-act-phase3c.md)。 |
| B | [#30 双引擎独立候选及执行对照](https://github.com/jiuxia997-lab/ws-ai/issues/30)（待 A 验收） | 双方独立产生观测、候选、顺序、Mask 和执行证据。覆盖 bd2、xingta、tuizi、airen、双席位及每类至少 20 个自然帧，包含重排、隐藏信息不变性、升级高潮及复杂能力。按采集、编码、映射、规则归类首差。 |
| D | Trainer 主动训练接口 | A/B 质量门槛通过后验证 reset、observe、legal_actions、step、reward、terminated/truncated。隔离异常轨迹，在新 checkpoint 上做小规模更新验证。 |
| E/F | 并行性能与宿主优化 | 在质量验证后测 1/2/4/8 Worker，每档三个至少 60 秒的稳态窗口，保留至少 3 GiB 内存余量。记录有效决策吞吐、IPC 和回退等指标，仅按实测瓶颈优化。 |

## 协作状态

- [#28 本机基线](https://github.com/jiuxia997-lab/ws-ai/issues/28) 已验收关闭，探针路径修复及[复现报告](reports/native-probe-portability-issue28.md)已进入主线。特殊路径边界和不完整的 socket 异常栈仍待观察。
- [#29](https://github.com/jiuxia997-lab/ws-ai/issues/29) 接续分支为 `feat/native-act-mapping`。D1.1 任务 A（休息室检索目标与空选语义）开发结束，待同伴独立验收。Python 正式模式 104/104、完整规则入口 67/67。STS/W140-024 有目标及无目标两场定向实测各有一条实际 UseAct 请求与独立成功结算回执。见 [D1.1 A 交接及证据](reports/native-act-d11-a/README.md)。本轮未复验自然模型，正式训练准入为 0，FixtureAct 门禁保持不变。D1.1 任务 B（复合费用整体预检）和 C（集中后的分轮选择与结算）尚未开始。原会话收尾后以 Issue 最新交接评论为准核对远程 SHA、写入权和接续边界。3C 整体仍待独立验收，[#30](https://github.com/jiuxia997-lab/ws-ai/issues/30) 及正式训练尚未启动。
- 远程 `feat/native-replay-first-divergence`（[`6edf954`](https://github.com/jiuxia997-lab/ws-ai/commit/6edf954df8ee7001d8f5db4a676982fdea15a206)）用于回放首差和费用证据，不作为 #29 的接续分支。

### 换机或额度中断后从哪里继续

先查[对应 Issue](https://github.com/jiuxia997-lab/ws-ai/issues) 的最新负责人、授权、分支、完整 SHA、测试证据和下一步，再核对远程历史及[关联 PR](https://github.com/jiuxia997-lab/ws-ai/pulls)。按 [AGENTS.md 的交接流程](AGENTS.md#跨电脑接续与突然中断)确认唯一写入人，从最近已发布并核实的断点接续。WIP 仍待验收，未推送的成果需回原机核对。每次发布的细节记在原 Issue，本页只更新跨任务状态与门槛。

## 查证入口

- [运行说明](README.md)、[第一阶段实验](第一阶段_决策协议修复与原生无头实验报告.md)、[回放首差](REPLAY_CHECK.md)、[迁移验证](reports/migration-audit-2026-12-10/README.md)、[训练恢复与风险](reports/deep-risk-audit-2026-12-10/README.md)。
- [长期计划 v2](长期计划_v2_2026-12-09.md)用于追溯早期计划。当前执行顺序以上述阶段报告和已认领 Issue 为准。
