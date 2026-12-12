# WS-AI 项目状态

依据 GitHub 上的提交、Issues 和 PR 恢复上下文。本页索引阶段事实和证据。任务负责人、进展和阻碍以关联 Issue 的最新确认记录为准。先读 [AGENTS.md](AGENTS.md) 的协作协议，再按任务阅读下方证据。

## 主线与目标

2026-12-11 核对 GitHub `main` 为 [`8a999eb`](https://github.com/jiuxia997-lab/ws-ai/commit/8a999ebeb9c62af357beb535d8be563b8c280263)，[PR #32](https://github.com/jiuxia997-lab/ws-ai/pull/32) 的跨电脑协作机制已合并。当前处于原生 Arena 决策链路验证之后、ACT 身份映射和双引擎独立对照之前。最终目标是多牌组统一策略，在冻结的 CH-0.7、V6、模型和牌表上独立测试 100 局，平衡先攻与座位，达到至少 60% 胜率且 95% 置信区间下界高于 50%。报告截断、回退和有效分母。

### 已合并或已有证据

- [Python 模拟器](trainer/sim/) 继续承担高速预训练与自对弈。[原生插件](trainer/plugin/) 在 CH-0.7 无图形宿主用于同权重筛选、定位规则差异。真实客户端用于最终留出评测。省去全量规则移植，同时保留原生执行证据和 Python 吞吐。
- [ArenaNet 与共享编码](trainer/sim/arena.py)、[原生 Python 适配](trainer/sim/native_arena.py) 和 [原生动作执行](trainer/plugin/NativeArena.cs) 使用原生协议 v1、动作编码 v2、Arena 权重格式 v3。策略只读当前席位公开观测和允许可见的候选。实际执行回执以会话、对局、决策及候选索引关联。已有六类主流程决策、显式教师回退、终局及异常轨迹隔离。
- 原实验的最终插件完成 13 局正常终局。1,094 条同输入离线重算与在线输出、执行回执一致，保留 833 条可审计的混合策略候选记录。原实验的 49 项单元测试和 67 项引擎回归通过。夹具权重的 Python 筛选为 4/32，原生单席对 V6 为 0/6，两端条件不同。独立双引擎对照和正式 V6 验收仍待完成。见[第二阶段报告](第二阶段_原生强化学习环境与训练闭环验证报告.md)和[同权重筛选](reports/native-arena-phase2/screening.json)。

### 2026-12-12 负责人确认的推进方向

Python 继续做高速预训练与自对弈，原生无头客户端负责同权重筛选及后续高保真微调，最终胜率由冻结的真实客户端对 V6 测得。39 个指定系列用于追踪长期范围。近期按目标对局中的合法动作差异、错误结算、教师介入及迁移表现排序。进度看可复核的实现、有效执行回执、合格训练样本和实战收益。

- **优先复用原生实现。** CyberWS 的 `GetActionList/CanUseAct`、`Player.CanPayCost/PayCost` 和 `DoEffect` 已承担合法性、支付与效果结算。先用冻结 CH-0.7 的程序集指纹和真实回执定位差异，再决定是修 Python 规则、能力映射、后续选牌交互，还是补结算观测。源码检出 `a65d117` 与冻结 DLL 已核对这些关键调用；两者的精确构建对应关系仍待证实。[原生源码](https://gitcode.com/WS-CN/CyberWS) · [运行指纹](reports/native-act-d11-a/a3-target.json)
- **#29 先独立验收。** 任务 A 和 3C 沿用原 Issue 的验收范围。任务 B 仅在真实反例、费用安全问题或当期阻塞出现时处理，按原生行为作最小修复。任务 C 暂缓，按自然对局的分轮回退、交互失配及训练影响决定。实现者已释放写入权，接手者按最新记录认领。[交接及两场定向回执](https://github.com/jiuxia997-lab/ws-ai/issues/29#issuecomment-7623896672)
- **分批复核自然证据。** 原 3C 报告的自然隔离批有三次模型选中、零次发起。后续自然复跑的另一场 airen 对 bd2、模型第二席，BRD/W139-001 ordinal 1 的请求与成功回执同属会话 `14360640139b4943a6d6bdf2e6f76ae4`、局 1、决策 18。原机 `native_policy.jsonl` 第 268、276 行，SHA-256 为 `092ffcb86e35c8a269912a9788b6d8c97c7183aa6763b218a9873a234449361d`。[脱敏事件摘录](reports/native-act-phase3c-brd-natural-excerpt.json)保留了预测索引、线上候选、夹具关闭配置、请求与回执。完整输入留在原机，可按哈希核验。另两场 STS/W140-024 为任务 A 定向验证。本轮 ACT 实验证据正式训练准入为 0。[3C 发布批次](reports/native-act-phase3c.md) · [A 定向证据](reports/native-act-d11-a/README.md)
- **#30 先用已有首差。** #29 通过前可只读核对回放分支。当前分支的回放器已包含库存及时计费用推断，推断与严格匹配分别计量。舞台移动已有规则入口，训练 rollout 默认关闭，评估可以显式开启；历史同权重关闭时 0/32 截断，开启时 32/32。正式接续后优先从相同可见局面比较双方独立生成的合法菜单和实际执行，依据首差选择改动。[首差分支](https://github.com/jiuxia997-lab/ws-ai/commit/6edf954df8ee7001d8f5db4a676982fdea15a206) · [回放基线](REPLAY_CHECK.md) · [舞台移动实验](第二阶段_原生强化学习环境与训练闭环验证报告.md)
- **训练与评测。** 质量门槛通过后，先用冻结权重做模型筛选，在已审计的动作空间做 Python 多牌组预训练，再验证单 Worker 的主动 reset/step 和小规模原生更新。记录模型、强制、教师、截断及准入分母。只有实测瓶颈或原生筛选收益支持时才扩并行或改模型。最终按本页 100 局目标验收；区间方法、异常局处理和教师介入口径留给负责人在最终测试前确定。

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
