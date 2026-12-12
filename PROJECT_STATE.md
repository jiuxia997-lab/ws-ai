# WS-AI 项目状态

依据 GitHub 上的提交、Issues 和 PR 恢复上下文。本页索引阶段事实和证据。任务负责人、进展和阻碍以关联 Issue 的最新确认记录为准。先读 [AGENTS.md](AGENTS.md) 的协作协议，再按任务阅读下方证据。

## 主线与目标

2026-12-12 核对 GitHub `main` 为 [`8a999eb`](https://github.com/jiuxia997-lab/ws-ai/commit/8a999ebeb9c62af357beb535d8be563b8c280263)，[PR #32](https://github.com/jiuxia997-lab/ws-ai/pull/32) 的跨电脑协作机制已合并。当前处于原生 Arena 决策链路验证之后、ACT 身份映射和双引擎独立对照之前。最终目标是多牌组统一策略，在冻结的 CH-0.7、V6、模型和牌表上独立测试 100 局，平衡先攻与座位，达到至少 60% 胜率且 95% 置信区间下界高于 50%。报告截断、回退和有效分母。

### 已合并或已有证据

- [Python 模拟器](trainer/sim/) 继续承担高速预训练与自对弈。[原生插件](trainer/plugin/) 在 CH-0.7 无图形宿主用于同权重筛选、定位规则差异。真实客户端用于最终留出评测。省去全量规则移植，同时保留原生执行证据和 Python 吞吐。
- [ArenaNet 与共享编码](trainer/sim/arena.py)、[原生 Python 适配](trainer/sim/native_arena.py) 和 [原生动作执行](trainer/plugin/NativeArena.cs) 使用原生协议 v1、动作编码 v2、Arena 权重格式 v3。策略只读当前席位公开观测和允许可见的候选。实际执行回执以会话、对局、决策及候选索引关联。已有六类主流程决策、显式教师回退、终局及异常轨迹隔离。
- 原实验的最终插件完成 13 局正常终局。1,094 条同输入离线重算与在线输出、执行回执一致，保留 833 条可审计的混合策略候选记录。原实验的 49 项单元测试和 67 项引擎回归通过。夹具权重的 Python 筛选为 4/32，原生单席对 V6 为 0/6，两端条件不同。独立双引擎对照和正式 V6 验收仍待完成。见[第二阶段报告](第二阶段_原生强化学习环境与训练闭环验证报告.md)和[同权重筛选](reports/native-arena-phase2/screening.json)。

### 下一阶段与门槛

| 顺序 | 任务 | 阻碍与验收 |
|---|---|---|
| A | [#29 原生 ACT 身份映射](https://github.com/jiuxia997-lab/ws-ai/issues/29)（独立验收通过，待人类审核） | 任务 A 和 3C 按原范围通过验收，含自然 BRD 执行与定向 STS 结算。保留未覆盖能力的回退及实验训练隔离。见 [验收报告](reports/native-act-d12-review/README.md)。 |
| B | [#30 双引擎独立候选及执行对照](https://github.com/jiuxia997-lab/ws-ai/issues/30)（待负责人明确启动） | 双方独立产生观测、候选、顺序、Mask 和执行证据。覆盖 bd2、xingta、tuizi、airen、双席位及每类至少 20 个自然帧，包含重排、隐藏信息不变性、升级高潮及复杂能力。按采集、编码、映射、规则归类首差。 |
| D | Trainer 主动训练接口 | A/B 质量门槛通过后验证 reset、observe、legal_actions、step、reward、terminated/truncated。隔离异常轨迹，在新 checkpoint 上做小规模更新验证。 |
| E/F | 并行性能与宿主优化 | 在质量验证后测 1/2/4/8 Worker，每档三个至少 60 秒的稳态窗口，保留至少 3 GiB 内存余量。记录有效决策吞吐、IPC 和回退等指标，仅按实测瓶颈优化。 |

## 协作状态

- [#28 本机基线](https://github.com/jiuxia997-lab/ws-ai/issues/28) 已验收关闭，探针路径修复及[复现报告](reports/native-probe-portability-issue28.md)已进入主线。特殊路径边界和不完整的 socket 异常栈仍待观察。
- [#29](https://github.com/jiuxia997-lab/ws-ai/issues/29) 的交付分支为 `feat/native-act-mapping`，已复核的实现及证据断点为 [`4fa502e4e44ddefefad7b8d98c83c767aaaee717`](https://github.com/jiuxia997-lab/ws-ai/commit/4fa502e4e44ddefefad7b8d98c83c767aaaee717)。任务 A 与 3C 已通过独立验收及 ChatGPT 远程复核，交付进入 PR 人审阶段。记录包括 23/23 局正常终局、17 局自然对局中的 5 次自主发动并结算、0 条正式训练准入，以及 Python 104/104、正式规则 67/67、路径 13/13、反射 16/16、历史 Shadow 44/44 和 Release 构建。验收范围见[独立验收报告](reports/native-act-d12-review/README.md)。现有教师回退、调用后隔离及 STS 定向范围继续有效。B 和 C 保持验收结论，[#30](https://github.com/jiuxia997-lab/ws-ai/issues/30) 和正式训练等待负责人明确启动。
- 远程 `feat/native-replay-first-divergence`（[`6edf954`](https://github.com/jiuxia997-lab/ws-ai/commit/6edf954df8ee7001d8f5db4a676982fdea15a206)）用于回放首差和费用证据，不作为 #29 的接续分支。

### 后续技术债务

- **Python ACT 指纹未覆盖参与执行的规则文本。** [正式主阶段](trainer/sim/rules.py#L594) 使用 `Block.rules_text` 区分休息室回手是否必选，并识别仅角色过滤。[Python ACT 指纹](trainer/sim/python_acts.py#L12) 纳入了效果指令、费用参数、激活条件及授予来源，但未纳入这项文本输入。只改卡文即可改变选择义务或合法目标，同时保留旧指纹和绑定。后续需将相关判定变成参与指纹的规范化结构，或对参与判定的文本做版本化，并用仅改文本的反例验证绑定失效。处理时需评估映射、历史回放和权重兼容性。本交付沿用现行指纹及门禁。

### 换机或额度中断后从哪里继续

先查[对应 Issue](https://github.com/jiuxia997-lab/ws-ai/issues) 的最新负责人、授权、分支、完整 SHA、测试证据和下一步，再核对远程历史及[关联 PR](https://github.com/jiuxia997-lab/ws-ai/pulls)。按 [AGENTS.md 的交接流程](AGENTS.md#跨电脑接续与突然中断)确认唯一写入人，从最近已发布并核实的断点接续。WIP 仍待验收，未推送的成果需回原机核对。每次发布的细节记在原 Issue，本页只更新跨任务状态与门槛。

## 查证入口

- [运行说明](README.md)、[第一阶段实验](第一阶段_决策协议修复与原生无头实验报告.md)、[回放首差](REPLAY_CHECK.md)、[迁移验证](reports/migration-audit-2026-12-10/README.md)、[训练恢复与风险](reports/deep-risk-audit-2026-12-10/README.md)。
- [长期计划 v2](长期计划_v2_2026-12-09.md)用于追溯早期计划。当前执行顺序以上述阶段报告和已认领 Issue 为准。
