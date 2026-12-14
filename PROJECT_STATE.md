# WS-AI 项目状态

依据 GitHub 上的提交、Issues 和 PR 恢复上下文。本页索引阶段事实和证据。任务负责人、进展和阻碍以关联 Issue 的最新确认记录为准。先读 [AGENTS.md](AGENTS.md) 的协作协议，再按任务阅读下方证据。

## 主线与目标

2026-12-12 已核实 [PR #33](https://github.com/jiuxia997-lab/ws-ai/pull/33) 合并至 [main 的 `e1f2d11f1be95170745d99c0f006a87b75513cb5`](https://github.com/jiuxia997-lab/ws-ai/commit/e1f2d11f1be95170745d99c0f006a87b75513cb5)，#29 已验收关闭。跨电脑协作沿用 [PR #32](https://github.com/jiuxia997-lab/ws-ai/pull/32)。#30 已获授权，正在分支上分批验证。最终目标是多牌组统一策略，在冻结的 CH-0.7、V6、模型和牌表上独立测试 100 局，平衡先攻与座位，达到至少 60% 胜率且 95% 置信区间下界高于 50%。报告截断、回退和有效分母。

### 已合并或已有证据

- [Python 模拟器](trainer/sim/) 继续承担高速预训练与自对弈。[原生插件](trainer/plugin/) 在 CH-0.7 无图形宿主用于同权重筛选、定位规则差异。真实客户端用于最终留出评测。省去全量规则移植，同时保留原生执行证据和 Python 吞吐。
- [ArenaNet 与共享编码](trainer/sim/arena.py)、[原生 Python 适配](trainer/sim/native_arena.py) 和 [原生动作执行](trainer/plugin/NativeArena.cs) 保留历史原生协议 v1，ACT 使用协议 v2、动作编码 v2、Arena 权重格式 v3。策略只读当前席位公开观测和允许可见的候选。实际执行回执以会话、对局、决策及候选索引关联。已有六类主流程决策、显式教师回退、终局及异常轨迹隔离。
- 原实验的最终插件完成 13 局正常终局。1,094 条同输入离线重算与在线输出、执行回执一致，保留 833 条可审计的混合策略候选记录。原实验的 49 项单元测试和 67 项引擎回归通过。夹具权重的 Python 筛选为 4/32，原生单席对 V6 为 0/6，两端条件不同。独立双引擎对照和正式 V6 验收仍待完成。见[第二阶段报告](第二阶段_原生强化学习环境与训练闭环验证报告.md)和[同权重筛选](reports/native-arena-phase2/screening.json)。

### 负责人确认的长期方向

沿用[方向记录](https://github.com/jiuxia997-lab/ws-ai/blob/a8606022151a9ebfcbaee899b503bd41ac9b6089/PROJECT_STATE.md)。Python 负责多牌组高速预训练和自对弈，原生无头引擎负责同权重筛选及后续高保真微调。39 个系列作为长期范围，近期按合法动作差异、错误结算、教师介入和实战收益排序。优先核对 [CyberWS](https://gitcode.com/WS-CN/CyberWS) 的合法性、支付和效果入口及冻结客户端回执。源码 `a65d117` 与冻结 DLL 的精确构建对应关系仍待证实。

质量门槛通过后再验证单 Worker 主动接口和小规模更新，依据实测瓶颈和筛选收益决定并行与模型调整。最终测试前由负责人确定置信区间方法、异常局和教师介入口径。保留[早期 BRD 自然执行摘录](https://github.com/jiuxia997-lab/ws-ai/blob/a8606022151a9ebfcbaee899b503bd41ac9b6089/reports/native-act-phase3c-brd-natural-excerpt.json)，与[独立复验批次](reports/native-act-d12-review/brd-natural.json)分开统计。

### 下一阶段与门槛

| 顺序 | 任务 | 阻碍与验收 |
|---|---|---|
| A | [#29 原生 ACT 身份映射](https://github.com/jiuxia997-lab/ws-ai/issues/29)（已合并、已关闭） | 任务 A 和 3C 按原范围通过验收，含自然 BRD 执行与定向 STS 结算。保留未覆盖能力的回退及实验训练隔离。见 [验收报告](reports/native-act-d12-review/README.md)。 |
| B | [#30 双引擎独立候选及执行对照](https://github.com/jiuxia997-lab/ws-ai/issues/30)（已启动，待验收） | 双方独立产生观测、候选、顺序、Mask 和执行证据。覆盖 bd2、xingta、tuizi、airen、双席位及每类至少 20 个自然帧，包含重排、隐藏信息不变性、升级高潮及复杂能力。按采集、编码、映射、规则归类首差。 |
| D | Trainer 主动训练接口 | A/B 质量门槛通过后验证 reset、observe、legal_actions、step、reward、terminated/truncated。隔离异常轨迹，在新 checkpoint 上做小规模更新验证。 |
| E/F | 并行性能与宿主优化 | 在质量验证后测 1/2/4/8 Worker，每档三个至少 60 秒的稳态窗口，保留至少 3 GiB 内存余量。记录有效决策吞吐、IPC 和回退等指标，仅按实测瓶颈优化。 |

## 协作状态

- [#28 本机基线](https://github.com/jiuxia997-lab/ws-ai/issues/28) 已验收关闭，探针路径修复及[复现报告](reports/native-probe-portability-issue28.md)已进入主线。特殊路径边界和不完整的 socket 异常栈仍待观察。
- [#29](https://github.com/jiuxia997-lab/ws-ai/issues/29) 的交付分支为 `feat/native-act-mapping`，已复核的实现及证据断点为 [`4fa502e4e44ddefefad7b8d98c83c767aaaee717`](https://github.com/jiuxia997-lab/ws-ai/commit/4fa502e4e44ddefefad7b8d98c83c767aaaee717)。任务 A 与 3C 已通过独立验收及 ChatGPT 远程复核，[审核头 a172614](https://github.com/jiuxia997-lab/ws-ai/commit/a17261455da5257600e3b2464a0bc653b01d154c) 已经 #33 合并，合并前后文件差异为零。记录包括 23/23 局正常终局、17 局自然对局中的 5 次自主发动并结算、0 条正式训练准入，以及 Python 104/104、正式规则 67/67、路径 13/13、反射 16/16、历史 Shadow 44/44 和 Release 构建。验收范围见[独立验收报告](reports/native-act-d12-review/README.md)。现有教师回退、调用后隔离及 STS 定向范围继续有效。任务 B 仅对真实费用风险或阻塞作最小修复，任务 C 暂缓，[#30](https://github.com/jiuxia997-lab/ws-ai/issues/30) 已启动，正式训练继续关闭。
- 远程 `feat/native-replay-first-divergence`（[`6edf954`](https://github.com/jiuxia997-lab/ws-ai/commit/6edf954df8ee7001d8f5db4a676982fdea15a206)）用于回放首差和费用证据，不作为 #29 的接续分支。

### #30 独立对照（已启动，未通过）

[第十一轮验收矩阵](reports/native-parity-issue30/round11.md)及[分层数据](reports/native-parity-issue30/round11.json)。R10-2 完整。明确自然 18 局隔离 3，13/15 严格到胜者，12/15 登记后继全过。冻结补采两局首差 R11-4:323、R11-5:148。反击与手牌能力样本数、正向执行及生产 Mask 范围仍有限，#30 未通过，训练关闭。

历史记录见[第十轮矩阵](reports/native-parity-issue30/round10.md)及[分层数据](reports/native-parity-issue30/round10.json)。R8-5、D1、D2 已核至胜者。冻结及定额补采 6 局，隔离 2，4 局有效共 735/735。旧采集缺失仍单列。R10-2:241、每类自然帧数、正向执行和全类型 Mask 仍有缺口。#30 未通过，正式训练关闭。

历史记录见[第九轮报告](reports/native-parity-issue30/round9.md)及[逐局分层](reports/native-parity-issue30/round9.json)。33 局自然输入隔离 5，24/28 无推断到胜者，20/28 的现有编码帧后继全过。5 局定向单列，手牌、事件反击、非空重排各有完整回放，助太刀仅有原生执行证据。仍有 R8-5:288、三处旧菜单缺失、两处定向首差和自然正向证据缺口。未通过，训练关闭。

历史基线见[第八轮报告](reports/native-parity-issue30/round8.md)及[逐局分层](reports/native-parity-issue30/round8.json)。31 局隔离 5，26 局有效，16 局无推断到胜者，12 局当前协议已检查后继全过。四处指定首差已核到胜者。仍缺自然正向反击、高潮、手牌发动和部分 ACT 映射，#30 未通过。未开启生产或训练。

[第七轮报告](reports/native-parity-issue30/round7.md)。R6 复验与 R7 新采合计 20 局，4 局隔离，16 局有效，9 局无推断到胜者，6 局已检查后继全过。反击空引用在关闭回放观测时也可复现。未验收，未训练。

[第六轮独立对照](reports/native-parity-issue30/round6.md)（代码 `2798a244e6e89afd007596f760f69327782e2bae`）。新采 13 局，3 局反击异常隔离。有效 10 局覆盖四副牌双席位，5 局核到胜者且无推断，其中 2 局已检查动作均有后继证明。19 个手牌能力菜单无自然发动，9 个反击前缀均放弃。仍缺正向执行、非主阶段分层样本及完整后继，生产准入和正式训练继续关闭。以下为早期记录。

分支 `feat/independent-engine-parity` 已有[首次无推断完整规则回放](REPLAY_CHECK.md)和[逐帧证据](reports/native-parity-issue30/round4c.json)。原 0–25 号 0/26，26–28 号采集异常隔离，修正后 29–31 号 1/3。29 号两工具分别核对 154/154 决策和胜者，38 个主阶段菜单及执行后状态一致，含 3 次双占用换位，6 个菜单涉及离线身份。[HandAction 定向回放已验证](reports/native-parity-issue30/round5.json)，仍缺自然执行与线上准入、更多完整对局、非空重排及非主阶段分层编码验收，未启动训练。写入权以 [Issue #30](https://github.com/jiuxia997-lab/ws-ai/issues/30) 最新评论为准。

1. 接续时确认回放分支负责人和可复用差异，固定双端版本、牌表、先攻、随机事件和动作前缀。先查舞台移动及主阶段菜单，保持既有训练配置。
2. 原生 GetActionList 与 Python Engine 独立枚举。建立实例一一对应，分开比较可见状态、语义多重集、顺序、编码张量、Mask、选中动作与执行后状态。缺证或映射不唯一时停止该轨迹，保留首差及最小回归。推断、教师回退和不支持单列。
3. 按四牌组及双席位分层，每个声明支持的决策类型至少 20 个自然可比帧。另按 [REPLAY_CHECK](REPLAY_CHECK.md) 验证至少 10 局不同真实日志。披露可比和不可比分母、失败与截断，合成边界用例单列。正式训练继续关闭。

### 已解决的 ACT 技术债务

[Python ACT 指纹](trainer/sim/python_acts.py#L12) 已包含 Block.rules_text 和递归授予来源。[仅改卡文反例](trainer/sim/test_recovery.py#L219) 验证旧绑定失效与效果指纹变化。保持历史权重和版本门禁。

### 换机或额度中断后从哪里继续

先查[对应 Issue](https://github.com/jiuxia997-lab/ws-ai/issues) 的最新负责人、授权、分支、完整 SHA、测试证据和下一步，再核对远程历史及[关联 PR](https://github.com/jiuxia997-lab/ws-ai/pulls)。按 [AGENTS.md 的交接流程](AGENTS.md#跨电脑接续与突然中断)确认唯一写入人，从最近已发布并核实的断点接续。WIP 仍待验收，未推送的成果需回原机核对。每次发布的细节记在原 Issue，本页只更新跨任务状态与门槛。

## 查证入口

- [运行说明](README.md)、[第一阶段实验](第一阶段_决策协议修复与原生无头实验报告.md)、[回放首差](REPLAY_CHECK.md)、[迁移验证](reports/migration-audit-2026-12-10/README.md)、[训练恢复与风险](reports/deep-risk-audit-2026-12-10/README.md)。
- [长期计划 v2](长期计划_v2_2026-12-09.md)用于追溯早期计划。当前执行顺序以上述阶段报告和已认领 Issue 为准。

### Issue #30 第十二轮（2026-12-13，未通过）

[验收报告与准入矩阵](reports/native-parity-issue30/round12.md) · [分局证据](reports/native-parity-issue30/round12.json)。冻结 fe0c635，V6 留出严格 3/4，8 反击异常隔离，普通 Tape 2/4。诊断 1/2，2:85 非法换位冲突保留，平均首差非强制决策序号 63（仅 1 局有可比首差）。独立策略 4/4 单列。150 项单测与 92 项正式规则通过。未启动训练，待独立复核。

### Issue #30 第十三轮（2026-12-13，未通过）

[生产准入矩阵与复核](reports/native-parity-issue30/round13.md) · [分局证据](reports/native-parity-issue30/round13.json)。冻结 e7017c3，隔离 Trainer 单席单局实测六类请求，整帧拒绝与支付后异常隔离分开验证。OSK/S133-079 正式 Python 绑定，不放开线上 ACT。自然留出严格及普通各 1/4，7:272 首差，8:248 胜负边界差异，9 反击异常隔离。有效 592/595，平均首差决策序号 194（仅 7 号有定义）。155 单测、92 正式规则通过。正式训练关闭。

### Issue #30 第十四轮（2026-12-13，待独立复核）

[验收矩阵与关闭建议](reports/native-parity-issue30/round14.md) · [分局证据](reports/native-parity-issue30/round14.json) · [两次冻结](reports/native-parity-issue30/round14-freeze.md)。开发分支 feat/independent-engine-parity 的代码冻结 73292c16c3e4e9569e7d8f7bf60c9d570876a91b。R13-7/8 原输入终局核对通过，保留原失败。恢复四个 Python 菜单，隔离主动接口两组各连续两局，零训练准入。N1:20 修复后原局与独立 N4 同卡通过。N3/N5 冻结 V6 空守方反击异常隔离。累计 28 份去重自然日志中有效 22，严格 21、登记后继全过 20、普通严格 15。161 单测、95 正式规则、13 路径及 16 反射检查通过。受控备用教师实际命中、换位冲突、StageSend 中间证据及低频正选仍需处理或审定范围。保持开放，禁止正式训练。

### Issue #30 R15 · 2026-12-13，未通过

[分层报告](reports/native-parity-issue30/round15.md)及[资料索引](reports/native-parity-issue30/round15.json)。冻结 726eadf，定向空守方合法放弃并隔离，连续三局 101 请求，100 回执、1 拒绝。自然增量 270/362，严格 1/2，普通 0/2，7:172 空查看参数，平均首差序号 121（1 局）。163/95 回归通过。代码已同步、资料交接不完整，4 个受限增量包待负责人转交，正式训练关闭。

### Issue #30 R37 · 2026-12-14，待独立审查

[四类 BC](reports/native-parity-issue30/round37.md) 执行 0f43377a8eb231c666d37eac0686a7fc6fc06f2b。R36 本批路径保留 49，旧 N4:6/8 实际隔离。911/327，唯一授权 20/20 已耗尽，最佳及最终 20。宏验证 NLL 1.679604 → 1.667343。结束验证 0/9，误停 0/21，方式全侧，可区分攻击角色 2/2 → 1/2。仅限隔离审查，不续训、不部署。224 非更新、95 正式规则通过。建议先补普通回合独立数据。#30 仍开放。
R37-audit.zip SHA256 1a4b7a35f79df661866442dc0ddeefe266ef30189942fe007d80cd707c60219b，23 项本地复核。代码已同步、资料交接不完整，待受限补传及对方确认。未进入 R38。

### Issue #30 R36 · 2026-12-14，待独立审查

[普通主阶段示范和教师路径](reports/native-parity-issue30/round36.md)。4 局自然采集预算已耗尽，N3 反击异常隔离。新增 49 条，其中普通回合 47 条。历史 R35 N4 查看实例关联存疑，原件保留并建议排除该训练对，当前建议 1238 条（911/327）。R34 未命中普通回合主动结束。未训练或进入 R37。#30 开放，受限包待补传。

### Issue #30 R35 · 2026-12-14，待独立审查

[首回合主阶段示范及评价](reports/native-parity-issue30/round35.md)。993 条筛查，新增 24 次出角色、24 次主动结束，均为先攻首回合。累计 1191 条（880/311），三版模型均未选中结束。无新对局、无参数更新。受限资料待补传，#30 开放，R36 未启动。

### Issue #30 R34 · 2026-12-14，单次实验授权已耗尽，待独立审查

[多类型隔离 BC 曲线](reports/native-parity-issue30/round34.md)。20 次 backward 和 20 次 Adam，第 20 步为合格最佳，宏验证 NLL 1.297086 → 1.278944。升级合理命中 52% → 76%，攻击方式仍全部选侧面，角色可区分子集未改善。未部署，禁止重跑。受限资料待补传，#30 开放，未进入 R35。

### Issue #30 R33 · 2026-12-14，待独立审查

[历史 V6 示范与无梯度评价](reports/native-parity-issue30/round33.md)。保留 90 条升级，新增方式 549、角色 504。共 27 局 1143 条，训练/验证 846/297，角色仅 19 条存在攻击者间优先级差异。未更新参数，未启动新对局或训练，#30 仍开放。R33 受限包待补传及接手确认；下一轮多类型 BC 仅申请。

### Issue #30 R32 · 2026-12-14，单步授权已消耗，待独立审查

[首次隔离 BC 单步](reports/native-parity-issue30/round32.md) 真实升级 65+25，CPU 副本一次反传、一次 Adam，冻结参数及原件不变，重载一致。验证 NLL 1.94495814→1.94384947，精确 6/25 不变。实验副本禁止部署或复跑，未开放其他更新入口。受限资料待补传，#30 开放。

### Issue #30 R31 · 2026-12-14，待独立审查及首次隔离更新授权

[可信 V6 示范及单步申请](reports/native-parity-issue30/round31.md)。正式路线共用 ArenaNet、编码与权重。A 优先可信 V6 模仿初始化，升级示范 65+25 已完成纯监督前向，待独立授权才可副本一步。通过管道及独立行为评估后再扩大。B Python 高速学习保留严格门禁，红色错误修复或隔离，黄色证据不足须验证授权，绿色才研究版本化轻量检查。C 原生负责真实检验与微调，优先复用原生规则，保留合法性、教师接管、回执及异常隔离。按有效吞吐、学习收益及迁移分配资源。各阶段独立验收，39 系列长期保留，未改变 #30 及最终 V6 标准。本轮未更新，资料待受限补传。

### Issue #30 R30 · 2026-12-14，待独立审查

[分层规则对照](reports/native-parity-issue30/round30.md) 选择方向二。相同四种子六批计时，严格/影子中位 4.652/4.115 秒，合格均 0/4。11 种变异版本均拒绝，数值扫描对已使用名称的意外写入仍有共同盲点。保留严格门禁，不切换、不冻结、不更新。224/95/13/16 通过，增量包待受限补传，#30 开放。

### Issue #30 R29 · 2026-12-14，待独立审查

[连续效果与候选评估](reports/native-parity-issue30/round29.md) 四开发种子验证 14/30 正文，静态义务 16411→10713，主动 255 不变，真实候选 0/4。补强教师父事务复核。建议审查确定性规则与高风险运行时核验的职责，未变更门禁。224/95/13/16 通过，未冻结、未更新。受限增量已核验，待补传。#30 仍开放。

### Issue #30 R28 · 2026-12-14，待独立审查

[公共效果与主阶段循环](reports/native-parity-issue30/round28.md)。限定证明 14 次，合成正例走通复核和无梯度预览。四种子仍拒收，冻结和更新禁用。增量包待受限转交。

### Issue #30 R27 · 2026-12-14，待独立审查

[Python 训练安全门禁及四牌组诊断](reports/native-parity-issue30/round27.md)。更新入口禁用，单/双进程结果一致。四个种子均拒收，暂缓 32 局冻结，未更新权重。原生结论不变，增量包待受限转交。

### Issue #30 R26 · 2026-12-14，待独立审查

[A+C 历史对账及收敛结论](reports/native-parity-issue30/round26.md)。R21-2 限定对账完成，独立 0/2，训练准入 0。建议保留公共证据，暂停扩展，优先评审 Python 训练安全门禁。增量包待受限转交。

### Issue #30 R25 · 2026-12-14，待审查

[证据契约、换位和教师控制边界](reports/native-parity-issue30/round25.md)。明确队列 11 条，支付 9 条，隔离定向一次。A 结论未变，C 无准入权，无新增自然样本。两包待受限转交。

### Issue #30 R24 · 2026-12-14，待独立审查

[刷新实证及 A/C 对照](reports/native-parity-issue30/round24.md)。一次隔离刷新，十局历史对照。C 只出局部见证，无准入权，未新增独立候选。两包待受限转交。

### Issue #30 R23 · 2026-12-14，待独立审查

[公共阻塞、支付证据及信任方案](reports/native-parity-issue30/round23.md)。3 次支付子链已核，刷新前观察待实机验证，R22 仍为 0/2。未改变信任边界，未新增对局或更新参数。

### Issue #30 R22 · 独立验证未通过

[R21 原包复验与冻结两局](reports/native-parity-issue30/round22.md)。历史损失复现，新候选 0/2，正库存复合支付和移区后继缺证。无参数更新，待独立审查及负责人受限转交三包。

### Issue #30 R21 · 2026-12-13，待独立审查

[教师效果、真实支付及候选复验](reports/native-parity-issue30/round21.md)。两局冻结实验，R21-2 经事后限定审计得到 1 条隔离候选，143 个模型动作完成无梯度批次及损失复算。R21-3 复合弃牌局部通过，整局拒收。正式准入 0，未更新参数。代码已同步、资料交接不完整，负责人待受限转交两包。

### Issue #30 R20 · 2026-12-13，未通过

[教师父效果、拒收和受限复验索引](reports/native-parity-issue30/round20.md)。R20-3 事务 36 独立核对公开、选择、实际弃牌、父返回及后继。两局 168 模型、17 强制回执，候选 0/2，未更新权重。代码已同步、资料交接不完整，三包待负责人受限转交。

### Issue #30 R19 · 2026-12-13，未通过

[证据、路线与复验索引](reports/native-parity-issue30/round19.md)。隔离启动异常消失，19 次空反击、1 次非空教师放弃，4 次完整 ACT 菜单采样前移交。79 词条 v2 测试夹具 404 条模型回执复算。教师完整后继未证，候选 0/4，未更新参数。代码已同步、资料交接不完整，六包待负责人受限转交。

### Issue #30 R18 · 2026-12-13，未通过

[随机策略、教师审计和复验索引](reports/native-parity-issue30/round18.md)。两局隔离，180 个执行回执复算，完整候选 0/2。存在截断、未授权委托、未映射动作和启动诊断异常。未更新权重。代码已同步、资料交接不完整，三包待负责人受限转交。

### Issue #30 R17 · 2026-12-13，未通过

[混合准入、证据及复验索引](reports/native-parity-issue30/round17.md)。开局换牌依赖教师，六类接口无法证明标准纯模型局。隔离第二局 19 贪心行无梯度预检，12 强制与 6 委托排除。两局启动异常，训练准入 0。代码已同步、资料交接不完整，两包待负责人受限转交。未启动训练。

### Issue #30 R16 · 2026-12-13，未通过

[验收矩阵](reports/native-parity-issue30/round16.md)与[索引](reports/native-parity-issue30/round16.json)。冻结 17f25a0。R15-7 实参为空、独立核实查看和归位，211/211。已知两局严格 2/2、普通 1/2，不改变留出结果。普通在线 31 回执，6 教师标记，混合轨迹准入 0。165/95 测试通过。代码已同步、资料交接不完整，两个增量包待受限转交。
