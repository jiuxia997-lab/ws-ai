# #30 R18 · 2026-12-13 · 候选 0/2，整体验收未通过

基线 274daeff，采集 573512fe、f09035e2。保留 [R16 矩阵](round16.md) 和 [R17 边界](round17.md)。仅两局单客户端隔离主动控制，tuizi P1 对 airen P2，冻结 R14 结构夹具和原版 CH-0.7。没有新增 V6 自然或留出证据。未调用优化器，未训练。两局独立计数，不能拼接。

| 批次 | 随机种子 | 已核实模型 / 强制 / 非贪心 | 实际换牌移出 / 从牌库顶补抽 | 拒绝依据 |
|---|---:|---:|---:|---|
| R18-0 | 18001 | 97 / 9 / 78 | 4 / 4 | 主动端 last=106，null_scry_argument 截断；原生 P2 胜，另 6 帧证据不完整。继承反击 4 次、重排 1 次及其他未授权委托。 |
| R18-1 | 18002 | 67 / 7 / 60 | 1 / 1 | P2 胜，P1 奖励 -1。决策 69 OSK/S107-070 ordinal 1 未映射，执行前拒绝，不计入 74 个实执行。继承反击 6 次、3 次非手牌上限弃牌调用和其他未授权委托。 |

## 验证边界

* native_active --sample-seed 经 -ActiveEpisode -MixedProbe -SampleSeed 显式选择。masked-categorical-cpu-v1 固定 CPU float64、温度 1、合法 Mask、独立生成器。强制行概率 1 不推进 RNG。每行保存策略 SHA、候选原序、索引、概率、log_prob、种子、完整 RNG 前后状态、torch 版本。按 session/episode/decision 对原生回执，重算模型、重新采样并用独立指数求和复算概率。原贪心路径拒绝采样字段，随机路径拒绝旧贪心。180 条已执行记录通过复算，138 次不同于 argmax。离线逐行复算不修复轨迹失败。
* 原生 Player_Phases.FirstTurnDiscardStep、EndPhase 和 Player_Actions.DrawCard 对应实际调用栈、候选数量、手牌差集、同一引用的新旧编号、牌库顶、牌库数量和协程返回。native_policy 从 0 开始的行号 offset 与 MIXED 请求绑定。两局首个请求 offset=1，返回手牌 5 张，牌库分别 41、44。牌库隐藏旧号可能为 0，依赖同引用观察，不按旧号猜测。手牌上限正例仅合成验证。首局未知调用可能挂到后续阶段，保留拒收；第二局直接标记 unsupported_caller，不登记到后续阶段。重复实例、覆盖、跨局残留、未完成请求均拒收。AICounterStep、ReorderTopCardsOfDeck 入口保守隔离，入口次数不代表实际选牌。未证明所有 V6 委托已可安全接管。
* native_mixed.inspect 需外部可信冻结记录及归档哈希，核对 11 个输入、配置、程序集、权重和终局。任一拒绝或异常都没有训练输出。仅成功时可生成 candidate_only 摘要，training_eligible 始终为假。两局在未验证委托门禁已失败，另独立核对主流及异常。禁止删去失败帧或把本机未签名清单当作外部信任根。
* CyberWS a65d117 UIElements/DebugConsole.cs:17–20,36–46 的 Start→Close 对 AI 写 printAIMessages。实装 Assembly-CSharp.dll（ad39bf8e…）IL_0076 取 opponent，007b 读 ai，0081 写显示标志。两局前置观测均为 playerAI=False missing=True opponentAI=True missing=True；Unity 同一 Close+0x7b 空引用。可定位为启动时对手 AI 尚空的诊断显示路径。两局随后能进游戏，不能据此证明完全无影响。建议独立批准后仅对固定程序集、首次游戏前、该栈和空引用现场吻合且 AI 初始化后置检查成功的单次诊断异常分栏。当前继续隔离，不屏蔽其他异常，不改冻结 V6。
* 两包解压后 verify18.py 逐文件校验、重放采样、核对回执。使用仓库实际 79 项 card-ids-4096.pt 词表和原嵌入，只做索引及 padding 结构检查。两局模型行分别命中 19、21 个不同词条，嵌入形状 [97,34,96]、[67,31,96]。该权重编码 v1，不加载进 v2 模型。真实带词表 v2 策略端到端仍无证据。
* 单测 175、正式规则 95、路径 13、预检 16 通过。排除会实际更新参数的 test_split_resume_matches_uninterrupted_training。混合批次损失仅完整合成正例无梯度验证，含版本、候选、RNG、概率、索引、重复登记、缺返回、错局及补抽反例。原生构建仅既有 CS0169。

## 下一决策

暂不申请更新。优先按实际调用证明无可选动作的强制反击途径，识别真实需要教师选择的回合；未经批准的效果、费用、重排及目标继续拒收。缺少自然手牌上限正例，不能用合成结果替代。若保持仅两类教师授权，常规牌局可达性很低。请负责人裁定是否允许对诊断异常做上述独立验证和对高频教师入口另行限定授权。

首次更新仍须新冻结完整候选及独立审查。只取同一策略同席模型行，经 prepare_update_batch 复算选中 log_prob 与终局回报。拟沿用 arena.update 的截断优势 [-2,2]、负优势加权对数概率、熵项及 0.5 Smooth L1 价值损失，梯度范数上限 1。更新前在独立副本保存模型、词表、版本、RNG、优化器初态及批次清单哈希。批准后限单批单步，检查损失、梯度和参数有限、差异范围、重新加载及冻结对照。失败丢弃副本，按原 SHA 恢复并复核推理，无覆盖写入。

## 受限资料交接

代码已同步、资料交接不完整。以下包由负责人通过既有受限渠道补传。R18-audit 解压后与两局 zip 同目录，在仓库根执行 python -B <目录>/verify18.py <前次受限包>/packages-and-fixtures/0001/r14-fixture.pt。各包有机器清单及 SHA256。保留失败、冻结、配置和原始在线日志；主动接口模式不生成 native_replay。未重复打包游戏或既有权重。

| 包 | 项 | SHA256 |
|---|---:|---|
| R18-run0.zip | 14 | d15e953dfcd5d7fd170c36545085e517d90734025c21cb9ba92cdb8a2c3c6dfd |
| R18-run1.zip | 14 | 8d2d02abdbd083b154fb5e7b41d5ba9e897ca13a5ea837b6ae0798a4dd3a76a0 |
| R18-audit.zip | 8 | ab378f09e195a6650ee104043173b3f216279d8adc4c1f7e2ceb2728627f2620 |
