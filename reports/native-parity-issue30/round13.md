# Issue #30 第十三轮 · 训练准入复核

**整体未通过，正式训练关闭，样本准入为 0。** 2026-12-13，基线 005530c，正式绑定与保护 0c49409，冻结版本 e7017c3df407236dedf563a8f2a599bcf4f5ae74。见[采样预登记](round13-freeze.md)和[逐局证据](round13.json)。私有原件留在本机隔离根下 r13run编号，仓库只放摘要与哈希。

## 原始问题

- R12-2:76 OSK/S133-001 授予 -3766 CannotMove。85 的实际调用为 PositionCardAsAttacker(mid,right)，移动对象 -3766，另一张同印刷 -3964 仍可动。CyberWS a65d117 AIVersion6.cs:4104 在特定前排条件下允许无法移动的角色进入攻击规划，4195–4200 直接调用 SwapContents。DeckCard_Effects.cs:1854 与 rules.py 的独立菜单均限制移动。该样本属于 V6 策略调用与合法菜单冲突。在线插件仅观测该调用的两端，发现限制或检查失败使整局审计失败，不改写 V6。R11-5:148 无原始调用链，保留失败。
- R12-8 unity-player.log:3968–3972 显示 attacker=False、defender=True（标记为是否为空），先是采集器读取守方失败，再是 V6 原生 MoveNext 抛错。Player_Attacks.cs:372–376 明确守方在触发期间离场仍给反击窗口，Player_Phases.cs:443–452 清队列后调用 AI，AIVersion6.cs:3930–3936 直接读取双方力量。日志此前有角色移出舞台，不能唯一指定哪次移动清掉守方。现于进入观测器前判空，不捕获虚假拒绝、不替换原生协程。自然 run_evidence 仍隔离旧局，在线发出异常标记并由审计拒绝。未修改原生空引用本身。
- OSK/S133-079 既有离线指纹绑定到正式 python_acts.FINGERPRINTS 的 1 号块。2 RestSelf 与 MillOpponent 12 复用 cost_plan、效果解释器和刷新处理，核对 DeckCard_EffectResolution.cs:2709 起逐张从对手牌顶移动。正式 main_phase 测试验证库存 2→0、自身横置、对方 15→3、休息室顺序及不能再次发动，库存不足和已横置均不提供候选。R12-7 同轨 217/218 计数不变，正式菜单差异 7→0。仍无该 ACT 的原生正向结算准入，未改 VERIFIED_BLOCKS、FixtureAct、协议或模型。

## 隔离主动闭环

native_active.NativeEpisode 使用原有 Bridge、六类正式投影、Mask、固定模型和 NativeSession 日志。启动器提供全新进程，reset 等待第一条有效请求；observe 返回公开张量和掩码，legal_actions 为完整索引，step 只回一次，None 拒绝整帧。允许嵌套决策后补回执，终局前必须结清。终局按控制席胜负给 ±1，平局 0，断连、超时、错回执或未知异常截断且不给奖励。仅支持单席单局，每次重置需新启动器进程。返回终局状态不等于审计通过。isolated_probe 标记阻断训练转换。

|冻结批次|事实|审计|
|---|---|---|
|3 主动拒绝|63 请求、62 回执。第 2 帧在发 pick 前整帧拒绝，仅见 bridge_or_reply，未见模型执行。第 1 回合席一 base.AIMainPhase 进入、返回，手牌 7→6。终局 -1。|prediction_rejected:2，整局隔离。此为测试策略主动拒绝，未声称真实费用不足。|
|4 在线模型|53 请求及回执，六类齐全，40 模型、13 强制。席二第 6、12 回合两次 teacher_unrepresented_native_action，教师主阶段进入并返回，手牌分别 4→2、3→2。终局 -1。|固定权重重新计算 verified_mixed，29 个 teacher_unsupported 只计标记，不逐个宣称接管。|
|5 定向故障|第 2 帧 BRD 只调用一次 UseAct，支付 1 库存后注入观测器故障，原生协程继续清理，自送 1，两个移动，failed_after_payment，无该帧成功回执或重试。|实验标记与定向选择触发隔离。不是回滚，未将失败日志称为教师接管。|

0–2 为冻结前开发试跑，按相同三类分别 47/46、51/51、31/30 请求/回执，不并入冻结结果。R12 手动策略高潮、反击、手牌、非空重排证据[保留](round12.md)，不折算为本轮自然正选。

## 冻结后独立自然留出

四副牌双席均按计划采集，4 个原生终局，无截断。4 个 SHA256 互异，与 R11、R12 已发布摘要无重复。有效 3，严格及已编码后继完整 1/4，普通 Tape 完整 1/4，推断通过 0。有效日志首差前计数 592/595。仅 7 有明确首差决策，平均一基序号 194。8 的胜负边界没有决策序号。

|编号及牌组|匹配计数|结果|
|---|---:|---|
|6 tuizi / airen|225/225|严格、普通路径均完整|
|7 airen / bd2|192/195|Encore 271 HandClock，272 SFN/S108-T13r 实例 -4358 再询问，Python 等待胜者。后续洗牌及再选不计入成功。普通路径更早遇到动作歧义。|
|8 bd2 / xingta|175/175|BRD/W139-080 实例 -3766 的 246–247 后，248 胜负快照 p1.deck 原生 9、Python 10，Python 多 -6324。决策计数齐全仍失败。普通路径有动作歧义。|
|9 xingta / tuizi|隔离|ws_train.log 中 COUNTER_NULL defender=True。采集器未再抛 REPLAY_COUNTER_FAIL，Unity 日志保留 AICounterStep 原生空引用，整局拒绝。|

本轮自然编码 449 帧，主阶段 161、时计 44、攻击选择 108、攻击方式 78 达到数量，高潮 19、升级 17、手牌菜单 17、反击 4、StageSend 5、HandClock 6、ChoiceTarget 7 未达 20。多 ACT 菜单 21。17 个手牌菜单无自然正选。旧批次和独立测试策略不抵扣冻结缺口。历史 10 局门槛证据见 R11，本轮没有新增 10 局完整复验。未增加训练前置标准。

离线回退需求 77/449，按互斥口径为无线上接口 22、仅 ACT 未验证 29、正式菜单差异 26（手牌 17、离线 ACT 9）。其中 6 号差异涉及 OSK/S133-046、OSK/S107-070，8 号涉及 STS/W140-018、STS/W140-072。这里没有把共现的其他 ACT 归为缺失。不能据此推算线上教师实际执行次数。

## 生产准入矩阵与交接

|类别|结论|
|---|---|
|六类在线接口|单局闭环通过，可继续隔离实验。完整菜单、合法性、来源与回执是审计前提，在线样本均拒绝训练转换。未验证连续多局重置、多 Worker 或训练收益。|
|OSK/S133-079|正式 Python 菜单与执行可用。原生独立发动及结算未证实，整帧回退。其他 ACT 保留原有精确预检与结算门禁。|
|手牌、反击、费用与目标、重排|不在六类策略准入范围，交教师或保持离线。手牌与不完整主菜单必须整帧移交。|
|异常与缺证|V6 非法移动或校验失败、反击空参与者、支付后故障、无回执、错序或异常终止不得准入。在线非法换位标记的拒绝已做合成审计，未在冻结主动局中观察到该分支。反击保护已在自然 9 号实测，不能视为 V6 缺陷修复。|

下一步优先确认空守方仍有反击权时的安全教师路径，保留冻结对手基准。复核 7、8 的终局后效，检查是否影响终局前决策。手牌菜单高频回退需按实际训练损失决定准入范围。若修改执行行为，另行冻结并使用新留出。现阶段不启动正式训练，不关闭 #30。

复现使用 [冻结参数](round13-freeze.md) 与 tools/Run-NativeArenaProbe.ps1，每局独立输出。在线核对 native_policy.jsonl、predictions.jsonl、server.log、ws_train.log，native_arena.audit 指定原权重及 SHA。自然批使用 native_replay.read_tape/run_evidence(natural)，compare_game 分别指定 CardParityTape 和 Tape，异常先隔离。单测 python -B -m unittest discover -s trainer/sim -p "test_*.py" 155/155，正式 python -B trainer/sim/test_engine.py --game-root GAME 92/92，路径 13、原生预检 16，Release 编译通过，仅既有 CS0169 警告。
