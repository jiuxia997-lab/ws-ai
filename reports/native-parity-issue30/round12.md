# Issue #30 第十二轮验收报告 · 2026-12-13

**部分通过，保持开放，训练准入 0。** 基线 82e9570，冻结 [fe0c635](round12-freeze.md)。[分局证据](round12.json) 含日志 SHA256、程序集与牌组指纹、双席位分层、编码摘要、请求、首差、后继和内存反例。原始私有轨迹留在采集机隔离目录 r12run编号/native_replay.jsonl，同目录保留 summary.json、fingerprints.json 和 ws_train.log。R11 仅有仓库摘要，无法在本机复放原件。

## 真实对局与分母

|批次|原生终局|有效|严格规则且已编码帧有后继|普通 Tape 完整|匹配计数/有效非强制决策|离线需回退/编码帧|
|---|---:|---:|---:|---:|---:|---:|
|V6 诊断 2、3|2|2|1/2|0/2|210/319|13/147|
|V6 冻结留出 6–9|4|3|3/4|2/4|605/607|48/432|
|独立策略 0、1、4、5|4|4|4/4|3/4|787/790|61/526|

无截断，无推断通过。留出 8 的 ws_train.log 报 REPLAY_COUNTER_FAIL NullReferenceException，整局隔离，不替换，不计帧。9 的普通 Tape 在 91 遇到 ambiguous_legacy_action，完整菜单路径可消歧。严格按 native_parity 的胜者、无首差、无推断/归一化、已比较帧含执行后继判定。matched_decisions 不含另计的部分空选和终局边界，不能将完整局写成所有决策均有模型编码。诊断唯一首差为 2:85，按非强制决策一基序号为 63，计数器此前匹配 61。留出无可计首差的有效失败局，平均首差不适用。无重复 SHA，无污染 26–28。

## 三个历史问题

- **换位，已复现同类冲突，历史个案未证实。** R12-2:76 对手 OSK/S133-001 实例 -10844 选中 -3766，冻结定义 OnPlay 授予 CannotMove 至对手回合结束。85 同卡 SFN/S136-065 的 -3964 可动，-3766 无合法目的地。ReplayTrace 在调用前记录 V6 PositionCardAsAttacker、mid 至空 right、首参数 -3766。CyberWS a65d117 AIVersion6.cs:4104 允许特定前排角色进入攻击规划，4195–4200 直接 SwapContents，未再检查 CanMove。DeckCard_Effects.cs:1854 与 rules.py:448 按移动限制枚举。保留 swap_menu_conflict，不能由底层调用推导合法。R11-5:148 的 SFN/S108-017 自带 CannotAttack，缺原始授予和调用栈，不能归为同因。
- **终局，离线适配部分通过。** R11-4:323 对应 BRD/W139-075 的 OnPlay 1 Clock，严格校验脚本、来源、阶段、RPG 角色集合、选择、洗牌及胜负。新增合成反例，未复验原局。新策略 0:252–255 的 BRD/W139-054 在攻击中付 HandClock，原先 253 等待 winner，修复后核对本次检索、洗牌和终局。Player_Actions.cs:446–512 达上限自动升最底牌，其余按序进休息室，支付牌最后。未改正式终局停止，未将尾部检索计作模型决策。
- **支付，新增直接取证。** R11-1:147 支付对象随即进入洗牌集合，旧后继仍失败。新 transferEvidence=1 关联单选序号、实际 SendCharacterFromStageToWaitingRoom 协程结束、同一实例、席位、阶段、整盘。未改写 MoveNext。1:21→22 的 -14190 是一例。诊断 1、留出 5、独立策略 15 次 StageSend 后继核对成功。无证据不补推，未证明与历史洗牌链完全相同。

## 原验收逐项

|项目|判定与证据|
|---|---|
|四副牌双席|安排通过，有效留出部分通过。8 隔离导致 tuizi 席一、airen 席二缺口。逐局 seats 见 JSON，不能用策略局补足。|
|自然每类至少 20|留出主阶段 144、时计 40、攻击选择 101、攻击方式 69、高潮 32 达数量，升级 18、反击 11、手牌菜单 1、HandClock 10、StageSend 5、ChoiceTarget 2 不足。R11 历史 15 局另计，反击 16、手牌菜单 10。R12 诊断另有 2、1。跨版本观察反击累计 29 均拒绝，手牌菜单 12，未当同版独立验收。|
|独立语义、实例、排列、张量、Mask、执行|部分通过。按独立引擎枚举，拒绝身份错配。留出多 ACT 菜单 25，无自然 ACT 正向结算。复杂授予沿用 R7/R11 证据，未重新验全。隐藏信息、重排、同名实例、填充与 Mask 反例见 test_native_parity.py，合成单列。|
|低频正向调用|策略 0:56 BRD/W139-088 索引 30→30，57 弃 -11238，58 回收同卡号不同实例 -11042，59 返回，手牌 7→6→5→6。0:223 BRD/W139-020 PlayEvent 经 224 选择、226 返回，库存 8 不变。4:147 STS/W140-011 UseBackup 库存 6→5、手牌 3→2、149 返回。高潮正选 0:88、1:136、4:21、5:33。4:19 和 5:88 两次非空 SwapIndividualCards 请求及牌顶顺序通过，后者候选顺序与原牌顶顺序相反。重排仅规则与执行，无共享策略 Mask。上述均非 V6 自然正选，非线上模型回执。|
|至少 10 份独立真实日志|历史 round11.json 明确自然 15 份，严格 13、含后继 12、普通回放 11。当前冻结留出仅 4 份，未单独满足，未重算旧日志。整体未通过。|
|异常与反例|10 组内存篡改全部拒绝，见 JSON。包括伪库存、非法候选、删支付与反击回执、错误来源和重排执行不一致。伪库存是身份反例。资源不足、失效和拒付另见 test_act_map.py 的 hand_action、both_resources、optional_nested_cost，未宣称原生强制非法调用。|

## 回退分类与生产准入

R11 的 1925 帧中 242 需回退。按 arena.LIVE_DECISIONS，86 帧无线上接口（反击 16、HandClock 20、StageSend 27、ChoiceTarget 23）。主阶段 156 中正式菜单差异 32，其余 124 为无菜单差异但能力不可移植。手牌菜单 10 与主阶段重叠。旧摘要无法逐帧分出 ACT 绑定、正式引擎限制及重叠，也不能据此统计实际拒绝或异常次数。

本轮新增逐帧原因。留出 48 帧互斥分解为缺线上接口 28、仅 ACT 未验证 12、正式菜单缺离线 ACT 7（7:113、114、116、160、164、165、166 均为 OSK/S133-079）、正式缺手牌 1（6:155）。诊断另 13 帧为缺接口 7、仅 ACT 5、手牌差异 1。优先核对 OSK/S133-079 的既有离线绑定与正式结算，不扩大白名单。

|能力|当前生产处理|
|---|---|
|时计、升级、攻击选择与方式、高潮、普通主阶段|已有在线接口。仅完整合法菜单、版本、可见状态、执行回执与独立审计均满足时可作为未来训练候选。高潮正选自然证据仍缺。本批无训练样本。|
|ACT、手牌|未验证 ACT、离线映射、手牌或任一菜单差异整帧交教师。NativeArena.cs:382–401 不支持返回 null，不能删除动作。NativeActExecution.cs:73–100 重验报价与阶段，BRD 可选费用零库存拒绝，定向 STS 仍需 FixtureAct，均不自动准入。|
|反击、费用选择、效果目标、牌库重排|无对应 LIVE_DECISIONS，保持教师控制或离线核对，不产生模型动作标签。|
|调用后证据不全、异常、非法换位|隔离整局，禁止重试扣费。NativeActExecution.cs:109–124 的失败记录和 Fallback 事件不能证明教师已接管。native_arena.py:866–881 审计失败清空 transitions。本轮 Seat 0 未实测在线回退。|

建议允许隔离开发 Trainer reset/step，复用六类在线接口，先实测整帧移交、终止与异常隔离。正式训练仍受反击异常、非法动作、真实在线执行审计及未满足的原门槛阻塞。建议负责人审查是否允许自然菜单数量与独立策略正向执行分项验收，暂不替代。下一次修复后重新冻结、另取新留出。

## 复核

Release 插件，路径与反射检查通过。python -B -m unittest discover -s trainer/sim -p "test_*.py" 150/150，python -B trainer/sim/test_engine.py --game-root GAME 92/92。采集按冻结文件，策略加 -ReplayPhaseProbe，0 另加 -ReplayHandProbe。使用 native_replay.read_tape、run_evidence、compare_game 分别指定 CardParityTape 与 Tape，natural 和 directed 分开，先隔离异常。命令行复核用 python -B trainer/sim/native_parity.py --card-parity --game-root GAME --sample-class natural --tape LOG --output NEW_JSON，策略改 directed。
