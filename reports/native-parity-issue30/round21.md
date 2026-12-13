# R21 · 教师结算与隔离候选

**冻结两局，事后限定审计候选 1/2，正式训练 0。** #30 开放，待独立审查。未改 V6、CH-0.7、协议、模型或规则，未调用优化器。R19 0/4、R20 0/2 原判不变。既不追加随机采集，也不把发现契约的同批轨迹当作独立留出。捕获基线 e7453c7c6dff9c683fc9900adbb2aa51633149c5，复验代码 1365515f4974de7411921c368a89287a13382423。

## 参考实现与实际程序

CyberWS a65d11744d6e50598e167434a4724c027194dd63，以下相对 Assets/Scripts。CH-0.7 Assembly-CSharp SHA256 ad39bf8ea8c4c05fae8708b22f35247b1c741e77076945f9fa0db7a1276f6bd7。Cecil 仅核对所列入口、字段和关键分支。未建立整套源码与客户端的构建等价性。

* WeissCard.cs:675–726 EffectCost.ParseCost 生成默认 Stock 0 根及 and 链，orOptions 为备选。Player_Actions.cs:2158–2493 CanPayCost 遍历，IL_0a4a 读取 and、0a4f starg.s cost。成功路径 postfix 可见尾节点，不能把它误作完整输入。PayCost:1163–1213 分支与循环，1243–1370 正数才调用 PayStock，1421–1462 弃牌，2147–2155 继续及完成。实际 Player/<PayCost>d__193 的 cost 和 <done>5__2、0563 value1、0569 ble 0a79 跳过 0a4e PayStock、0ecc ChooseCardsToDiscard 均吻合。PayStock:833–839 自身也防非正，不能据此假造调用。OR、其他资源与重复支付不沿用此证明。
* DeckCard_Effects.cs:2195–2222、2433、2459 触发入队，GameManager.cs:555–588 QueueAction，385、488–499 CheckQueue，经 Player.cs:674–696 和 AI/AIVersion6.cs:4034 选序，再 591–629 ResolveQueueAction 和移除。实际 CheckQueue d__40、ResolveQueueAction d__43 的 act、01da DoEffect。DeckCard_EffectResolution.cs:17、590–790 选择，1311 可支付检查，1362 询问，1382–84 支付，1955 效果弃牌。DoEffect d__170 的 <lineNum>5__26、46f8 ShouldUseAutoEffect。AI/AIVersion6.cs:1518、1825、1943–1993 的激活、选目标与嵌套加入手牌，1319 选择入口。以对象、能力、队列项、命令位置、事务栈、窗口游标和实际返回关联，模板相同不足以配对。
* Player_Phases.cs:213、238，AI/AIVersion6.cs:2776 AIMainPhase、2833/2981 PositionCardAsAttacker、3280/3373/3420 SwapContents、3467 重新 GetActionList。Player_Actions.cs:571 放置、920/964 舞台与手牌能力。DeckCard_Effects.cs:1724、1852–55，DeckCard.cs:1310–11 CanMove。CardZone.cs:312 MoveCard、707 SwapContents（实际 d__43）。换位观察取调用时两槽、实例和移动限制及返回交换，不能证明完整菜单或覆盖 V6 绕行。
* trainer/plugin/MixedTransactions.cs、MixedWindows.cs、RemoteAI.cs、NativeArena.cs 记录 REL、TX、WINDOW 和原拒收。trainer/sim/native_transactions.py、native_mixed.py 逐项审计。NativeArena.cs:636–664、852–896 先选攻击角色再选方式，实际攻击数加一且角色一致才顺序发两张回执。仅对同局同状态同实例的相邻双决策接受该顺序。其他重入、错序及缺证继续拒收。

## 样本与实证

两局独立隔离，tuizi 对 airen，控制席 1，masked-categorical-cpu-v1，采样种子 21001/21002。均正常 p2 胜，奖励 −1，无截断或日志异常。仅随机混合实验，未增加自然、专项或生产分母。捕获插件 9c2050ff4ceee0b9a24ec1b101a73e4fd9904d33d2959dc9eca6c8599d828893。

### R21-2

* 150 决策，143 模型、7 强制，另有 4 次空反击窗口。教师 5 次，开局换牌 2 张，偏移 10/158/289 为 StandbyClimax，原生菜单 0/15/23，允许 0–1，实际均空选。冻结 S133 和 CommonEffects 定义、来源、控室有序子集、窗口、无移动、完整父返回、队列清空及下一攻击区位吻合。未独立重建全部未选卡的过滤结果，此证据只证明零选合法，不授权非空部分。
* 偏移 21 选序 [55,56] 选 55，来源对象 4 的两个 OnPlay。事务 3 揭示牌顶 41（高潮，等级 0），移动 4/5 从牌库到查看区再原位返回；事务 6 Stock 1 且实际库存 0，可支付检查为假，未支付。REL 63–71 含选序、两次实际调用、父返回与清队，放置和下一主阶段手牌顺序、舞台及计数一致。其余被动队列限制于已返回、无区域变化、无主动支付。未主张任意自动效果的规则等价。
* 攻击 78/79、148/149 成对回执。native.audit 核验原候选顺序、行为版本、随机流、概率及 log_prob，严格模式不变。inspect 只返回 candidate_only，training_eligible=False。prepare_update_batch 状态 [143,120]，候选 [143,23,113]，Mask 和 card_ids [143,23]，1741 合法位，79 词条，1601 非零位。教师和强制动作不参与损失。
* actor −2.6080901452，critic 0.5753772855，entropy 2.4186363193。按 arena 默认 actor + 0.5 critic − 0.01 entropy 得 −2.3445878657，另从实际回执重建批次，以 Categorical 与分段 Huber 得 −2.3445878542。共享编码与模型，非独立引擎复算。只读推理，未导出训练批次。

### R21-3

104 决策，100 模型、4 强制，另有 1 次空反击。12 次委托中开局换牌保留；40/45/153 查看未纳入，130/131 激活及牺牲的 Stock 0 → Send 无完整契约（REL 152），132 选序、133 激活、134 弃牌、135/136 选目标和 218 目标不整体放行。保留 unsupported_caller 和三条 target_effect_unverified。

REL 154–161 选队列 64（另有 63），来源 41 能力 65，进入父 14。检查尾 66，真实接受，PayCost 15 根 67→66，无 OR，Stock 0 无库存调用。手牌 [7,8,40,39,38] 选 7，UID 33，子 16 手牌到控室，paid=[7]、done、库存不变、父续至行 3。后续查看 37/36/35/34，35 入手，41 入记忆，父行 15 返回。支付子链通过。未完整证明两次目标过滤及记忆后继，未解除父拒收。原始拒收和未支持项不因其他事务验证而消失。

### 历史边界与测试

R20-3 父 36 的公开对象特征、手牌完整顺序及区域后继已接入 inspect，偏移 106/107 精确消费窗口 14/15，剩余 11 条拒收。原包复验及交换后继手牌反例通过。R20-2 父 23、窗口 8 从 159 到 160，内层 add_hand 与外层选择 17、查看后入手具有关联，但旧包无内层独立返回，不能补猜。窗口 20 四次放置沿用原证据，旧换位无完整逐步记录，other_calls 仍拒收。新两局均未出现嵌套 add_hand 或教师连续换位，合成测试不替代实证。

192 项单元通过，另排除会更新参数的 test_split_resume_matches_uninterrupted_training。正式规则 95/95，路径 13/13，预检 16/16，Release 零警告零错误，插件哈希与采集一致。verify21.py 对封存包再验 29 文件，7 项候选破坏和 5 项复合支付破坏均未放行。负例只在临时副本操作。

[原矩阵](round16.md) 的四牌组双席自然数量和 ≥10 日志历史结论不变，独立全类型比较、低频正选、复杂授予、正式手牌及非空重排 Mask 仍部分通过。教师局部结算与异常隔离部分通过。连续控制沿用，学习从无完整混合候选推进到同批 1 条，生产未通过。建议独立审查限定分支、原始链与损失，在已冻结审计器下复核新样本后再决定是否授权独立副本单步。复合付款外层、Send、嵌套及连续换位可继续隔离，不要求先覆盖全部卡池。

## 受限增量交接

代码已同步、资料交接不完整。负责人须向指定同伴受限转交下列两包，尚未上传。包内 manifest 含相对路径、SHA256 和代码版本。无已知批内缺件。沿用已交接 R19 夹具 fc643dce9c4c76a1394b6e20c29359dc80d35f9a230aaa077789cef1a2eb6e8e、R20-native、CH-0.7 本地资源，不重传游戏或权重。

|包|文件数|SHA256|
|---|---:|---|
|R21-native.zip|29|d98f67d5cd45348bc5b78bfde6779d342ef7a5fc6bf53c1975cbe4a5ae473eab|
|R21-audit.zip|14|bf72d168f2b1bf0efe64b6d8d877696dae3a85219b00f9fb0457fd6e58a90302|

前者含两局原件、配置、冻结计划、启动记录与插件，后者含 IL、复验、反例和回归输出。解压 audit，在仓库根运行 `python -B <audit>/verify21.py . <r19-test-v2.pt> <S133/CardData.txt> <R21-native.zip>`，历史对照 `python -B <audit>/bridge.py . <R20-native.zip> <S133/CardData.txt>`。保持 StreamingAssets 下 CommonEffects.txt 相对路径。regression.ps1 为原机命令存档，换机需调整根目录及输出位置。
